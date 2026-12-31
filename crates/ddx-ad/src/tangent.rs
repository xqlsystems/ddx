// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! Forward mode: tangents beside values, through the same operators.
//!
//! A relation's **dual** is the relation with one more column for each of
//! its columns that depends on a `wrt` column: the column's tangent, its
//! directional derivative along the caller's tangent of the `wrt` columns.
//! The dual keeps every column where the relation had it and appends the
//! tangents after them, so an expression over the relation's columns reads
//! the same columns of its dual. Each operator carries tangents its own way:
//!
//! | Primitive | Tangent |
//! |---|---|
//! | map `y = f(x₁, …)` | `ẏ = Σ ∂f/∂xᵢ · ẋᵢ`, the partials from `ddx-core` |
//! | select (filter, join condition, semi-join, `LIMIT`, sort) | the kept rows keep their tangents |
//! | join, cross join | each side's tangents come along with its values |
//! | `SUM`, `AVG` (aggregate or window) | the same function over the tangents |
//! | `MAX`, `MIN` (aggregate, or window over a whole partition) | the mean tangent of the rows attaining it (`jax.jvp` of `jnp.max`) |
//! | `COUNT` | none |
//! | `UNION ALL` | each input's tangents, zero where an input has none |
//! | `ddx_stop_gradient(x)` | none |
//!
//! The reductions' rules are one linear form each, [`crate::reduce`]'s,
//! which reverse mode transposes.
//!
//! A `wrt` table is read joined to its tangent table on its dims; a row the
//! tangent table lacks has tangent 0. A tangent that is the same number at
//! every row is written beside the values, with no join. An earlier step of a
//! program (forward over reverse) is read from its own dual, already
//! materialized.
//!
//! Nothing is recomputed and nothing is saved: values and tangents are
//! computed together, in one pass. Still, a `MAX`'s attaining rows are
//! found with reverse mode's test ([`crate::reduce::attains`]): within a
//! few ulps where the argument is computed by a sum or a mean, whose last
//! bits change from run to run, and exactly elsewhere. Each dual records
//! which of its columns can change so ([`Dual::jitters`]).
//!
//! # NULL
//!
//! A tangent is NULL where its value is, and a NULL tangent beside a value
//! that is not NULL means zero: the value does not move with the NULL it was
//! computed past (`coalesce(x, 0)` where `x` is NULL). Aggregates and the
//! final output read tangents through [`Dualizer::masked`], which pins both.
//!
//! # Refusals
//!
//! Some columns that depend on `wrt` have no tangent ddx can give: a rank, a
//! `GROUP BY` key computed from a `wrt` value, an aggregate with no rule.
//! Each carries the refusal, raised only if something reads its tangent, the
//! way reverse mode refuses only where gradient reaches.

use substrait::proto::aggregate_function::AggregationInvocation;
use substrait::proto::aggregate_rel::Measure;
use substrait::proto::expression::{RexType, WindowFunction};
use substrait::proto::function_argument::ArgType;
use substrait::proto::join_rel::JoinType;
use substrait::proto::read_rel::ReadType;
use substrait::proto::rel::RelType;
use substrait::proto::set_rel::SetOp;
use substrait::proto::{
    AggregateFunction, AggregateRel, CrossRel, Expression, FetchRel, FilterRel, JoinRel,
    NamedStruct, ProjectRel, ReadRel, Rel, RelCommon, SetRel, SortRel,
};

use crate::elementwise::{depends, Elementwise};
use crate::emit::{self, project_emit, read_step, select};
use crate::error::{AdError, Result};
use crate::expr::{
    as_field, as_number, call, cast, field, fields_of, fp64, if_then, lit_bool, lit_f64,
    map_fields, null_f64, scalar_args, uncorrelated_scalar,
};
use crate::forward::{
    apply_emit, grouping_expressions, input, read_outputs, rel_name, rounds_under, subquery_rounds,
    width,
};
use crate::functions::{Extensions, Function, Functions};
use crate::optics::{subqueries, Compose, Cosmos, Exprs, Fold, Inputs, Setter};
use crate::reduce::{attains, no_rule, reduce_rule, whole_partition, Linear, Reduce};
use crate::relation::Table;

/// A column's tangent.
#[derive(Debug, Clone)]
pub(crate) enum Tan {
    /// It does not depend on a `wrt` column: no tangent, as if zero.
    Zero,
    /// Column `i` of the dual holds it.
    Col(usize),
    /// It depends on a `wrt` column, but has no tangent ddx can give.
    Refused(AdError),
}

impl Tan {
    fn varied(&self) -> bool {
        !matches!(self, Tan::Zero)
    }
}

/// A relation's dual: the relation's `width` columns, then the tangents
/// `tans` point to.
///
/// A program may push several directions forward at once ([`crate::jvp`]).
/// Each has its own tangent of every column, and they share the values, so
/// a relation is joined, filtered or grouped once for all of them.
#[derive(Debug, Clone)]
pub(crate) struct Dual {
    pub rel: Rel,
    pub width: usize,
    /// Along each direction, each column's tangent.
    pub tans: Vec<Vec<Tan>>,
    /// For each of the relation's columns, whether its last bits can change
    /// from run to run: whether it is computed by an aggregate, window or
    /// subquery that rounds (see [`Functions::rounds`]), as reverse mode's
    /// `jitters` decides it.
    pub jitters: Vec<bool>,
}

/// Where a read of a named table gets its tangents.
#[derive(Debug, Clone)]
pub(crate) enum Source {
    /// A `wrt` table, joined to the table `tangent` on its dims. That table
    /// holds the dims, then one tangent per value, in the table's order.
    /// There is one direction.
    Table { table: Table, tangent: String },
    /// A table some direction moves by a number: for each direction, the
    /// columns it moves and the number, their tangent at every row.
    Numbers(Vec<(Vec<usize>, f64)>),
    /// An earlier step, read from its dual: the table `dual`, whose columns
    /// are `columns`, the step's own first; the step's column `c` has the
    /// tangent `tans[k][c]` along direction `k`, a [`Tan::Col`] naming a
    /// column of the dual.
    Step {
        dual: String,
        columns: Vec<String>,
        tans: Vec<Vec<Tan>>,
        /// The step's [`Dual::jitters`].
        jitters: Vec<bool>,
    },
}

/// Where a read of the table with these names (and the schema the read
/// gives it) gets its tangents, or `None` for constant data.
pub(crate) type SourceFn<'a> =
    dyn FnMut(&[String], Option<&NamedStruct>) -> Result<Option<Source>> + 'a;

/// Builds duals of one plan's relations.
pub(crate) struct Dualizer<'a> {
    functions: &'a Functions,
    ew: Elementwise<'a>,
    /// The function declarations of the plan being written.
    pub ext: Extensions,
    /// How many directions tangents are pushed along.
    directions: usize,
    source: &'a mut SourceFn<'a>,
    /// [`Dualizer::reads_varied`]'s answers, by relation: the plan a dual is
    /// built of is borrowed for the whole build, so its relations stay put.
    varied: std::collections::HashMap<*const Rel, bool>,
}

impl<'a> Dualizer<'a> {
    /// A dualizer of plans that call `functions`, declaring what it writes
    /// in `ext`, which starts from `functions`' declarations: one `ext` across a program's steps keeps
    /// an anchor naming one function in all of them.
    pub fn with_extensions(
        ddx: &'a ddx_core::Ddx,
        functions: &'a Functions,
        ext: Extensions,
        directions: usize,
        source: &'a mut SourceFn<'a>,
    ) -> Self {
        Dualizer {
            functions,
            ew: Elementwise::new(ddx, functions),
            ext,
            directions,
            source,
            varied: std::collections::HashMap::new(),
        }
    }

    /// The dual of `rel`.
    ///
    /// A chain of single-input relations can be hundreds deep (a program's
    /// region step is a projection per batch of columns), deeper than a
    /// 2 MB worker stack allows for recursion. So the chain is walked down
    /// with a loop, and each relation's dual built over its input's on the
    /// way back up; only joins and unions recurse.
    pub fn dual(&mut self, rel: &Rel) -> Result<Dual> {
        self.dual_wanted(rel, None)
    }

    /// [`Dualizer::dual`], computing only the tangents `wanted` asks for:
    /// `wanted[c][k]` is whether output column `c`'s tangent along direction
    /// `k` is needed. Propagated top-down through the outer chain of
    /// single-input relations so `n` expressions along `n` directions compute
    /// only the pairs asked for, not all `n²`.
    pub fn dual_wanted(&mut self, rel: &Rel, wanted: Option<&[Vec<bool>]>) -> Result<Dual> {
        let mut chain: Vec<&RelType> = Vec::new();
        let mut cur = rel;
        let mut d = loop {
            if !self.reads_varied(cur)? {
                let width = width(cur)?;
                break Dual {
                    rel: cur.clone(),
                    width,
                    tans: vec![vec![Tan::Zero; width]; self.directions],
                    jitters: vec![rounds_under(self.functions, cur)?; width],
                };
            }
            let kind = cur
                .rel_type
                .as_ref()
                .ok_or_else(|| AdError::InvalidPlan("an empty relation".into()))?;
            self.refuse_varied_subqueries(kind)?;
            let below = match kind {
                RelType::Project(p) => &p.input,
                RelType::Filter(f) => &f.input,
                RelType::Sort(s) => &s.input,
                RelType::Fetch(f) => &f.input,
                RelType::Aggregate(a) => &a.input,
                RelType::Read(r) => break self.read(r)?,
                RelType::Join(j) => break self.join(j)?,
                RelType::Cross(c) => break self.cross(c)?,
                RelType::Set(s) => break self.set(s)?,
                other => {
                    return Err(AdError::NotImplemented(format!(
                        "a {} relation on the path from a wrt table to the output",
                        rel_name(other)
                    )))
                }
            };
            chain.push(kind);
            cur = input(below)?;
        };
        let mut direct_wanted = self.chain_wanted(&chain, wanted)?;
        while let (Some(kind), Some(w)) = (chain.pop(), direct_wanted.pop()) {
            d = match kind {
                RelType::Project(p) => self.project(p, d, w.as_deref())?,
                RelType::Filter(f) => self.filter(f, d)?,
                RelType::Sort(s) => self.sort(s, d)?,
                RelType::Fetch(f) => self.fetch(f, d)?,
                RelType::Aggregate(a) => self.aggregate(a, d, w.as_deref())?,
                _ => unreachable!("only single-input relations are chained"),
            };
        }
        Ok(d)
    }

    /// Propagate `wanted` top-down through `chain`, returning for each
    /// relation its direct-column mask (before its `emit`), or `None` when
    /// every tangent is computed.
    fn chain_wanted(
        &self,
        chain: &[&RelType],
        wanted: Option<&[Vec<bool>]>,
    ) -> Result<Vec<Option<Vec<Vec<bool>>>>> {
        let mut out_masks = Vec::with_capacity(chain.len());
        let mut cur = wanted.map(|w| w.to_vec());
        for &kind in chain {
            let Some(out) = cur.take() else {
                out_masks.push(None);
                continue;
            };
            match kind {
                RelType::Filter(f) => {
                    let w_in = width(input(&f.input)?)?;
                    cur = Some(unemit(f.common.as_ref(), w_in, &out, self.directions)?);
                    out_masks.push(None);
                }
                RelType::Sort(s) => {
                    let w_in = width(input(&s.input)?)?;
                    cur = Some(unemit(s.common.as_ref(), w_in, &out, self.directions)?);
                    out_masks.push(None);
                }
                RelType::Fetch(f) => {
                    let w_in = width(input(&f.input)?)?;
                    cur = Some(unemit(f.common.as_ref(), w_in, &out, self.directions)?);
                    out_masks.push(None);
                }
                RelType::Project(p) => {
                    let w_in = width(input(&p.input)?)?;
                    let m = p.expressions.len();
                    let direct = unemit(p.common.as_ref(), w_in + m, &out, self.directions)?;
                    let mut next = direct[..w_in].to_vec();
                    let mut ok = true;
                    for (i, e) in p.expressions.iter().enumerate() {
                        if direct[w_in + i].iter().any(|&b| b) {
                            match fields_of(e) {
                                Ok(fs) => {
                                    for f in fs {
                                        if let Some(row) = next.get_mut(f) {
                                            for (dst, &src) in row.iter_mut().zip(&direct[w_in + i])
                                            {
                                                *dst |= src;
                                            }
                                        }
                                    }
                                }
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    out_masks.push(Some(direct));
                    cur = ok.then_some(next);
                }
                RelType::Aggregate(a) => {
                    let groupings = grouping_expressions(a)?;
                    let g = groupings.len();
                    let m = a.measures.len();
                    let w_in = width(input(&a.input)?)?;
                    let direct = unemit(a.common.as_ref(), g + m, &out, self.directions)?;
                    let mut next = vec![vec![false; self.directions]; w_in];
                    let mut ok = true;
                    let mut mark = |e: &Expression, mask: &[bool]| {
                        match fields_of(e) {
                            Ok(fs) => {
                                for f in fs {
                                    if let Some(row) = next.get_mut(f) {
                                        for (dst, &src) in row.iter_mut().zip(mask) {
                                            *dst |= src;
                                        }
                                    }
                                }
                            }
                            Err(_) => ok = false,
                        }
                    };
                    for (i, grp) in groupings.iter().enumerate() {
                        if direct[i].iter().any(|&b| b) {
                            mark(grp, &direct[i]);
                        }
                    }
                    for (i, meas) in a.measures.iter().enumerate() {
                        if direct[g + i].iter().any(|&b| b) {
                            if let Some(f) = &meas.measure {
                                for arg in value_args(&f.arguments) {
                                    mark(arg, &direct[g + i]);
                                }
                            }
                            if let Some(filter) = &meas.filter {
                                mark(filter, &direct[g + i]);
                            }
                        }
                    }
                    out_masks.push(Some(direct));
                    cur = ok.then_some(next);
                }
                _ => unreachable!("only single-input relations are chained"),
            }
        }
        Ok(out_masks)
    }

    /// `tan`, NULL where `value` is NULL and 0 where it is NULL beside a
    /// value that is not (see the module docs).
    ///
    /// Written with the NULL in the `ELSE`: where neither can be NULL (`ln(x)`
    /// of a NOT NULL `x`, along a number), DataFusion's logical and physical
    /// plans disagree on whether `CASE WHEN … IS NULL THEN NULL ELSE …` can,
    /// and it refuses to run the step.
    pub fn masked(&mut self, value: Expression, tan: Expression) -> Expression {
        let is_null = self.ext.anchor(Function::IsNull);
        let is_not_null = self.ext.anchor(Function::IsNotNull);
        let tan = if_then(vec![(call(is_null, vec![tan.clone()]), lit_f64(0.0))], tan);
        if_then(vec![(call(is_not_null, vec![value]), tan)], null_f64())
    }

    /// Does anything under `rel` read a table with tangents? Conservatively
    /// true for a subquery that is not an uncorrelated scalar one.
    ///
    /// Each relation's answer is remembered, so a plan is walked once in all:
    /// [`Dualizer::dual`] asks at every level, and walking the subtree each
    /// time made the rewrite quadratic in a plan's depth.
    fn reads_varied(&mut self, rel: &Rel) -> Result<bool> {
        let key = rel as *const Rel;
        if let Some(&v) = self.varied.get(&key) {
            return Ok(v);
        }
        // Post-order: a relation's answer once its inputs' are known.
        let mut stack: Vec<(&Rel, bool)> = vec![(rel, false)];
        while let Some((r, ready)) = stack.pop() {
            let k = r as *const Rel;
            if self.varied.contains_key(&k) {
                continue;
            }
            let Some(kind) = &r.rel_type else {
                self.varied.insert(k, false);
                continue;
            };
            if let RelType::Read(read) = kind {
                let v = match &read.read_type {
                    Some(ReadType::NamedTable(t)) => {
                        (self.source)(&t.names, read.base_schema.as_ref())?.is_some()
                    }
                    _ => false,
                };
                self.varied.insert(k, v);
                continue;
            }
            let mut below: Vec<&Rel> = Inputs.to_vec(kind);
            let mut correlated = false;
            Exprs
                .then(subqueries())
                .each(kind, |sq| match uncorrelated_scalar(sq) {
                    Some(inner) => below.push(inner),
                    None => correlated = true,
                });
            if ready {
                let v = correlated
                    || below
                        .iter()
                        .any(|b| self.varied.get(&(*b as *const Rel)) == Some(&true));
                self.varied.insert(k, v);
            } else {
                stack.push((r, true));
                stack.extend(below.into_iter().map(|b| (b, false)));
            }
        }
        Ok(self.varied[&key])
    }

    /// A subquery in a relation on the varied path is carried through as a
    /// constant, which is only right if it reads nothing varied.
    fn refuse_varied_subqueries(&mut self, kind: &RelType) -> Result<()> {
        for sq in Exprs.then(subqueries()).to_vec(kind) {
            let varied = match uncorrelated_scalar(sq) {
                Some(inner) => self.reads_varied(inner)?,
                None => true,
            };
            if varied {
                return Err(AdError::NotImplemented(
                    "a subquery that is correlated, or reads a wrt table, inside an \
                     expression on the path from a wrt table to the output; write it as a \
                     join"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// The tangent of `e`, an expression over the columns of a dual whose
    /// tangents are `tans`. `None` when `e` depends on no varied column; 0
    /// when it depends on one only through conditions (a `CASE` test, a
    /// comparison), as jax.jvp and grad give.
    fn tangent_of(&mut self, e: &Expression, tans: &[Tan]) -> Result<Option<Expression>> {
        Ok(self.terms_of(e, tans)?.map(|terms| {
            let terms = self.merged(terms);
            self.sum_of(terms)
        }))
    }

    /// Terms that share a tangent, as one: `Σ cᵢ · t` is `(Σ cᵢ) · t`.
    /// `sin(v) + 0.1 * v` then has the one term `(cos(v) + 0.1) · v̇`, as the
    /// partials of the whole expression give it, rather than a term per
    /// read of `v`.
    ///
    /// A coefficient is NULL only where its term's value is (the calls that
    /// skip a NULL argument, `greatest` and `least`, are differentiated whole:
    /// see [`Dualizer::call_terms`]), so a merged sum needs no NULL guard.
    fn merged(&mut self, terms: Vec<Term>) -> Vec<Expression> {
        let add = self.ext.anchor(Function::Add);
        let mul = self.ext.anchor(Function::Multiply);
        let mut order: Vec<Vec<u8>> = Vec::new();
        let mut by: std::collections::HashMap<Vec<u8>, (Vec<Option<Expression>>, Expression)> =
            std::collections::HashMap::new();
        for (c, t) in terms {
            let key = prost::Message::encode_to_vec(&t);
            match by.get_mut(&key) {
                Some((cs, _)) => cs.push(c),
                None => {
                    order.push(key.clone());
                    by.insert(key, (vec![c], t));
                }
            }
        }
        order
            .into_iter()
            .map(|k| {
                let (cs, t) = by.remove(&k).expect("every key was inserted");
                let c = match <[Option<Expression>; 1]>::try_from(cs) {
                    Ok([c]) => c,
                    Err(cs) => cs
                        .into_iter()
                        .map(|c| c.unwrap_or_else(|| lit_f64(1.0)))
                        .reduce(|x, y| call(add, vec![x, y])),
                };
                match c {
                    Some(c) => call(mul, vec![c, t]),
                    None => t,
                }
            })
            .collect()
    }

    /// `e`'s tangent as terms to add, `None` when `e` depends on no varied
    /// column.
    ///
    /// Forward mode over the expression's tree, as dual numbers are: a call's
    /// terms are `∂f/∂aᵢ · t` for each term `t` of each argument's tangent,
    /// the partials taken over the call's own arguments only, and a `CASE`'s
    /// tangent is a `CASE` of its branches' under the same conditions.
    /// Partials of the whole expression copied every condition into each
    /// variable's partial (a sum of n terms inside a `CASE` over all n, a
    /// fan-in, grew as n²). The terms stay a flat list up the tree and are
    /// summed once, by [`Dualizer::sum_of`], where the tangent is used:
    /// summing at every call wrote each term twice per level (its NULL
    /// guard), 2ⁿ for n nested sums.
    fn terms_of(&mut self, e: &Expression, tans: &[Tan]) -> Result<Option<Vec<Term>>> {
        let varied = |f: usize| tans.get(f).is_some_and(Tan::varied);
        if !depends(self.functions, e, &varied)? {
            return Ok(None);
        }
        Ok(Some(match &e.rex_type {
            Some(RexType::Selection(_)) if as_field(e).is_some() => {
                match as_field(e).and_then(|f| tans.get(f)) {
                    Some(Tan::Col(j)) => vec![(None, field(*j))],
                    Some(Tan::Refused(why)) => return Err(why.clone()),
                    _ => Vec::new(),
                }
            }
            Some(RexType::IfThen(it)) => {
                let mut any = false;
                let mut clauses = Vec::with_capacity(it.ifs.len());
                for clause in &it.ifs {
                    let t = match &clause.then {
                        Some(r) => self.tangent_of(r, tans)?,
                        None => None,
                    };
                    any |= t.is_some();
                    let condition = clause.r#if.clone().unwrap_or_else(|| lit_bool(false));
                    clauses.push((condition, t.unwrap_or_else(|| lit_f64(0.0))));
                }
                let otherwise = match it.r#else.as_deref() {
                    Some(r) => self.tangent_of(r, tans)?,
                    None => None,
                };
                any |= otherwise.is_some();
                if any {
                    vec![(
                        None,
                        if_then(clauses, otherwise.unwrap_or_else(|| lit_f64(0.0))),
                    )]
                } else {
                    Vec::new()
                }
            }
            Some(RexType::Cast(c)) if casts_to_float(c) => match c.input.as_deref() {
                Some(x) => self.terms_of(x, tans)?.unwrap_or_default(),
                None => Vec::new(),
            },
            Some(RexType::ScalarFunction(f)) => match self.call_terms(f, tans)? {
                Some(terms) => terms,
                None => self.whole_terms(e, tans)?,
            },
            _ => self.whole_terms(e, tans)?,
        }))
    }

    /// A call's tangent terms, `∂f/∂aᵢ · t` for each term `t` of each varied
    /// argument's tangent, the partials taken with respect to the call's
    /// arguments alone: each varied argument becomes a placeholder field for
    /// `ddx-core`, and the argument itself takes its place in the partial
    /// after. `None` if a partial still reads a placeholder (a rule `ddx-core`
    /// writes in a form this does not follow, or a call that skips a NULL
    /// argument): the caller differentiates the whole expression then.
    fn call_terms(
        &mut self,
        f: &substrait::proto::expression::ScalarFunction,
        tans: &[Tan],
    ) -> Result<Option<Vec<Term>>> {
        // `greatest` and `least` skip a NULL argument, and `ddx-core`'s rule
        // puts each argument's partial inside the branch where it wins. Taken
        // over placeholders here, a skipped argument's terms would be
        // multiplied by its 0 outside that branch, and 0 · NULL is NULL:
        // `greatest(a * b, a)` with `b` NULL would lose `ȧ`. Whole, then.
        if matches!(
            self.functions.name(f.function_reference)?,
            "greatest" | "least"
        ) {
            return Ok(None);
        }
        let args = scalar_args(f)?;
        let mut arg_terms = Vec::with_capacity(args.len());
        for a in &args {
            arg_terms.push(self.terms_of(a, tans)?);
        }
        if arg_terms.iter().all(Option::is_none) {
            return Ok(Some(Vec::new()));
        }
        let mut node = f.clone();
        node.arguments = args
            .iter()
            .enumerate()
            .map(|(i, a)| {
                value_arg(match arg_terms[i] {
                    Some(_) => field(SLOT + i),
                    None => (*a).clone(),
                })
            })
            .collect();
        #[allow(deprecated)]
        node.args.clear();
        let node = Expression {
            rex_type: Some(RexType::ScalarFunction(node)),
        };
        let partials = self.ew.partials(&node, &|x| x >= SLOT, &mut self.ext)?;
        let mul = self.ext.anchor(Function::Multiply);
        let mut terms = Vec::new();
        for (x, d) in partials {
            let Some(inner) = arg_terms.get(x.wrapping_sub(SLOT)).and_then(Option::as_ref) else {
                continue;
            };
            let d = substitute(&d, &args);
            if fields_of(&d)?.into_iter().any(|k| k >= SLOT) {
                return Ok(None);
            }
            let one = as_number(&d) == Some(1.0);
            terms.extend(inner.iter().map(|(c, t)| {
                let c = match (one, c) {
                    (true, c) => c.clone(),
                    (false, None) => Some(d.clone()),
                    (false, Some(c)) => Some(call(mul, vec![d.clone(), c.clone()])),
                };
                (c, t.clone())
            }));
        }
        Ok(Some(terms))
    }

    /// `e`'s tangent terms from the partials of the whole expression: for an
    /// expression [`Dualizer::terms_of`] has no structural rule for.
    fn whole_terms(&mut self, e: &Expression, tans: &[Tan]) -> Result<Vec<Term>> {
        let varied = |f: usize| tans.get(f).is_some_and(Tan::varied);
        let partials = self.ew.partials(e, &varied, &mut self.ext)?;
        let mut terms = Vec::new();
        for (x, d) in partials {
            let dx = match &tans[x] {
                Tan::Col(j) => field(*j),
                Tan::Refused(why) => return Err(why.clone()),
                Tan::Zero => continue,
            };
            terms.push(((as_number(&d) != Some(1.0)).then_some(d), dx));
        }
        Ok(terms)
    }

    /// The sum of tangent terms, 0 if there are none. A NULL term is a NULL
    /// input, which moves nothing (the module docs' NULL rule): it adds 0, or
    /// `coalesce(a, 0) + b` with `a` NULL would lose `ḃ`. A lone term is left
    /// as it is; a reader masks it.
    fn sum_of(&mut self, mut terms: Vec<Expression>) -> Expression {
        let add = self.ext.anchor(Function::Add);
        let is_null = self.ext.anchor(Function::IsNull);
        if terms.len() > 1 {
            terms = terms
                .into_iter()
                .map(|t| if_then(vec![(call(is_null, vec![t.clone()]), lit_f64(0.0))], t))
                .collect();
        }
        terms
            .into_iter()
            .reduce(|a, b| call(add, vec![a, b]))
            .unwrap_or_else(|| lit_f64(0.0))
    }

    /// The dual of a relation whose direct output (before its emit) is
    /// `direct` columns wide with tangents `tans`, its emit `common`. The
    /// relation itself is `build(emit)`, given the emit to write.
    fn emitted(
        &self,
        common: Option<&RelCommon>,
        width: usize,
        tans: &[Vec<Tan>],
        jitters: &[bool],
        build: impl FnOnce(Option<RelCommon>) -> Rel,
        direct_of: &dyn Fn(usize) -> usize,
    ) -> Result<Dual> {
        let outputs = apply_emit(common, (0..width).collect())?;
        let out_jitters = outputs.iter().map(|&o| jitters[o]).collect();
        let mut emit: Vec<usize> = outputs.iter().map(|&o| direct_of(o)).collect();
        let n = outputs.len();
        let out_tans = moved(tans, &outputs, |_, j| {
            emit.push(j);
            emit.len() - 1
        });
        // The relation's direct columns are its own, then one per tangent.
        // An emit that keeps them all, in order, needs no projection.
        let direct = width + carried(tans);
        let identity = emit.len() == direct && emit.iter().enumerate().all(|(i, &c)| i == c);
        Ok(Dual {
            rel: if identity {
                build(None)
            } else {
                with_emit(build(None), emit)
            },
            width: n,
            tans: out_tans,
            jitters: out_jitters,
        })
    }

    fn read(&mut self, r: &ReadRel) -> Result<Dual> {
        let Some(ReadType::NamedTable(t)) = &r.read_type else {
            return Err(AdError::Internal(
                "reads_varied() let through a read that is not a named table".into(),
            ));
        };
        let source = (self.source)(&t.names, r.base_schema.as_ref())?
            .ok_or_else(|| AdError::Internal("a varied read with no source".into()))?;
        let outputs = apply_emit(r.common.as_ref(), read_outputs(r)?)?;
        let filter = r.filter.as_deref().cloned();
        match source {
            Source::Table { table, tangent } => {
                let schema = table.schema.clone();
                let w = schema.names.len();
                let (k, v) = (table.dims.len(), table.values.len());
                let columns: Vec<String> = table
                    .dims
                    .iter()
                    .chain(&table.values)
                    .map(|&c| table.columns()[c].clone())
                    .collect();
                let base = emit::read(t.names.clone(), schema, filter, None);
                let same = self.ext.anchor(Function::IsNotDistinctFrom);
                let and = self.ext.anchor(Function::And);
                let cond = table
                    .dims
                    .iter()
                    .enumerate()
                    .map(|(i, &d)| call(same, vec![field(d), field(w + i)]))
                    .reduce(|a, b| call(and, vec![a, b]))
                    .expect("a wrt table has a dim");
                let joined = emit::join(base, read_step(&tangent, columns), cond, JoinType::Left);
                let mut exprs = Vec::new();
                let mut emit: Vec<usize> = outputs.clone();
                let mut tans = Vec::with_capacity(outputs.len());
                for &o in &outputs {
                    match table.values.iter().position(|&x| x == o) {
                        Some(j) => {
                            let t = cast(field(w + k + j), fp64());
                            exprs.push(self.masked(field(o), t));
                            emit.push(w + k + v + exprs.len() - 1);
                            tans.push(Tan::Col(emit.len() - 1));
                        }
                        None => tans.push(Tan::Zero),
                    }
                }
                Ok(Dual {
                    rel: project_emit(joined, exprs, Some(emit)),
                    width: outputs.len(),
                    tans: vec![tans],
                    jitters: vec![false; outputs.len()],
                })
            }
            Source::Numbers(along) => {
                let schema = r.base_schema.clone().ok_or_else(|| {
                    AdError::Internal(format!("the read of `{}` has no schema", t.names.join(".")))
                })?;
                let w = schema.names.len();
                let is_null = self.ext.anchor(Function::IsNull);
                let mut exprs = Vec::new();
                let mut emit: Vec<usize> = outputs.clone();
                let mut tans = Vec::with_capacity(along.len());
                for (values, number) in along {
                    let mut out = Vec::with_capacity(outputs.len());
                    for &o in &outputs {
                        out.push(if values.contains(&o) {
                            let null = (call(is_null, vec![field(o)]), null_f64());
                            exprs.push(if_then(vec![null], lit_f64(number)));
                            emit.push(w + exprs.len() - 1);
                            Tan::Col(emit.len() - 1)
                        } else {
                            Tan::Zero
                        });
                    }
                    tans.push(out);
                }
                let base = emit::read(t.names.clone(), schema, filter, None);
                Ok(Dual {
                    rel: project_emit(base, exprs, Some(emit)),
                    width: outputs.len(),
                    tans,
                    jitters: vec![false; outputs.len()],
                })
            }
            Source::Step {
                dual,
                columns,
                tans: step_tans,
                jitters: step_jitters,
            } => {
                // A read of a step names the columns it takes (a program's
                // steps read only what they use), so each is found by name,
                // and its tangent read beside it by its dual's name for it.
                let named: Vec<String> = r
                    .base_schema
                    .as_ref()
                    .map(|s| s.names.clone())
                    .unwrap_or_default();
                let step_columns = &columns[..step_jitters.len()];
                let picked = named
                    .iter()
                    .map(|n| {
                        step_columns.iter().position(|x| x == n).ok_or_else(|| {
                            AdError::Internal(format!(
                                "a read of `{dual}` names a column `{n}` it lacks"
                            ))
                        })
                    })
                    .collect::<Result<Vec<usize>>>()?;
                let mut read_columns = named;
                let read_tans = moved(&step_tans, &picked, |_, j| {
                    read_columns.push(columns[j].clone());
                    read_columns.len() - 1
                });
                let base = match filter {
                    Some(f) => emit::filter(read_step(&dual, read_columns), f),
                    None => read_step(&dual, read_columns),
                };
                let mut emit: Vec<usize> = outputs.clone();
                let tans = moved(&read_tans, &outputs, |_, j| {
                    emit.push(j);
                    emit.len() - 1
                });
                Ok(Dual {
                    rel: select(base, emit),
                    width: outputs.len(),
                    tans,
                    jitters: outputs.iter().map(|&o| step_jitters[picked[o]]).collect(),
                })
            }
        }
    }

    fn project(
        &mut self,
        p: &ProjectRel,
        d: Dual,
        wanted: Option<&[Vec<bool>]>,
    ) -> Result<Dual> {
        let w_in = d.width;
        let big = d.rel_width();
        let m = p.expressions.len();
        let mut tangent_exprs = Vec::new();
        // Tangents of MAX/MIN windows: they read the window's own column, so
        // they go in a second projection over this one.
        let mut deferred: Vec<(usize, usize, Expression)> = Vec::new();
        let mut expr_tans: Vec<Vec<Tan>> = vec![Vec::with_capacity(m); d.tans.len()];
        let mut jitters = d.jitters.clone();
        for (i, e) in p.expressions.iter().enumerate() {
            // A window's value can change from run to run as reverse mode
            // assumes it can, whatever its function.
            jitters.push(match &e.rex_type {
                Some(RexType::WindowFunction(_)) => true,
                _ => self.jitters(e, &d.jitters),
            });
            for (k, tans) in d.tans.iter().enumerate() {
                if !wanted.is_none_or(|w| w[w_in + i][k]) {
                    expr_tans[k].push(Tan::Zero);
                    continue;
                }
                let tan = if let Some(c) = as_field(e) {
                    // A bare reference is its column, tangent and all.
                    tans.get(c).cloned().unwrap_or(Tan::Zero)
                } else if let Some(RexType::WindowFunction(wf)) = &e.rex_type {
                    match self.window(wf, tans, &d.jitters, big + i)? {
                        WindowTan::Zero => Tan::Zero,
                        WindowTan::Refused(why) => Tan::Refused(why),
                        WindowTan::Now(t) => {
                            tangent_exprs.push(t);
                            Tan::Col(big + m + tangent_exprs.len() - 1)
                        }
                        WindowTan::Later(t) => {
                            deferred.push((k, i, t));
                            Tan::Zero // filled in below
                        }
                    }
                } else {
                    match self.tangent_of(e, tans) {
                        Ok(Some(t)) => {
                            tangent_exprs.push(t);
                            Tan::Col(big + m + tangent_exprs.len() - 1)
                        }
                        Ok(None) => Tan::Zero,
                        Err(why) => Tan::Refused(why),
                    }
                };
                expr_tans[k].push(tan);
            }
        }
        let q = tangent_exprs.len();
        let mut exprs = p.expressions.clone();
        exprs.extend(tangent_exprs);
        let mut rel = project_emit(d.rel, exprs, None);
        if !deferred.is_empty() {
            let base = big + m + q;
            let mut later = Vec::new();
            for (n, (k, i, t)) in deferred.into_iter().enumerate() {
                expr_tans[k][i] = Tan::Col(base + n);
                later.push(t);
            }
            rel = project_emit(rel, later, None);
        }
        // Direct columns: the input's dual, the expressions, their tangents.
        let tans = beside(&d.tans, &expr_tans, 0);
        let direct_of = |o: usize| if o < w_in { o } else { big + (o - w_in) };
        let common = p.common.as_ref();
        self.emitted(common, w_in + m, &tans, &jitters, |_| rel, &direct_of)
    }

    /// A window function's tangent, in a projection over a dual whose
    /// tangents are `tans` and [`Dual::jitters`] `jitters`; `at` is the
    /// window's own column.
    fn window(
        &mut self,
        wf: &WindowFunction,
        tans: &[Tan],
        jitters: &[bool],
        at: usize,
    ) -> Result<WindowTan> {
        let varied = |f: usize| tans.get(f).is_some_and(Tan::varied);
        let mut reads_varied = false;
        let args = value_args(&wf.arguments);
        for e in args
            .iter()
            .copied()
            .chain(&wf.partitions)
            .chain(wf.sorts.iter().filter_map(|s| s.expr.as_ref()))
        {
            reads_varied |= depends(self.functions, e, &varied)?;
        }
        if !reads_varied {
            return Ok(WindowTan::Zero);
        }
        let name = self.functions.name(wf.function_reference)?.to_string();
        let refuse = |what: &str| -> Result<WindowTan> {
            Ok(WindowTan::Refused(AdError::NotImplemented(format!(
                "a window function ({what}) whose result depends on a wrt column is used as a \
                 value that carries a tangent"
            ))))
        };
        let arg_varied = match args.as_slice() {
            [a] => depends(self.functions, a, &varied)?,
            _ => false,
        };
        let rule = reduce_rule(
            self.functions,
            wf.function_reference,
            wf.invocation,
            &wf.arguments,
        );
        let (rule, arg) = match rule {
            Ok(None) => return refuse(&name),
            Ok(Some(Reduce::Constant)) => return Ok(WindowTan::Zero),
            // Varied only through its partitions or ordering, a sum, mean or
            // extreme does not move, whatever its rule.
            _ if !arg_varied => return Ok(WindowTan::Zero),
            Ok(Some(Reduce::Of(rule, arg))) => (rule, arg.clone()),
            Err(e) => return Ok(WindowTan::Refused(e)),
        };
        let t = match self.tangent_of(&arg, tans) {
            Ok(Some(t)) => t,
            Ok(None) => return Ok(WindowTan::Zero),
            Err(e) => return Ok(WindowTan::Refused(e)),
        };
        let masked = self.masked(arg.clone(), t);
        if rule.extreme.is_none() {
            // Every row counts: the same window over the tangents.
            let mut tw = wf.clone();
            tw.arguments = vec![value_arg(masked)];
            tw.output_type = None;
            return Ok(WindowTan::Now(Expression {
                rex_type: Some(RexType::WindowFunction(tw)),
            }));
        }
        if !whole_partition(wf) {
            return refuse(&format!("a running {name} over an ordered frame"));
        }
        // The rows attaining the extreme (the window's own column) share
        // the tangent, over the same partition.
        let tolerant = self.jitters(&arg, jitters);
        let (f, counted) = self.counted(rule, arg, masked, field(at), tolerant);
        Ok(WindowTan::Later(crate::expr::window(
            f,
            vec![counted],
            wf.partitions.clone(),
        )))
    }

    /// The function and argument of the aggregate that renders `rule`'s
    /// linear form: the tangents of the rows that count (`masked`, NULL on
    /// the others), summed, or averaged when they share it. A row attains
    /// `extreme` by [`attains`], within its tolerance if `tolerant`.
    fn counted(
        &mut self,
        rule: Linear,
        arg: Expression,
        masked: Expression,
        extreme: Expression,
        tolerant: bool,
    ) -> (u32, Expression) {
        let counted = match rule.extreme {
            None => masked,
            Some(_) => {
                let attains = attains(&mut self.ext, arg, extreme, tolerant);
                if_then(vec![(attains, masked)], null_f64())
            }
        };
        let f = self.ext.anchor(if rule.shared {
            Function::Avg
        } else {
            Function::Sum
        });
        (f, counted)
    }

    fn filter(&mut self, f: &FilterRel, d: Dual) -> Result<Dual> {
        let (w, tans, jitters) = (d.width, d.tans.clone(), d.jitters.clone());
        let condition = f.condition.clone();
        self.emitted(
            f.common.as_ref(),
            w,
            &tans,
            &jitters,
            |common| Rel {
                rel_type: Some(RelType::Filter(Box::new(FilterRel {
                    common,
                    input: Some(Box::new(d.rel)),
                    condition,
                    advanced_extension: None,
                }))),
            },
            &|o| o,
        )
    }

    fn sort(&mut self, s: &SortRel, d: Dual) -> Result<Dual> {
        let (w, tans, jitters) = (d.width, d.tans.clone(), d.jitters.clone());
        let sorts = s.sorts.clone();
        self.emitted(
            s.common.as_ref(),
            w,
            &tans,
            &jitters,
            |common| Rel {
                rel_type: Some(RelType::Sort(Box::new(SortRel {
                    common,
                    input: Some(Box::new(d.rel)),
                    sorts,
                    advanced_extension: None,
                }))),
            },
            &|o| o,
        )
    }

    fn fetch(&mut self, f: &FetchRel, d: Dual) -> Result<Dual> {
        let (w, tans, jitters) = (d.width, d.tans.clone(), d.jitters.clone());
        self.emitted(
            f.common.as_ref(),
            w,
            &tans,
            &jitters,
            |common| Rel {
                rel_type: Some(RelType::Fetch(Box::new(FetchRel {
                    common,
                    input: Some(Box::new(d.rel)),
                    ..f.clone()
                }))),
            },
            &|o| o,
        )
    }

    fn join(&mut self, j: &JoinRel) -> Result<Dual> {
        let kind = JoinType::try_from(j.r#type).unwrap_or(JoinType::Unspecified);
        let l = self.dual(input(&j.left)?)?;
        let r = self.dual(input(&j.right)?)?;
        let (wl, wr) = (l.width, r.width);
        let big_l = l.rel_width();
        // The join's expressions read the left's columns, then the right's.
        let shift = |e: &Option<Box<Expression>>| -> Result<Option<Box<Expression>>> {
            e.as_deref()
                .map(|e| map_fields(e, &mut |f| Ok(if f < wl { f } else { f - wl + big_l })))
                .transpose()
                .map(|e| e.map(Box::new))
        };
        let expression = shift(&j.expression)?;
        let post_join_filter = shift(&j.post_join_filter)?;
        type Direct = Box<dyn Fn(usize) -> usize>;
        type Tans = Vec<Vec<Tan>>;
        let (width, tans, jitters, direct_of): (usize, Tans, Vec<bool>, Direct) = match kind {
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Outer => (
                wl + wr,
                beside(&l.tans, &r.tans, big_l),
                [&l.jitters[..], &r.jitters[..]].concat(),
                Box::new(move |o| if o < wl { o } else { big_l + (o - wl) }),
            ),
            JoinType::LeftSemi | JoinType::LeftAnti => {
                (wl, l.tans.clone(), l.jitters.clone(), Box::new(|o| o))
            }
            JoinType::RightSemi | JoinType::RightAnti => {
                (wr, r.tans.clone(), r.jitters.clone(), Box::new(|o| o))
            }
            other => {
                return Err(AdError::NotImplemented(format!(
                    "a {} join on the path from a wrt table to the output",
                    other.as_str_name()
                )))
            }
        };
        let (left, right) = (l.rel, r.rel);
        let r#type = j.r#type;
        self.emitted(
            j.common.as_ref(),
            width,
            &tans,
            &jitters,
            |common| Rel {
                rel_type: Some(RelType::Join(Box::new(JoinRel {
                    common,
                    left: Some(Box::new(left)),
                    right: Some(Box::new(right)),
                    expression,
                    post_join_filter,
                    r#type,
                    advanced_extension: None,
                }))),
            },
            &*direct_of,
        )
    }

    fn cross(&mut self, c: &CrossRel) -> Result<Dual> {
        let l = self.dual(input(&c.left)?)?;
        let r = self.dual(input(&c.right)?)?;
        let (wl, wr) = (l.width, r.width);
        let big_l = l.rel_width();
        let tans = beside(&l.tans, &r.tans, big_l);
        let jitters = [&l.jitters[..], &r.jitters[..]].concat();
        let (left, right) = (l.rel, r.rel);
        self.emitted(
            c.common.as_ref(),
            wl + wr,
            &tans,
            &jitters,
            |common| Rel {
                rel_type: Some(RelType::Cross(Box::new(CrossRel {
                    common,
                    left: Some(Box::new(left)),
                    right: Some(Box::new(right)),
                    advanced_extension: None,
                }))),
            },
            &|o| if o < wl { o } else { big_l + (o - wl) },
        )
    }

    fn aggregate(
        &mut self,
        a: &AggregateRel,
        d: Dual,
        wanted: Option<&[Vec<bool>]>,
    ) -> Result<Dual> {
        let groupings: Vec<Expression> = grouping_expressions(a)?.into_iter().cloned().collect();
        let g = groupings.len();
        let mut tans: Vec<Vec<Tan>> = vec![Vec::new(); d.tans.len()];
        let mut jitters: Vec<bool> = groupings
            .iter()
            .map(|k| self.jitters(k, &d.jitters))
            .collect();
        for (dir, (out, along)) in tans.iter_mut().zip(&d.tans).enumerate() {
            let varied = |f: usize| along.get(f).is_some_and(Tan::varied);
            for (i, k) in groupings.iter().enumerate() {
                if !wanted.is_none_or(|w| w[i][dir]) {
                    out.push(Tan::Zero);
                    continue;
                }
                out.push(if depends(self.functions, k, &varied)? {
                    Tan::Refused(AdError::NotImplemented(
                        "a tangent through a GROUP BY key: the aggregate groups by a value that \
                         depends on a wrt column, and that value is then used as a number (a \
                         SELECT DISTINCT groups by every column it returns, so one over such a \
                         column is the same)"
                            .into(),
                    ))
                } else {
                    Tan::Zero
                });
            }
        }
        // Windows the MAX and MIN rules read: each the extreme of a measure's
        // argument over its group, appended to the input.
        let mut windows = Vec::new();
        let mut tangent_measures = Vec::new();
        let base = d.rel_width();
        let m = a.measures.len();
        for (i, measure) in a.measures.iter().enumerate() {
            jitters.push(self.measure_jitters(measure, &d.jitters));
            for (dir, (out, along)) in tans.iter_mut().zip(&d.tans).enumerate() {
                if !wanted.is_none_or(|w| w[g + i][dir]) {
                    out.push(Tan::Zero);
                    continue;
                }
                let tan = self.measure(measure, &groupings, along, &d.jitters, base, &mut windows);
                out.push(match tan {
                    Ok(Some(tm)) => {
                        tangent_measures.push(tm);
                        Tan::Col(g + m + tangent_measures.len() - 1)
                    }
                    Ok(None) => Tan::Zero,
                    Err(why) => Tan::Refused(why),
                });
            }
        }
        let mut rel_input = if windows.is_empty() {
            d.rel
        } else {
            project_emit(d.rel, windows.clone(), None)
        };
        // Each tangent measure's argument as a column beneath it, so the
        // measure reads a column, not the expression. DataFusion names an
        // aggregate's output after its expression, and a tangent reads its
        // input's tangent more than once (`masked`): written into the
        // measure, it doubled at every aggregate above, 2ⁿ for n layers.
        let at = base + windows.len();
        let mut args = Vec::new();
        for tm in tangent_measures.iter_mut() {
            if let Some(f) = tm.measure.as_mut() {
                for arg in f.arguments.iter_mut() {
                    if let Some(ArgType::Value(e)) = arg.arg_type.as_mut() {
                        args.push(std::mem::replace(e, field(at + args.len())));
                    }
                }
            }
        }
        if !args.is_empty() {
            rel_input = project_emit(rel_input, args, None);
        }
        let mut measures = a.measures.clone();
        // An ordering changes no extreme (see `crate::reduce`), so the dual's
        // copy of one drops it. DataFusion fails to run an ordered MAX beside
        // the window its tangent reads ("number of columns must match number
        // of fields"); the same shape written as SQL runs, and the cause in
        // the plan ddx writes is not yet found.
        for m in measures.iter_mut().filter_map(|m| m.measure.as_mut()) {
            let rule = reduce_rule(
                self.functions,
                m.function_reference,
                m.invocation,
                &m.arguments,
            );
            if let Ok(Some(Reduce::Of(
                Linear {
                    extreme: Some(_), ..
                },
                _,
            ))) = rule
            {
                m.sorts.clear();
            }
        }
        measures.extend(tangent_measures);
        let template = a.clone();
        self.emitted(
            a.common.as_ref(),
            g + m,
            &tans,
            &jitters,
            |common| Rel {
                rel_type: Some(RelType::Aggregate(Box::new(AggregateRel {
                    common,
                    input: Some(Box::new(rel_input)),
                    measures,
                    advanced_extension: None,
                    ..template
                }))),
            },
            &|o| o,
        )
    }

    /// A measure's tangent measure over the aggregate's input, a dual with
    /// the tangents `tans` and [`Dual::jitters`] `jitters`, or `None` when
    /// it has none. `windows` collects the windows it reads, appended to the
    /// input after `base` columns: an extreme's is the same along every
    /// direction, and written once.
    fn measure(
        &mut self,
        measure: &Measure,
        groupings: &[Expression],
        tans: &[Tan],
        jitters: &[bool],
        base: usize,
        windows: &mut Vec<Expression>,
    ) -> Result<Option<Measure>> {
        let f = measure
            .measure
            .as_ref()
            .ok_or_else(|| AdError::InvalidPlan("an aggregate measure with no function".into()))?;
        let varied = |c: usize| tans.get(c).is_some_and(Tan::varied);
        let args = value_args(&f.arguments);
        let mut arg_varied = false;
        for e in &args {
            arg_varied |= depends(self.functions, e, &varied)?;
        }
        if !arg_varied {
            return Ok(None);
        }
        let rule = reduce_rule(
            self.functions,
            f.function_reference,
            f.invocation,
            &f.arguments,
        )?;
        let (rule, arg) = match rule {
            Some(Reduce::Of(rule, arg)) => (rule, arg.clone()),
            // A count of varied values moves with none of them: tangent 0,
            // as grad gives it gradient 0.
            Some(Reduce::Constant) => {
                let sum = self.ext.anchor(Function::Sum);
                return Ok(Some(Measure {
                    measure: Some(AggregateFunction {
                        function_reference: sum,
                        arguments: vec![value_arg(lit_f64(0.0))],
                        invocation: AggregationInvocation::All as i32,
                        phase: f.phase,
                        ..Default::default()
                    }),
                    filter: None,
                }));
            }
            None => return Err(no_rule(self.functions.name(f.function_reference)?)),
        };
        if measure.filter.is_some() {
            return Err(AdError::NotImplemented(
                "an aggregate with a FILTER clause over values that depend on a wrt column".into(),
            ));
        }
        let Some(t) = self.tangent_of(&arg, tans)? else {
            return Ok(None);
        };
        // An extreme's rows are found by a window over the group, never by
        // comparing with the aggregate. NaN is left out of the window, as
        // DataFusion's grouped MAX leaves it out.
        let extreme = match rule.extreme {
            None => null_f64(),
            Some(extreme) => {
                let isnan = self.ext.anchor(Function::IsNan);
                let extreme = self.ext.anchor(extreme);
                let skip_nan = if_then(
                    vec![(call(isnan, vec![arg.clone()]), null_f64())],
                    arg.clone(),
                );
                let w = crate::expr::window(extreme, vec![skip_nan], groupings.to_vec());
                let at = windows.iter().position(|x| *x == w).unwrap_or_else(|| {
                    windows.push(w);
                    windows.len() - 1
                });
                field(base + at)
            }
        };
        let masked = self.masked(arg.clone(), t);
        let tolerant = self.jitters(&arg, jitters);
        let (function_reference, counted) = self.counted(rule, arg, masked, extreme, tolerant);
        Ok(Some(Measure {
            measure: Some(AggregateFunction {
                function_reference,
                arguments: vec![value_arg(counted)],
                invocation: AggregationInvocation::All as i32,
                phase: f.phase,
                ..Default::default()
            }),
            filter: None,
        }))
    }

    /// Can `e`, over columns whose [`Dual::jitters`] are `jitters`, change
    /// in its last bits from run to run? If it reads a column that can, or
    /// a subquery that rounds. Unknown, it can.
    fn jitters(&self, e: &Expression, jitters: &[bool]) -> bool {
        subquery_rounds(self.functions, e).unwrap_or(true)
            || fields_of(e).map_or(true, |fields| {
                fields
                    .into_iter()
                    .any(|c| jitters.get(c).copied().unwrap_or(true))
            })
    }

    /// Can `measure`'s value change in its last bits from run to run? If
    /// its function rounds, or it reads a value that can.
    fn measure_jitters(&self, measure: &Measure, jitters: &[bool]) -> bool {
        let Some(f) = &measure.measure else {
            return true;
        };
        self.functions.rounds(f.function_reference).unwrap_or(true)
            || value_args(&f.arguments)
                .into_iter()
                .any(|e| self.jitters(e, jitters))
    }

    fn set(&mut self, s: &SetRel) -> Result<Dual> {
        if SetOp::try_from(s.op) != Ok(SetOp::UnionAll) {
            return Err(AdError::NotImplemented(
                "a set operation other than UNION ALL on the path from a wrt table to the \
                 output"
                    .into(),
            ));
        }
        let duals = s
            .inputs
            .iter()
            .map(|r| self.dual(r))
            .collect::<Result<Vec<_>>>()?;
        let w = duals
            .first()
            .ok_or_else(|| AdError::InvalidPlan("a set operation with no inputs".into()))?
            .width;
        // A column has a tangent if any input gives it one.
        let mut out: Vec<Vec<Tan>> = vec![vec![Tan::Zero; w]; self.directions];
        for d in &duals {
            for (out, along) in out.iter_mut().zip(&d.tans) {
                for (out, t) in out.iter_mut().zip(along) {
                    match (&*out, t) {
                        (Tan::Refused(_), _) | (_, Tan::Zero) => {}
                        (_, Tan::Refused(why)) => *out = Tan::Refused(why.clone()),
                        (_, Tan::Col(_)) => *out = Tan::Col(0),
                    }
                }
            }
        }
        // A column can change from run to run if any input's can.
        let mut jitters = vec![false; w];
        for d in &duals {
            for (j, &x) in jitters.iter_mut().zip(&d.jitters) {
                *j |= x;
            }
        }
        let carried: Vec<(usize, usize)> = (0..out.len())
            .flat_map(|k| (0..w).map(move |c| (k, c)))
            .filter(|&(k, c)| matches!(out[k][c], Tan::Col(_)))
            .collect();
        let inputs = duals
            .into_iter()
            .map(|d| {
                let big = d.rel_width();
                let mut emit: Vec<usize> = (0..w).collect();
                let mut zeros = Vec::new();
                for &(k, c) in &carried {
                    match d.tans[k][c] {
                        Tan::Col(j) => emit.push(j),
                        _ => {
                            zeros.push(lit_f64(0.0));
                            emit.push(big + zeros.len() - 1);
                        }
                    }
                }
                project_emit(d.rel, zeros, Some(emit))
            })
            .collect();
        for (n, &(k, c)) in carried.iter().enumerate() {
            out[k][c] = Tan::Col(w + n);
        }
        let set = Rel {
            rel_type: Some(RelType::Set(SetRel {
                common: None,
                inputs,
                op: s.op,
                advanced_extension: None,
            })),
        };
        self.emitted(s.common.as_ref(), w, &out, &jitters, |_| set, &|o| o)
    }
}

impl Dual {
    /// Its number of columns, values and tangents.
    pub fn rel_width(&self) -> usize {
        self.width + carried(&self.tans)
    }
}

/// The tangents of the columns `picked`, along each direction, each that is a
/// column where `place(column, tangent)` puts it.
pub(crate) fn moved(
    tans: &[Vec<Tan>],
    picked: &[usize],
    mut place: impl FnMut(usize, usize) -> usize,
) -> Vec<Vec<Tan>> {
    let mut out = Vec::with_capacity(tans.len());
    for along in tans {
        let mut row = Vec::with_capacity(picked.len());
        for &c in picked {
            row.push(match &along[c] {
                Tan::Col(j) => Tan::Col(place(c, *j)),
                other => other.clone(),
            });
        }
        out.push(row);
    }
    out
}

/// How many columns hold a tangent of `tans`, along every direction.
fn carried(tans: &[Vec<Tan>]) -> usize {
    tans.iter()
        .flatten()
        .filter(|t| matches!(t, Tan::Col(_)))
        .count()
}

/// Along each direction, `left`'s tangents then `right`'s, whose columns
/// come `shift` later.
fn beside(left: &[Vec<Tan>], right: &[Vec<Tan>], shift: usize) -> Vec<Vec<Tan>> {
    left.iter()
        .zip(right)
        .map(|(l, r)| {
            let r = r.iter().map(|t| match t {
                Tan::Col(c) => Tan::Col(shift + c),
                other => other.clone(),
            });
            l.iter().cloned().chain(r).collect()
        })
        .collect()
}

/// A window function's tangent.
enum WindowTan {
    Zero,
    Refused(AdError),
    /// An expression in the same projection.
    Now(Expression),
    /// An expression in a projection over it, which can read the window.
    Later(Expression),
}

/// `rel` with only the columns `emit` picks: as its own emit if it is a
/// projection without one, else through a projection over it. An emit
/// only on a projection: DuckDB's consumer ignores one on anything else.
fn with_emit(rel: Rel, emit: Vec<usize>) -> Rel {
    match rel.rel_type {
        Some(RelType::Project(p)) if p.common.is_none() => {
            let ProjectRel {
                input, expressions, ..
            } = *p;
            let input = input.map(|b| *b).unwrap_or_default();
            project_emit(input, expressions, Some(emit))
        }
        other => select(Rel { rel_type: other }, emit),
    }
}

fn value_args(arguments: &[substrait::proto::FunctionArgument]) -> Vec<&Expression> {
    arguments
        .iter()
        .filter_map(|a| match &a.arg_type {
            Some(ArgType::Value(e)) => Some(e),
            _ => None,
        })
        .collect()
}

fn value_arg(e: Expression) -> substrait::proto::FunctionArgument {
    substrait::proto::FunctionArgument {
        arg_type: Some(ArgType::Value(e)),
    }
}

/// A term of a tangent: a coefficient (none for 1) times a tangent, a
/// column's or a `CASE` of tangents.
type Term = (Option<Expression>, Expression);

/// Placeholder fields for a call's varied arguments, past any real column
/// (see [`Dualizer::call_tangent`]).
const SLOT: usize = 1 << 30;

/// `e` with each placeholder field `SLOT + i` replaced by `args[i]`.
fn substitute(e: &Expression, args: &[&Expression]) -> Expression {
    let mut out = e.clone();
    Cosmos.modify(&mut out, |x| {
        let slot = as_field(x).and_then(|f| f.checked_sub(SLOT));
        if let Some(a) = slot.and_then(|i| args.get(i)) {
            *x = (*a).clone();
        }
    });
    out
}

/// Map `out_wanted` (per output column, per direction) back through
/// `common`'s emit to the relation's `direct_width` direct columns.
fn unemit(
    common: Option<&RelCommon>,
    direct_width: usize,
    out_wanted: &[Vec<bool>],
    directions: usize,
) -> Result<Vec<Vec<bool>>> {
    let mapping = apply_emit(common, (0..direct_width).collect())?;
    let mut direct = vec![vec![false; directions]; direct_width];
    for (out_col, &direct_col) in mapping.iter().enumerate() {
        if let Some(w) = out_wanted.get(out_col) {
            for (dst, &needed) in direct[direct_col].iter_mut().zip(w) {
                *dst |= needed;
            }
        }
    }
    Ok(direct)
}

/// Whether a cast is to a floating-point type, whose derivative is 1; a cast
/// to an integer is piecewise constant, and left to `ddx-core`.
fn casts_to_float(c: &substrait::proto::expression::Cast) -> bool {
    use substrait::proto::r#type::Kind;
    matches!(
        c.r#type.as_ref().and_then(|t| t.kind.as_ref()),
        Some(Kind::Fp32(_) | Kind::Fp64(_))
    )
}
