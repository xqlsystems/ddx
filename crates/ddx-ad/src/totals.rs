// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! An ungrouped loss computed from its gradient's groups.
//!
//! The backward pass multiplies every row of an ungrouped aggregate by the
//! same number: its cotangent, and `1 / count` for an `AVG`. A gradient is
//! linear in that number, so each input's contribution multiplies by it
//! after its `GROUP BY` ([`Transposer::multiplied`]), once per group. That
//! `GROUP BY` has each of the aggregate's rows in one group, so the
//! aggregate itself is there too, as totals of the groups' sums and counts,
//! and need not be computed first:
//!
//! ```sql
//! SELECT k, d / SUM(n) OVER () AS d
//! FROM (SELECT k, SUM(...) AS d, COUNT(v) AS n FROM rows GROUP BY k)
//! ```
//!
//! Only where the contributions are of `wrt` tables ([`reaches_tables`]).
//!
//! [`Factor`] is that number. The cotangent is whatever relation the
//! transpose of the output gave, run over the totals ([`Beside`]) instead of
//! over the aggregate's one row.

use substrait::proto::aggregate_function::AggregationInvocation;
use substrait::proto::expression::RexType;
use substrait::proto::r#type::Kind;
use substrait::proto::read_rel::ReadType;
use substrait::proto::rel::RelType;
use substrait::proto::{AggregateFunction, Expression, Rel};

use crate::emit::{cross, project_emit, read_step, select};
use crate::error::{AdError, Result};
use crate::expr::{call, cast, contains, field, fp64, lit_f64, map_fields, value_args, window};
use crate::forward::{
    apply_emit, grouping_expressions, input, saved_name, step_columns, width, Def, Input, Output,
    Region,
};
use crate::functions::{Extensions, Function, Functions};
use crate::optics::{Compose, Fold, RelKind, Tree};
use crate::transpose::Transposer;

/// What each row of a contribution is multiplied by: 1 by default.
#[derive(Default)]
pub(crate) struct Factor {
    /// Aggregates over the region's rows, each of a column or (`None`) of the
    /// rows, whose totals over the groups are their values over the region.
    partials: Vec<(Function, Option<usize>)>,
    /// The partial counting the rows an `AVG` divides by.
    share: Option<usize>,
    cotangent: Option<OfTotals>,
}

/// A cotangent computed from the partials' totals.
struct OfTotals {
    /// It is column `col` of `rel`, which reads the saved aggregate's `step`.
    rel: Rel,
    col: usize,
    step: String,
    /// The step's columns, each an expression over the totals.
    columns: Vec<Expression>,
}

impl Factor {
    fn partial(&mut self, f: Function, of: Option<usize>) -> usize {
        let p = (f, of);
        self.partials
            .iter()
            .position(|q| *q == p)
            .unwrap_or_else(|| {
                self.partials.push(p);
                self.partials.len() - 1
            })
    }

    pub fn is_one(&self) -> bool {
        self.partials.is_empty()
    }

    /// Divide by the number of rows whose column `arg` is not NULL.
    pub fn divide_by_count(&mut self, arg: usize) {
        self.share = Some(self.partial(Function::Count, Some(arg)));
    }

    /// The region's columns it reads.
    pub fn reads(&self) -> impl Iterator<Item = usize> + '_ {
        self.partials.iter().filter_map(|p| p.1)
    }

    /// The measures a contribution adds for it, each region column `c` being
    /// at `at(c)`.
    pub fn measures(
        &self,
        ext: &mut Extensions,
        at: &dyn Fn(usize) -> usize,
    ) -> Vec<(u32, Vec<Expression>)> {
        let of = |c: Option<usize>| c.map_or_else(|| lit_f64(1.0), |c| field(at(c)));
        self.partials
            .iter()
            .map(|&(f, c)| (ext.anchor(f), vec![of(c)]))
            .collect()
    }
}

impl Transposer<'_> {
    /// Have `factor` compute the cotangent of saved aggregate `n`: column `at`
    /// of `cotangent` ([`Cotangent::OfTotals`]). Returns the aggregates'
    /// arguments that are not columns of `region`, to append from column
    /// `next`.
    pub(crate) fn cotangent_of_totals(
        &mut self,
        factor: &mut Factor,
        n: usize,
        region: &Region,
        next: usize,
        cotangent: &Rel,
        at: usize,
    ) -> Result<Vec<Expression>> {
        let mut args: Vec<Expression> = Vec::new();
        let mut columns = Vec::new();
        for o in &self.f.saved[n].outputs {
            let (of, arg) = match o {
                Output::Value(m) => total(&self.f.functions, &self.f.saved[n].measures[*m]),
                Output::Dim(_) => None,
            }
            .ok_or_else(|| AdError::Internal("an aggregate that is not of totals".into()))?;
            let arg = arg.map(|e| {
                let is_it = |d: &Def| matches!(d, Def::Expr(x) if x == e);
                region.defs.iter().rposition(is_it).unwrap_or_else(|| {
                    args.push(e.clone());
                    next + args.len() - 1
                })
            });
            columns.push(match of {
                Total::Of(f) => field(factor.partial(f, arg)),
                Total::Mean => {
                    let sum = factor.partial(Function::Sum, arg);
                    let count = factor.partial(Function::Count, arg);
                    let divide = self.ext.anchor(Function::Divide);
                    let of = |c| cast(field(c), fp64());
                    call(divide, vec![of(sum), of(count)])
                }
            });
        }
        let step = saved_name(&self.f.namespace, n);
        factor.cotangent = Some(OfTotals {
            rel: cotangent.clone(),
            col: at,
            step,
            columns,
        });
        Ok(args)
    }

    /// `grouped` (`k` dims, `values` cotangents, and the partials of
    /// `factor`) as its dims and its cotangents times `factor`.
    pub(crate) fn multiplied(
        &mut self,
        grouped: Rel,
        k: usize,
        values: usize,
        factor: &Factor,
    ) -> Result<Rel> {
        let n = k + values;
        let sum = self.ext.anchor(Function::Sum);
        let p = factor.partials.len();
        let totals = (n..n + p)
            .map(|c| window(sum, vec![field(c)], Vec::new()))
            .collect();
        let mut rel = project_emit(
            grouped,
            totals,
            Some((0..n).chain(n + p..n + 2 * p).collect()),
        );
        // The dims and cotangents start at column `at`, the totals at `at + n`.
        let (mut at, mut of) = (0, None);
        if let Some(cotangent) = &factor.cotangent {
            let columns = cotangent
                .columns
                .iter()
                .map(|e| map_fields(e, &mut |c| Ok(n + c)))
                .collect::<Result<Vec<_>>>()?;
            let w = columns.len();
            let emit = (n + p..n + p + w).chain(0..n + p).collect();
            let with = project_emit(rel, columns, Some(emit));
            let extra = n + p;
            let step = &cotangent.step;
            let ext = &self.ext;
            rel = Beside {
                ext,
                step,
                with,
                extra,
            }
            .of(&cotangent.rel)?
            .ok_or_else(|| AdError::Internal("a cotangent that is not of totals".into()))?;
            (at, of) = (width(&cotangent.rel)?, Some(field(cotangent.col)));
        }
        let divide = self.ext.anchor(Function::Divide);
        let multiply = self.ext.anchor(Function::Multiply);
        let grads = (k..n)
            .map(|c| {
                let mut g = field(at + c);
                if let Some(count) = factor.share {
                    g = call(divide, vec![g, cast(field(at + n + count), fp64())]);
                }
                match &of {
                    Some(of) => call(multiply, vec![of.clone(), g]),
                    None => g,
                }
            })
            .collect();
        let w = at + n + p;
        let emit = (at..at + k).chain(w..w + values).collect();
        Ok(project_emit(rel, grads, Some(emit)))
    }

    /// Whether the gradient of saved aggregate `n` can take its cotangent
    /// (`cotangent`, for its columns `cols`) from totals of its own groups
    /// ([`Cotangent::OfTotals`]), so that the aggregate need not be computed
    /// before it: an ungrouped aggregate only the output reads, of sums,
    /// counts and means, one of which moves, and a cotangent computed row by
    /// row, by arithmetic, from it and other relations of one row.
    pub(crate) fn can_use_totals(&self, n: usize, cols: &[usize], cotangent: &Rel) -> Result<bool> {
        let (f, saved) = (self.f, &self.f.saved[n]);
        let reads = |r: &Region| r.slots.iter().any(|s| s.input == Input::Saved(n));
        let only = f.output.slots.iter().all(|s| s.at_most_one_row)
            && f.output.defs.iter().zip(&f.output.varied).all(|(d, &v)| {
                !v || !matches!(d, Def::Input { slot, .. }
                    if f.output.slots[*slot].input != Input::Saved(n))
            })
            && !f.saved.iter().any(|s| reads(&s.input));
        // A mean that is not a DOUBLE is rounded (DataFusion's of a DECIMAL).
        // One that moves is a DOUBLE, whether or not the plan states its type.
        let double = |f: &AggregateFunction| {
            matches!(
                f.output_type.as_ref().and_then(|t| t.kind.as_ref()),
                Some(Kind::Fp64(_))
            )
        };
        let totalled = saved.outputs.iter().zip(&saved.varied).all(|(o, &v)| {
            let Output::Value(m) = o else { return false };
            let m = &saved.measures[*m];
            match total(&f.functions, m) {
                Some((Total::Mean, _)) => v || double(m),
                other => other.is_some(),
            }
        });
        // A count does not move, so no gradient takes its cotangent.
        let count = |c: &usize| {
            matches!(&saved.outputs[*c], Output::Value(m)
            if matches!(
                total(&f.functions, &saved.measures[*m]),
                Some((Total::Of(Function::Count), _))
            ))
        };
        let moving = cols.iter().filter(|c| !count(c)).count();
        if moving != 1 || !only || !totalled || !reaches_tables(&saved.input) {
            return Ok(false);
        }
        let step = saved_name(&f.namespace, n);
        let with = read_step(&step, step_columns(saved.outputs.len()));
        let (step, extra) = (&step[..], 0);
        let ext = &self.ext;
        Ok(Beside {
            ext,
            step,
            with,
            extra,
        }
        .of(cotangent)?
        .is_some())
    }
}

/// Does gradient flowing into `region` reach only the rows of `wrt` tables?
/// Each of those usually gathers many rows. A saved aggregate's contribution
/// can have as many groups as rows, and then totals over them only add a
/// window; and a window function in `region` has its rows summed beneath it,
/// without the region's columns.
pub(crate) fn reaches_tables(region: &Region) -> bool {
    region
        .defs
        .iter()
        .zip(&region.varied)
        .all(|(d, &v)| match d {
            Def::Window { .. } => !v,
            Def::Input { slot, .. } => !v || matches!(region.slots[*slot].input, Input::Table(_)),
            _ => true,
        })
}

/// How an aggregate over every row comes from the same rows' groups.
enum Total {
    /// As the sum of this aggregate of each.
    Of(Function),
    /// As their sums' sum over their counts' sum.
    Mean,
}

/// How aggregate `f` comes from groups of its rows, and its argument, if it
/// has one. Not `MAX` and `MIN`: DataFusion's skip a NaN where they are
/// grouped and return it where they are not.
fn total<'f>(
    functions: &Functions,
    f: &'f AggregateFunction,
) -> Option<(Total, Option<&'f Expression>)> {
    if f.invocation == AggregationInvocation::Distinct as i32 || !f.sorts.is_empty() {
        return None;
    }
    let args = value_args(&f.arguments).ok()?;
    match (functions.name(f.function_reference).ok()?, &args[..]) {
        ("count", []) => Some((Total::Of(Function::Count), None)),
        ("count", [x]) => Some((Total::Of(Function::Count), Some(x))),
        ("sum", [x]) => Some((Total::Of(Function::Sum), Some(x))),
        ("avg" | "mean", [x]) => Some((Total::Mean, Some(x))),
        _ => None,
    }
}

/// Runs a relation that reads a step of one row over the rows of `with`
/// instead: `SELECT 1 / c0 FROM step` becomes `SELECT 1 / c0, extra FROM with`.
struct Beside<'a> {
    ext: &'a Extensions,
    step: &'a str,
    /// The step's columns, then `extra` more, which each row keeps.
    with: Rel,
    extra: usize,
}

impl Beside<'_> {
    /// `rel`'s columns, computed from each row of `with`, then that row's
    /// extra columns. What `rel` joins to the step must have one row, and an
    /// aggregate over its one row must be a sum, as a cotangent's are. `None`
    /// if `rel` has anything else, or an expression that is not
    /// [`Self::smooth`].
    fn of(&self, rel: &Rel) -> Result<Option<Rel>> {
        match &rel.rel_type {
            Some(RelType::Read(r))
                if r.common.is_none() && r.filter.is_none() && r.projection.is_none() =>
            {
                Ok(self.reads_step(rel).then(|| self.with.clone()))
            }
            Some(RelType::Project(p)) => {
                let other = |e: &Expression| !self.smooth(e);
                if p.expressions.iter().any(|e| contains(e, &other)) {
                    return Ok(None);
                }
                let Some((inner, w)) = self.input(&p.input)? else {
                    return Ok(None);
                };
                let end = w + self.extra;
                let direct = (0..w).chain(end..end + p.expressions.len()).collect();
                let mut emit = apply_emit(p.common.as_ref(), direct)?;
                emit.extend(w..end);
                Ok(Some(project_emit(inner, p.expressions.clone(), Some(emit))))
            }
            Some(RelType::Aggregate(a))
                if a.common.is_none() && grouping_expressions(a)?.is_empty() =>
            {
                let Some((inner, w)) = self.input(&a.input)? else {
                    return Ok(None);
                };
                let args = a.measures.iter().map(|m| {
                    let args = value_args(&m.measure.as_ref()?.arguments).ok()?;
                    <[&Expression; 1]>::try_from(args).ok().map(|[x]| x.clone())
                });
                let Some(args) = args.collect::<Option<Vec<_>>>() else {
                    return Ok(None);
                };
                let end = w + self.extra;
                let emit = (end..end + args.len()).chain(w..end).collect();
                Ok(Some(project_emit(inner, args, Some(emit))))
            }
            Some(RelType::Cross(c)) if c.common.is_none() => self.pair(&c.left, &c.right),
            _ => Ok(None),
        }
    }

    /// Is `e` arithmetic on its arguments? Totals are added in another order
    /// than the aggregate, so their last bits can differ. Arithmetic carries
    /// that difference on, but a comparison or a `floor` can come out the other
    /// way, and a gradient would be that of another branch than the loss took.
    /// A window function's value depends on the other rows.
    fn smooth(&self, e: &Expression) -> bool {
        use Function as F;
        match &e.rex_type {
            Some(RexType::Selection(_) | RexType::Literal(_) | RexType::IfThen(_)) => true,
            Some(RexType::Cast(c)) => matches!(
                c.r#type.as_ref().and_then(|t| t.kind.as_ref()),
                Some(Kind::Fp64(_) | Kind::Fp32(_))
            ),
            Some(RexType::ScalarFunction(f)) => match self.ext.name(f.function_reference) {
                Some("negate" | "negative") => true,
                name => matches!(
                    name.and_then(F::from_name),
                    Some(
                        F::Add | F::Subtract | F::Multiply | F::Divide | F::Sqrt | F::Ln | F::Exp
                            | F::Erf | F::Sin | F::Cos | F::Tan | F::Tanh | F::Sinh | F::Cosh
                            | F::Asin | F::Acos | F::Atan | F::Power | F::Log2 | F::Log10
                            // Of NULLs, which are exact.
                            | F::IsNull | F::IsNotNull | F::And | F::Or
                    )
                ),
            },
            _ => false,
        }
    }

    fn reads_step(&self, rel: &Rel) -> bool {
        Tree.then(RelKind).any(rel, |k| {
            matches!(k, RelType::Read(r) if matches!(
                &r.read_type,
                Some(ReadType::NamedTable(t)) if t.names == [self.step]
            ))
        })
    }

    /// [`Self::of`] an input, and the input's width.
    fn input(&self, rel: &Option<Box<Rel>>) -> Result<Option<(Rel, usize)>> {
        let rel = input(rel)?;
        let w = width(rel)?;
        Ok(self.of(rel)?.map(|inner| (inner, w)))
    }

    /// A cross join of two inputs, one of which reads the step.
    fn pair(&self, left: &Option<Box<Rel>>, right: &Option<Box<Rel>>) -> Result<Option<Rel>> {
        let (l, r) = (input(left)?, input(right)?);
        let (lw, rw) = (width(l)?, width(r)?);
        // The extra columns follow those of the side that reads the step.
        let (l, r, extra_at) = match (self.reads_step(l), self.reads_step(r)) {
            (true, false) => (self.of(l)?, Some(r.clone()), lw),
            (false, true) => (Some(l.clone()), self.of(r)?, lw + rw),
            _ => return Ok(None),
        };
        let (Some(l), Some(r)) = (l, r) else {
            return Ok(None);
        };
        let moved = |c: usize| if c < extra_at { c } else { c + self.extra };
        let extra = extra_at..extra_at + self.extra;
        Ok(Some(select(
            cross(l, r),
            (0..lw + rw).map(moved).chain(extra).collect(),
        )))
    }
}
