// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! `jvp` of a query: its output and the output's directional derivative.
//!
//! As in JAX, [`jvp`] pushes a tangent of the `wrt` columns forward to the
//! query's output, `J·t`. A tangent is shaped like its primal: for each `wrt`
//! table, a relation with the table's dims and a tangent for each of its
//! `wrt` columns: one input table of the program per `wrt` table
//! ([`ForwardProgram::inputs`]), which the caller registers before it runs. A row
//! the tangent table lacks has tangent 0. Along one number (`jvp(e, t.x, 1)` in
//! SQL) there is no such table: the number is written into the plan.
//!
//! Forward mode needs no transposes and no tape: tangents travel beside
//! values through the same operators (see [`crate::tangent`]'s table), so a
//! query's `jvp` is one plan, the query rewritten; a relation the plan
//! shares through a `ReferenceRel` is rewritten once, as a step its readers
//! read. Its result holds the
//! query's own output and, after it, the tangent of each output column that
//! depends on a `wrt` column, as `jax.jvp` returns both. A tangent is NULL
//! where its value is.
//!
//! [`jvp`] of a program does the same for the program's steps: of a `grad`
//! program, forward mode over reverse mode, which gives a Hessian-vector
//! product.
//!
//! It runs as a [`BackwardProgram`] does ([`crate::run`]): checks first,
//! then the steps.

use std::collections::{BTreeSet, HashMap};

use substrait::proto::{NamedStruct, Plan};

use crate::compose::{dag_steps, Differentiable, Parts, Subject};
use crate::emit::{plan as plan_of, project_emit, read_step};
use crate::error::{AdError, Result};
use crate::expr::field;
use crate::forward::{
    check_every_wrt_was_read, checked_root, in_read_form, inline_references, wrt_table,
};
use crate::functions::{Extensions, Functions};
use crate::program::{
    dims_check, readable, repeated_keys, Check, ForwardProgram, Options, Step, Unbound,
};
use crate::relation::{table_matches, ColumnRef, Table};
use crate::tables::{InputTable, Of, OutputTable, Tangent};
use crate::tangent::{moved, Dualizer, Source, Tan};

/// The tangent table of `wrt` table `i`, in a program's namespace.
fn tangent_name(namespace: &str, i: usize, table: &[String]) -> String {
    format!("{namespace}tangent_{i}_{}", readable(table))
}

/// The column holding column `c`'s tangent, `__ddx_tangent_{c}`, unless
/// one of `taken` is called that (a column of a `jvp` program's step, whose
/// tangent `jvp` of the program takes again): then `__ddx_tangent_{c}_{n}`
/// for the first `n` that is free.
fn tangent_column(c: usize, taken: &[String]) -> String {
    let name = format!("__ddx_tangent_{c}");
    if !taken.contains(&name) {
        return name;
    }
    (2..)
        .map(|n| format!("{name}_{n}"))
        .find(|n| !taken.contains(n))
        .expect("a free name")
}

/// The Jacobian-vector product of `of`, a query's [`Plan`] or a program,
/// with respect to the `wrt` columns, along the tangents the caller
/// registers as [`ForwardProgram::inputs`] name.
///
/// Of a query, the program computes the query's output and, beside it, the
/// output's tangent.
///
/// Of a program of either kind, each step is rewritten as a query is, and
/// reads the rewritten steps before it, so every intermediate relation of the
/// program carries its tangent. Of a [`grad`](crate::grad) program, that is
/// forward over reverse: the tangent of each gradient along `v` is the
/// Hessian-vector product `H·v` ([`ForwardProgram::gradients`]), and the
/// value's tangent is the loss's directional derivative. There is no `hvp`:
/// `H·v` is `jvp(&grad(&plan, wrt)?, wrt)`, as in JAX it is
/// `jax.jvp(jax.grad(f), …)`, and one `grad` program serves every direction
/// (conjugate gradient runs it once per direction). The program's own input
/// tables (a [`vjp`](crate::vjp) program's cotangent, a `jvp` program's
/// tangent) are constant, and come first in [`ForwardProgram::inputs`].
pub fn jvp<D: Differentiable + ?Sized>(of: &D, wrt: &[ColumnRef]) -> Result<ForwardProgram> {
    jvp_with(of, wrt, &Options::new())
}

/// Which output column's tangent a `jvp` call asks for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Want {
    /// The column with this name (`Site::Tangent::hidden`).
    Named(String),
    /// The column `column` from the end (`Reuse::column`, 1-based).
    FromEnd(usize),
}

/// [`jvp`] with [`Options`]: a caller's `ddx-core` engine, for custom scalar
/// rules, or a fixed namespace. [`Options::restrict`] is refused: a jvp
/// computes every row's tangent.
pub fn jvp_with<D: Differentiable + ?Sized>(
    of: &D,
    wrt: &[ColumnRef],
    options: &Options,
) -> Result<ForwardProgram> {
    let program = jvp_along(of, &[(wrt, None)], None, options)?;
    // Its caller reads every output's tangent.
    match std::iter::once(&program.value)
        .chain(&program.gradients)
        .find_map(|o| o.refused.first())
    {
        Some((_, _, why)) => Err(why.clone()),
        None => Ok(program),
    }
}

/// [`jvp`] as SQL's calls ask for it: along several directions in one
/// program, each the columns it moves and, for `jvp(e, t.x, 1)`, the number
/// that is their tangent at every row. There is one direction if it has no
/// number, since its tangent is then a table the program joins.
///
/// Numbers are written into the plan, so the program has no tangent table to
/// register, join or check, and reads the query's tables once however many
/// directions there are. When `wanted` is given, only those `(column,
/// direction)` pairs are computed for the output. [`Tangent`] says which
/// direction each tangent is along, in the order of `along`. A tangent ddx
/// cannot give is an error if it is one of `wanted`, and recorded
/// ([`OutputTable::refused`]) if `wanted` is not given.
pub(crate) fn jvp_along<D: Differentiable + ?Sized>(
    of: &D,
    along: &[(&[ColumnRef], Option<f64>)],
    wanted: Option<&[(Want, usize)]>,
    options: &Options,
) -> Result<ForwardProgram> {
    let along = along
        .iter()
        .map(|&(wrt, number)| Along::new(wrt, number))
        .collect::<Result<_>>()?;
    options.refuse_restrict("jvp")?;
    let program = match of.subject() {
        Subject::Query(plan) => jvp_of_query(plan, along, wanted, options)?,
        Subject::Program(parts) => jvp_of_steps(&parts, along, wanted, options)?,
    };
    // When `wanted` is given, every recorded refusal belongs to a requested
    // `(column, direction)` pair; fail now so callers do not execute or cache
    // a program that would deterministically fail at rewrite time.
    if wanted.is_some() {
        if let Some((_, _, why)) = program.value.refused.first() {
            return Err(why.clone());
        }
    }
    Ok(program)
}

/// [`jvp`] of a query.
fn jvp_of_query(
    plan: &Plan,
    along: Vec<Along>,
    wanted: Option<&[(Want, usize)]>,
    options: &Options,
) -> Result<ForwardProgram> {
    // Before the plan is split at the relations it shares, which may be
    // window relations.
    let plan = &*in_read_form(plan);
    let namespace = options.namespace_or_new()?;
    let ddx = options.ddx_or_default();
    let mut sources = Sources::new(along, &namespace);
    let functions = Functions::from_plan(plan)?;
    let mut ext = Extensions::new(&functions);
    let name = format!("{namespace}jvp");
    let mut steps = Vec::new();
    // A relation the plan shares is rewritten once, as a step of its own
    // that every reader reads with its tangents, as a program's steps are;
    // then the root.
    let mut dp = match dag_steps(plan, &namespace, &name)? {
        None => dual_plan(plan, &ddx, &functions, ext, &mut sources, wanted)?,
        Some(mut dag) => {
            let root = dag.pop().expect("the root's step");
            for step in dag {
                let primal = plan_of(step.rel, step.columns, &ext);
                let mut dp = dual_plan(&primal, &ddx, &functions, ext, &mut sources, None)?;
                sources
                    .steps
                    .insert(step.name.clone(), dp.source(step.name.clone()));
                steps.push(Step {
                    name: step.name,
                    plan: Unbound(std::mem::take(&mut dp.plan)),
                });
                ext = dp.ext;
            }
            let primal = plan_of(root.rel, root.columns, &ext);
            dual_plan(&primal, &ddx, &functions, ext, &mut sources, wanted)?
        }
    };
    sources.check_every_wrt_was_read()?;
    // An output no wrt column moves has no tangent column: its tangent is
    // 0, as `jax.jvp` of a constant function returns a zero tangent.
    let value = output_of(&name, Of::Output, &dp);
    let (inputs, checks) = sources.inputs(&mut dp.ext);
    steps.push(Step {
        name,
        plan: Unbound(dp.plan),
    });
    crate::opt::steps(&mut steps);
    Ok(ForwardProgram {
        inputs,
        checks,
        steps,
        value,
        gradients: Vec::new(),
    })
}

/// [`jvp`] of a program's steps, of either kind.
fn jvp_of_steps(
    parts: &Parts,
    along: Vec<Along>,
    wanted: Option<&[(Want, usize)]>,
    options: &Options,
) -> Result<ForwardProgram> {
    let namespace = options.namespace_or_new()?;
    let ddx = options.ddx_or_default();
    let old = parts.namespace()?;
    let rename = |name: &str| -> Result<String> {
        name.strip_prefix(old)
            .map(|rest| format!("{namespace}{rest}"))
            .ok_or_else(|| {
                AdError::Internal(format!("step `{name}` is outside its program's namespace"))
            })
    };
    let mut sources = Sources::new(along, &namespace);
    // One set of declarations across the steps, so an anchor names one
    // function in all of them, as in every program, and a program built
    // from this one can read them together.
    let functions = Functions::union(parts.plans())?;
    let mut ext = Extensions::new(&functions);
    let mut steps = Vec::new();
    // Only the value's and the gradients' tangents are outputs; an
    // intermediate step's refused tangent matters only if a later step reads
    // it, which refuses then.
    let outputs_wanted: HashMap<&str, &Of> = std::iter::once(parts.value)
        .chain(parts.gradients)
        .map(|o| (o.step.as_str(), &o.of))
        .collect();
    let mut outputs: HashMap<String, OutputTable> = HashMap::new();
    for step in &parts.steps {
        let step_wanted = (step.name == parts.value.step).then_some(wanted).flatten();
        let mut dp = dual_plan(&step.plan, &ddx, &functions, ext, &mut sources, step_wanted)?;
        let name = rename(&step.name)?;
        if let Some(&of) = outputs_wanted.get(step.name.as_str()) {
            outputs.insert(step.name.clone(), output_of(&name, of.clone(), &dp));
        }
        sources
            .steps
            .insert(step.name.clone(), dp.source(name.clone()));
        steps.push(Step {
            name,
            plan: Unbound(std::mem::take(&mut dp.plan)),
        });
        ext = dp.ext;
    }
    sources.check_every_wrt_was_read()?;
    let mut take = |name: &str| {
        outputs
            .remove(name)
            .ok_or_else(|| AdError::Internal(format!("no step `{name}`")))
    };
    let value = take(&parts.value.step)?;
    let gradients = parts
        .gradients
        .iter()
        .map(|g| take(&g.step))
        .collect::<Result<Vec<_>>>()?;
    let (mut inputs, mut checks) = sources.inputs(&mut ext);
    parts.carry(&mut inputs, &mut checks);
    crate::opt::steps(&mut steps);
    Ok(ForwardProgram {
        inputs,
        checks,
        steps,
        value,
        gradients,
    })
}

/// A plan's dual, as a plan.
struct DualPlan {
    plan: Plan,
    /// Its columns: the plan's own, then the tangents.
    columns: Vec<String>,
    /// Along each direction, each of the plan's columns' tangent:
    /// [`Tan::Col`] names one of `columns`.
    tans: Vec<Vec<Tan>>,
    /// For each of the plan's columns, its [`Dual::jitters`](crate::tangent::Dual::jitters).
    jitters: Vec<bool>,
    /// The declarations the plan uses.
    ext: Extensions,
}

impl DualPlan {
    /// Where a read of this dual, materialized as `dual`, gets its tangents.
    fn source(&self, dual: String) -> Source {
        Source::Step {
            dual,
            columns: self.columns.clone(),
            tans: self.tans.clone(),
            jitters: self.jitters.clone(),
        }
    }
}

/// `plan`'s dual as a plan: its columns, then the tangent of each that has
/// one, NULL where its value is NULL, named `__ddx_tangent_{c}`.
/// `functions` declares every function `plan` calls, and `ext` starts from
/// them.
fn dual_plan(
    plan: &Plan,
    ddx: &ddx_core::Ddx,
    functions: &Functions,
    ext: Extensions,
    sources: &mut Sources,
    wanted: Option<&[(Want, usize)]>,
) -> Result<DualPlan> {
    let plan = &*in_read_form(plan);
    let (root, names) = checked_root(plan)?;
    let root = inline_references(root, &plan.relations)?;
    let directions = sources.along.len();
    let mask = match wanted {
        None => None,
        Some(wanted) => {
            let mut m = vec![vec![false; directions]; names.len()];
            for (col, dir) in wanted {
                let idx = match col {
                    Want::Named(name) => {
                        let mut at = (0..names.len()).filter(|&i| names[i] == *name);
                        let first = at.next().ok_or_else(|| {
                            AdError::Internal(format!("no output column `{name}` in jvp plan"))
                        })?;
                        if at.next().is_some() {
                            return Err(AdError::InvalidPlan(format!(
                                "a column beside jvp(…) is named `{name}`, and the `__ddx_` \
                                 prefix is reserved; rename it"
                            )));
                        }
                        first
                    }
                    Want::FromEnd(from_end) => {
                        let valid = *from_end > 0 && *from_end <= names.len();
                        if !valid {
                            return Err(AdError::Internal(format!(
                                "jvp output column {from_end} from end out of range (width {})",
                                names.len()
                            )));
                        }
                        names.len() - *from_end
                    }
                };
                if *dir >= directions {
                    return Err(AdError::Internal(format!(
                        "jvp direction {dir} out of range ({directions} directions)"
                    )));
                }
                m[idx][*dir] = true;
            }
            Some(m)
        }
    };
    let mut source = |n: &[String], s: Option<&NamedStruct>| sources.source(n, s);
    let mut dz = Dualizer::with_extensions(ddx, functions, ext, directions, &mut source);
    let mut d = dz.dual_wanted(&root, mask.as_deref())?;
    // Capture `d.rel`'s actual output width BEFORE clearing unwanted entries
    // in `d.tans`: `dual_wanted` only prunes the outer single-input chain, so
    // a root `Read`/`Join`/`Cross`/`Set` (or pass-through `Project` input)
    // still carries unrequested tangent columns in `d.rel`.
    let big = d.rel_width();
    if let Some(mask) = &mask {
        for (k, dir_tans) in d.tans.iter_mut().enumerate() {
            for (c, t) in dir_tans.iter_mut().enumerate() {
                if !mask.get(c).and_then(|m| m.get(k)).copied().unwrap_or(false) {
                    *t = Tan::Zero;
                }
            }
        }
    }
    let mut exprs = Vec::new();
    let mut columns = names.clone();
    let all: Vec<usize> = (0..d.width).collect();
    let tans = moved(&d.tans, &all, |c, j| {
        exprs.push(dz.masked(field(c), field(j)));
        columns.push(tangent_column(c, &columns));
        columns.len() - 1
    });
    let emit: Vec<usize> = (0..d.width).chain(big..big + exprs.len()).collect();
    let rel = project_emit(d.rel, exprs, Some(emit));
    let mut plan = plan_of(rel, columns.clone(), &dz.ext);
    crate::opt::plan(&mut plan);
    Ok(DualPlan {
        plan,
        columns,
        tans,
        jitters: d.jitters,
        ext: dz.ext,
    })
}

/// A dual plan materialized as `step`, as an output, recording the tangents
/// that were refused ([`OutputTable::refused`]).
fn output_of(step: &str, of: Of, dp: &DualPlan) -> OutputTable {
    let mut tangents = Vec::new();
    let mut refused = Vec::new();
    for (direction, tans) in dp.tans.iter().enumerate() {
        for (c, t) in tans.iter().enumerate() {
            match t {
                Tan::Col(j) => tangents.push(Tangent {
                    column: dp.columns[c].clone(),
                    tangent: dp.columns[*j].clone(),
                    direction,
                }),
                Tan::Refused(why) => {
                    refused.push((dp.columns[c].clone(), direction, why.clone()));
                }
                Tan::Zero => {}
            }
        }
    }
    OutputTable {
        step: step.to_string(),
        of,
        columns: dp.columns.clone(),
        tangents,
        refused,
    }
}

/// One direction a jvp program pushes forward: the columns it moves, and
/// their tangent.
struct Along<'a> {
    wrt: &'a [ColumnRef],
    /// The tangent of each of them at every row, if it is one number; else
    /// a table the caller registers holds it.
    number: Option<f64>,
    /// The `wrt` tables, registered on first read.
    tables: Vec<Table>,
}

impl<'a> Along<'a> {
    fn new(wrt: &'a [ColumnRef], number: Option<f64>) -> Result<Self> {
        if wrt.is_empty() {
            return Err(AdError::UnknownWrt(
                "no wrt columns were given; name at least one table column".into(),
            ));
        }
        Ok(Along {
            wrt,
            number,
            tables: Vec::new(),
        })
    }

    /// Which of `tables` the table `names` is, if this direction moves it.
    fn table(&mut self, names: &[String], schema: Option<&NamedStruct>) -> Result<Option<usize>> {
        if !self.wrt.iter().any(|w| table_matches(&w.table, names)) {
            return Ok(None);
        }
        let schema = schema.filter(|s| s.r#struct.is_some()).ok_or_else(|| {
            AdError::InvalidPlan(format!("the read of `{}` has no schema", names.join(".")))
        })?;
        match self.tables.iter().position(|t| t.names == names) {
            Some(i) if self.tables[i].schema != *schema => Err(AdError::InvalidPlan(format!(
                "table `{}` is read with two different schemas",
                names.join(".")
            ))),
            Some(i) => Ok(Some(i)),
            None => {
                let table = wrt_table(names, schema, self.wrt)?;
                // Along a number, nothing is joined by the dims.
                self.tables.push(match self.number {
                    Some(_) => table,
                    None => table.identified()?,
                });
                Ok(Some(self.tables.len() - 1))
            }
        }
    }
}

/// Where each read of a jvp program gets its tangents: the `wrt` tables of
/// each direction, and the steps already rewritten.
struct Sources<'a> {
    /// The directions: any number along numbers, or one along tables.
    along: Vec<Along<'a>>,
    namespace: &'a str,
    seen: BTreeSet<String>,
    /// Each rewritten step, by its name in the program: where a read of it
    /// gets its tangents, a [`Source::Step`].
    steps: HashMap<String, Source>,
}

impl<'a> Sources<'a> {
    fn new(along: Vec<Along<'a>>, namespace: &'a str) -> Self {
        Sources {
            along,
            namespace,
            seen: BTreeSet::new(),
            steps: HashMap::new(),
        }
    }

    fn source(&mut self, names: &[String], schema: Option<&NamedStruct>) -> Result<Option<Source>> {
        if let [name] = names {
            if let Some(step) = self.steps.get(name) {
                return Ok(Some(step.clone()));
            }
        }
        self.seen.insert(names.join("."));
        let mut moves = false;
        let mut numbers = Vec::with_capacity(self.along.len());
        for a in &mut self.along {
            let table = a.table(names, schema)?;
            moves |= table.is_some();
            match (table, a.number) {
                (Some(i), None) => {
                    return Ok(Some(Source::Table {
                        table: a.tables[i].clone(),
                        tangent: tangent_name(self.namespace, i, names),
                    }))
                }
                (Some(i), Some(v)) => numbers.push((a.tables[i].values.clone(), v)),
                (None, v) => numbers.push((Vec::new(), v.unwrap_or(0.0))),
            }
        }
        Ok(moves.then_some(Source::Numbers(numbers)))
    }

    fn check_every_wrt_was_read(&self) -> Result<()> {
        self.along
            .iter()
            .try_for_each(|a| check_every_wrt_was_read(a.wrt, &self.seen, &a.tables))
    }

    /// The tangent tables to register, and the checks to run first: each `wrt`
    /// table's dims check and each tangent table's, once each. Along a number
    /// there are neither: the checks are for the join to a tangent table, and
    /// no table is joined.
    fn inputs(&self, ext: &mut Extensions) -> (Vec<InputTable>, Vec<Check>) {
        let mut checks: Vec<Check> = Vec::new();
        let tables: Vec<(usize, &Table)> = self
            .along
            .iter()
            .filter(|a| a.number.is_none())
            .flat_map(|a| a.tables.iter().enumerate())
            .collect();
        let tangent_tables: Vec<InputTable> = tables
            .iter()
            .map(|(i, t)| InputTable {
                name: tangent_name(self.namespace, *i, &t.names),
                of: Of::Table(t.names.clone()),
                columns: t
                    .dims
                    .iter()
                    .chain(&t.values)
                    .map(|&c| t.columns()[c].clone())
                    .collect(),
                keys: t.dims.len(),
            })
            .collect();
        for (_, t) in &tables {
            let check = dims_check(ext, t);
            if !checks.iter().any(|c| c.message == check.message) {
                checks.push(check);
            }
        }
        for ((_, t), tt) in tables.iter().zip(&tangent_tables) {
            checks.push(tangent_check(ext, t, tt));
        }
        (tangent_tables, checks)
    }
}

/// The check that a tangent table has one row per dim tuple: a repeated one
/// would join twice and double its rows.
fn tangent_check(ext: &mut Extensions, table: &Table, tt: &InputTable) -> Check {
    let k = table.dims.len();
    let keys: Vec<usize> = (0..k).collect();
    let repeated = repeated_keys(ext, read_step(&tt.name, tt.columns.clone()), &keys);
    Check {
        plan: Unbound(plan_of(repeated, tt.columns[..k].to_vec(), ext)),
        message: format!(
            "the tangent table `{}` has rows that share their dims ({}); it needs one row per \
             row of `{}`",
            tt.name,
            tt.columns[..k].join(", "),
            table.names.join(".")
        ),
    }
}
