// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! Rewriting a statement to read what its calls' programs computed, on its
//! parsed tree.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use ddx_core::sqlparser::ast::{
    visit_relations, BinaryOperator, CastKind, DataType, ExactNumberInfo, ExcludeSelectItem, Expr,
    Ident, Join, JoinConstraint, JoinOperator, ObjectName, Query, Select, SelectItem,
    SelectItemQualifiedWildcardKind, Spanned, TableFactor, TableWithJoins, Value, Visit, VisitMut,
    VisitorMut, WildcardAdditionalOptions,
};
use ddx_core::sqlparser::tokenizer::Location;

use super::build::{self, named, quoted, table};
use super::find::{select_at, Calls, Reuse, Site};
use crate::error::{AdError, Result};
use crate::tables::OutputTable;

/// What a call's program computed, for [`Calls::rewrite`] to read.
#[derive(Debug, Clone)]
pub(crate) enum Answer<'a> {
    /// A `grad` or `vjp` call's: the table holding the gradient of its
    /// table, that table's dims, and the column holding the gradient of the
    /// call's column.
    Gradient {
        step: &'a str,
        dims: Vec<&'a str>,
        column: &'a str,
    },
    /// A `jvp` call's: its program's value, `f`'s columns then their
    /// tangents, and which of its directions the call is along.
    Value {
        value: &'a OutputTable,
        direction: usize,
    },
}

impl Calls {
    /// The statement with each call replaced by a read of what its program
    /// computed, `answer(i)` for the `i`th call:
    ///
    /// - each table `grad` and `vjp` calls are columns of becomes a
    ///   relation over its rows, under its alias, that also holds each
    ///   call's gradient, joined on the table's dims; each call reads its
    ///   own, and a `*` over the table excludes them;
    /// - each `SELECT` `jvp` calls are columns of becomes a read of their
    ///   program's value: its columns, with each call's tangent in the
    ///   call's place, under its name.
    ///
    /// A call inside a `jvp`'s `SELECT` is its program's to read. The
    /// statement is rewritten as a tree, every replacement built as nodes,
    /// for the caller to write out as SQL.
    pub fn rewrite<'a>(&self, answer: &dyn Fn(usize) -> Result<Answer<'a>>) -> Result<Query> {
        let mut rewriter = Rewriter::default();
        // Each `grad` or `vjp` call's gradient column. Calls on one read
        // that read the same gradient share one, so that a call written
        // twice (in a SELECT and its GROUP BY) is the same expression twice.
        let mut hiddens: Vec<Option<String>> = vec![None; self.calls.len()];
        for (r, read) in self.reads.iter().enumerate() {
            let mut columns = Vec::new();
            let mut joins: Vec<(&str, Vec<&str>)> = Vec::new();
            let mut named: Vec<(&str, &str, String)> = Vec::new();
            for (i, call) in self.calls.iter().enumerate() {
                let Site::Column {
                    at,
                    read: of,
                    ref name,
                } = call.site
                else {
                    continue;
                };
                if of != r {
                    continue;
                }
                let Answer::Gradient { step, dims, column } = answer(i)? else {
                    return Err(AdError::Internal(format!(
                        "a {} call answered with a value",
                        call.derivative.transform().name()
                    )));
                };
                let g = match joins.iter().position(|(s, _)| *s == step) {
                    Some(g) => g,
                    None => {
                        joins.push((step, dims));
                        joins.len() - 1
                    }
                };
                let h = match named.iter().find(|(s, c, _)| *s == step && *c == column) {
                    Some((_, _, h)) => h.clone(),
                    None => {
                        let h = hidden(i);
                        columns.push(SelectItem::ExprWithAlias {
                            expr: field(&joined(g), column),
                            alias: quoted(&h),
                        });
                        named.push((step, column, h.clone()));
                        h
                    }
                };
                rewriter.calls.insert(
                    at,
                    Expr::CompoundIdentifier(vec![read.alias.clone(), quoted(&h)]),
                );
                hiddens[i] = Some(h);
                if let Some(name) = name {
                    rewriter.names.insert(at, quoted(name));
                }
            }
            let joins = joins
                .into_iter()
                .enumerate()
                .map(|(g, (step, dims))| gradient_join(g, step, &dims))
                .collect();
            rewriter.reads.insert(
                read.at,
                Gradients {
                    alias: read.alias.clone(),
                    columns,
                    joins,
                },
            );
        }
        for (end, covered) in &self.stars {
            let mut names: Vec<&str> = Vec::new();
            for (call, h) in self.calls.iter().zip(&hiddens) {
                if let (Site::Column { read, .. }, Some(h)) = (&call.site, h) {
                    if covered.contains(read) && !names.contains(&h.as_str()) {
                        names.push(h);
                    }
                }
            }
            let excluded = names
                .into_iter()
                .map(|h| ObjectName::from(vec![quoted(h)]))
                .collect();
            rewriter
                .stars
                .insert(*end, ExcludeSelectItem::Multiple(excluded));
        }
        for (s, &at) in self.selects.iter().enumerate() {
            let mut mine: Vec<(usize, &str, &str, Option<Reuse>)> = Vec::new();
            // The program the SELECT's calls share.
            let mut shared: Option<&OutputTable> = None;
            for (i, c) in self.calls.iter().enumerate() {
                let Site::Tangent {
                    select,
                    hidden,
                    name,
                    reuse,
                } = &c.site
                else {
                    continue;
                };
                if *select != s {
                    continue;
                }
                let Answer::Value { value, direction } = answer(i)? else {
                    return Err(AdError::Internal(
                        "a jvp call answered with a gradient".into(),
                    ));
                };
                shared = Some(value);
                mine.push((direction, hidden, name, *reuse));
            }
            let value = shared.expect("each SELECT has a call");
            let own = &value.columns[..value.columns.len() - value.tangents.len()];
            let tangent_of = |c: &String, along: usize| -> Result<Expr> {
                let refused = value.refused.iter().find(|(r, k, _)| r == c && *k == along);
                if let Some((_, _, why)) = refused {
                    return Err(why.clone());
                }
                Ok(value
                    .tangents
                    .iter()
                    .find(|t| &t.column == c && t.direction == along)
                    .map_or_else(zero, |t| Expr::Identifier(quoted(&t.tangent))))
            };
            // A call whose expression repeats an earlier column is the
            // tangent of that column, where the call was ([`Reuse`]).
            let reused = |at: usize, projection: &mut Vec<SelectItem>| -> Result<()> {
                for (along, _, name, reuse) in &mine {
                    if let Some(r) = reuse.filter(|r| r.at == at) {
                        projection.push(SelectItem::ExprWithAlias {
                            expr: tangent_of(&own[own.len() - r.column], *along)?,
                            alias: quoted(name),
                        });
                    }
                }
                Ok(())
            };
            let mut projection = Vec::new();
            for (i, c) in own.iter().enumerate() {
                reused(own.len() - i, &mut projection)?;
                projection.push(match mine.iter().find(|(_, h, _, _)| h == c) {
                    Some((along, _, name, _)) => SelectItem::ExprWithAlias {
                        expr: tangent_of(c, *along)?,
                        alias: quoted(name),
                    },
                    None => SelectItem::UnnamedExpr(Expr::Identifier(quoted(c))),
                });
            }
            reused(0, &mut projection)?;
            let from = TableWithJoins {
                relation: table(ObjectName::from(vec![quoted(&value.step)]), None),
                joins: Vec::new(),
            };
            rewriter.selects.insert(at, build::select(projection, from));
        }
        let mut query = self.query.clone();
        let _ = VisitMut::visit(&mut query, &mut rewriter);
        drop_unread_ctes(&mut query);
        Ok(query)
    }
}

/// Drop each CTE of `query`'s `WITH` that neither the rest of the query nor
/// a CTE it keeps reads. Once its calls read the tables their programs
/// computed, a statement no longer reads its objective, and an engine plans
/// a CTE whether or not anything reads it: for a model's training step, the
/// whole model again for each parameter table's statement. A CTE nothing
/// reads changes no result, so dropping it is always safe. Names are
/// compared as an engine may fold them, without case, and a read of
/// `s.name` counts as a read of `name`, so a CTE is kept whenever a read
/// might be its.
fn drop_unread_ctes(query: &mut Query) {
    let Some(mut with) = query.with.take() else {
        return;
    };
    fn reads(node: &impl Visit, into: &mut HashSet<String>) {
        let _ = visit_relations(node, |name: &ObjectName| {
            if let Some(last) = name.0.last().and_then(|p| p.as_ident()) {
                into.insert(last.value.to_lowercase());
            }
            ControlFlow::<()>::Continue(())
        });
    }
    let mut read = HashSet::new();
    reads(&*query, &mut read);
    // A CTE reads only the CTEs before it (or, in `WITH RECURSIVE`, itself),
    // so one pass from the last to the first finds every one that is read.
    let mut kept = vec![false; with.cte_tables.len()];
    for (i, cte) in with.cte_tables.iter().enumerate().rev() {
        if read.contains(&cte.alias.name.value.to_lowercase()) {
            kept[i] = true;
            reads(&*cte.query, &mut read);
        }
    }
    let mut kept = kept.into_iter();
    with.cte_tables.retain(|_| kept.next().unwrap_or(true));
    if !with.cte_tables.is_empty() {
        query.with = Some(with);
    }
}

/// The name a `grad` or `vjp` call's gradient column has in the relation
/// that replaces its table.
fn hidden(i: usize) -> String {
    format!("__ddx_d{i}")
}

/// What replaces a table `grad` or `vjp` calls are columns of: its rows,
/// under `alias`, with `columns` (each a gradient, from one of `joins`).
struct Gradients {
    alias: Ident,
    columns: Vec<SelectItem>,
    joins: Vec<Join>,
}

impl Gradients {
    /// `(SELECT __ddx_t.*, <columns> FROM <table> AS __ddx_t <joins>) AS
    /// <alias>`, over the statement's own `table`.
    fn over(self, mut table: TableFactor) -> TableFactor {
        if let TableFactor::Table { alias, .. } = &mut table {
            *alias = named(Ident::new(ROWS));
        }
        let mut projection = vec![SelectItem::QualifiedWildcard(
            SelectItemQualifiedWildcardKind::ObjectName(ObjectName::from(vec![Ident::new(ROWS)])),
            WildcardAdditionalOptions::default(),
        )];
        projection.extend(self.columns);
        let from = TableWithJoins {
            relation: table,
            joins: self.joins,
        };
        TableFactor::Derived {
            lateral: false,
            subquery: Box::new(build::query(None, build::select(projection, from))),
            alias: named(self.alias),
            sample: None,
        }
    }
}

/// The alias of a table's own rows in the relation that replaces it.
const ROWS: &str = "__ddx_t";

/// The alias of the `g`th gradient table joined to a table's rows.
fn joined(g: usize) -> String {
    format!("__ddx_g{g}")
}

/// `LEFT JOIN <step> AS __ddx_g<g> ON` each of `dims` matching, NULLs
/// included (`TRUE` for a table with no dims).
fn gradient_join(g: usize, step: &str, dims: &[&str]) -> Join {
    let on = dims
        .iter()
        .map(|d| {
            Expr::Nested(Box::new(Expr::IsNotDistinctFrom(
                Box::new(field(ROWS, d)),
                Box::new(field(&joined(g), d)),
            )))
        })
        .reduce(|a, b| Expr::BinaryOp {
            left: Box::new(a),
            op: BinaryOperator::And,
            right: Box::new(b),
        })
        .unwrap_or_else(|| Expr::Value(Value::Boolean(true).with_empty_span()));
    Join {
        relation: table(
            ObjectName::from(vec![quoted(step)]),
            named(Ident::new(joined(g))),
        ),
        global: false,
        join_operator: JoinOperator::Left(JoinConstraint::On(on)),
    }
}

/// `<table>."<column>"`.
fn field(table: &str, column: &str) -> Expr {
    Expr::CompoundIdentifier(vec![Ident::new(table), quoted(column)])
}

/// `CAST(0 AS DOUBLE)`: the tangent of a column that does not move.
fn zero() -> Expr {
    Expr::Cast {
        kind: CastKind::Cast,
        expr: Box::new(Expr::Value(
            Value::Number("0".into(), false).with_empty_span(),
        )),
        data_type: DataType::Double(ExactNumberInfo::None),
        array: false,
        format: None,
    }
}

/// Replaces nodes of a statement, each named by where it starts
/// ([`Site`]). A table or a `SELECT` is replaced after its contents are
/// visited, so a replacement is never visited itself: its nodes, which ddx
/// built, are never taken for the statement's, and whatever a replaced
/// `SELECT` held goes with it.
#[derive(Default)]
struct Rewriter {
    /// A `jvp` `SELECT`'s replacement.
    selects: HashMap<Location, Select>,
    /// What a `*` excludes.
    stars: HashMap<Location, ExcludeSelectItem>,
    /// What replaces a table, by where its name starts.
    reads: HashMap<Location, Gradients>,
    /// A `grad` or `vjp` call's replacement, by where its name starts.
    calls: HashMap<Location, Expr>,
    /// The name of a `grad` or `vjp` call that is a column of its own with
    /// no alias, by where its name starts.
    names: HashMap<Location, Ident>,
}

impl VisitorMut for Rewriter {
    type Break = ();

    fn pre_visit_select(&mut self, select: &mut Select) -> ControlFlow<()> {
        for item in &mut select.projection {
            if let SelectItem::UnnamedExpr(expr) = item {
                let alias = match &*expr {
                    Expr::Function(f) => self.names.remove(&f.name.span().start),
                    _ => None,
                };
                if let Some(alias) = alias {
                    // Its contents are visited after this, so the call
                    // under the alias is still replaced.
                    *item = SelectItem::ExprWithAlias {
                        expr: expr.clone(),
                        alias,
                    };
                }
                continue;
            }
            let (SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options)) = item
            else {
                continue;
            };
            if let Some(excluded) = self.stars.remove(&options.wildcard_token.0.span.start) {
                options.opt_exclude = Some(excluded);
            }
        }
        ControlFlow::Continue(())
    }

    fn post_visit_select(&mut self, select: &mut Select) -> ControlFlow<()> {
        if let Some(new) = select_at(select)
            .ok()
            .and_then(|at| self.selects.remove(&at))
        {
            *select = new;
        }
        ControlFlow::Continue(())
    }

    fn post_visit_table_factor(&mut self, factor: &mut TableFactor) -> ControlFlow<()> {
        let TableFactor::Table { name, .. } = factor else {
            return ControlFlow::Continue(());
        };
        if let Some(gradients) = self.reads.remove(&name.span().start) {
            *factor = gradients.over(factor.clone());
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &mut Expr) -> ControlFlow<()> {
        if let Expr::Function(f) = expr {
            if let Some(new) = self.calls.remove(&f.name.span().start) {
                *expr = new;
            }
        }
        ControlFlow::Continue(())
    }
}

/// `name` as a quoted SQL identifier.
pub(crate) fn quote(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}
