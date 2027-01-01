// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! Relations as ddx sees them: dims and values.
//!
//! JAX differentiates functions of arrays, and a gradient has the shape of
//! what it is taken with respect to. ddx differentiates queries over
//! relations, and plays the same game with the XQL data model: a
//! relation is an N-dimensional array stored long, one row per coordinate
//! tuple. Its columns are of two kinds.
//!
//! - **Dims** are the coordinates. Together they identify a row, and they are
//!   never differentiated: a gradient does not move a coordinate.
//! - **Values** are the numbers at a coordinate. They are what a gradient is
//!   taken with respect to, and what a tangent or cotangent is a number for.
//!
//! A tangent or cotangent of a relation is a relation with the same dims and
//! the same value columns, so a gradient comes back shaped like the table it is
//! the gradient of, as `jax.grad` returns a pytree shaped like its argument.
//!
//! For a table the query reads, the values are the columns named in `wrt`, and
//! the dims are all the others. A table whose every column is named in `wrt`
//! has no dims and is refused, except by a `jvp` along a number, which joins
//! nothing by them. That the dims identify the rows (no two rows
//! share a dim tuple) is the XQL model's promise. A plan cannot show it, so
//! each program carries a check that runs before its steps
//! ([`crate::BackwardProgram::checks`]) and refuses a table that breaks it,
//! rather than give rows that share dims their summed gradient. For a relation the query computes, the plan
//! says which is which: a `GROUP BY` key is a dim, an aggregate is a value, and
//! a join's dims are both sides' dims.

use substrait::proto::NamedStruct;

use crate::error::{AdError, Result};

/// A column of a table the query reads: what a gradient is taken with respect
/// to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ColumnRef {
    /// The table, as the plan names it: `weights`, or `schema.weights`.
    ///
    /// It is matched against the names of the tables the plan reads, ignoring
    /// case (a producer folds unquoted identifiers). A qualified name must
    /// match all of a table's name; a bare name matches a table whose last
    /// part it is, so `weights` matches `schema.weights`. A bare name that
    /// matches tables in two schemas is refused, listing them: which rows get
    /// a gradient is not guessed. Some producers drop the schema before ddx
    /// sees the plan (Ibis writes `schema.weights` as `weights`), and then
    /// only the bare name matches; the error says so.
    pub table: String,
    /// The column.
    pub column: String,
}

impl ColumnRef {
    /// `table.column`.
    pub fn new(table: impl Into<String>, column: impl Into<String>) -> Self {
        ColumnRef {
            table: table.into(),
            column: column.into(),
        }
    }
}

/// A table the query reads that a gradient is taken with respect to.
#[derive(Debug, Clone)]
pub struct Table {
    /// Its name parts, as the plan's reads give them.
    pub names: Vec<String>,
    /// Its full schema.
    pub schema: NamedStruct,
    /// The positions of its dims: every column not named in `wrt`.
    pub dims: Vec<usize>,
    /// The positions of its values: the columns named in `wrt`.
    pub values: Vec<usize>,
}

impl Table {
    /// The column names.
    #[must_use]
    pub fn columns(&self) -> &[String] {
        &self.schema.names
    }

    /// Returns this table if it has at least one dim, or an error otherwise.
    /// A cotangent, or a table of tangents, is keyed by its table's dims; with
    /// none, nothing tells one row's from another's, and every row would get
    /// the sum.
    pub(crate) fn identified(self) -> Result<Self> {
        if self.dims.is_empty() {
            return Err(AdError::InvalidWrt(format!(
                "every column of table `{}` is a wrt column, so no column identifies its \
                 rows and their gradients cannot be told apart. Add a dim column (a row \
                 index or coordinate) to the table",
                self.names.join(".")
            )));
        }
        Ok(self)
    }
}

/// Does the `wrt` table name `wanted` name the table `names`?
///
/// Compared case-insensitively, as columns are: a producer folds unquoted
/// identifiers (DataFusion to lower case), so `W` in a `wrt` names the table a
/// query wrote as `W` and the plan reads as `w`.
pub(crate) fn table_matches(wanted: &str, names: &[String]) -> bool {
    names.join(".").eq_ignore_ascii_case(wanted)
        || (!wanted.contains('.') && names.last().is_some_and(|n| n.eq_ignore_ascii_case(wanted)))
}

/// The column called `wanted`: an exact match, else the only
/// case-insensitive one.
pub(crate) fn find_column(columns: &[String], wanted: &str) -> Option<usize> {
    if let Some(i) = columns.iter().position(|c| c == wanted) {
        return Some(i);
    }
    let mut folded = columns
        .iter()
        .enumerate()
        .filter(|(_, c)| c.eq_ignore_ascii_case(wanted));
    match (folded.next(), folded.next()) {
        (Some((i, _)), None) => Some(i),
        _ => None,
    }
}
