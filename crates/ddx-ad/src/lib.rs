// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! `ddx-ad`: query-level automatic differentiation.
//!
//! `ddx-ad` differentiates a whole query, the way `jax.grad` differentiates a
//! function: given a Substrait plan whose result is a loss, it emits the
//! queries that compute the loss's gradient with respect to chosen table
//! columns.
//!
//! A query is a composition of relational operators (map, select, join,
//! aggregate), and each has a transpose rule, as each JAX primitive does. A
//! map computes each output row from one input row with scalar expressions;
//! the partial derivatives of those expressions come from `ddx-core`. Nothing in the query has
//! to be labelled for this; the one function ddx claims is
//! `ddx_stop_gradient`, JAX's `lax.stop_gradient`.
//!
//! [`grad`] and [`vjp`] take a plan and the `wrt` columns and return a
//! [`BackwardProgram`]: plain Substrait plans for an engine to run in order,
//! the last of which hold the gradients, shaped like the tables they are
//! gradients of. An engine runs a program with [`run`], given a [`Backend`]:
//! the four things only the engine can do. The table names
//! a program writes all start with a prefix unique to the program,
//! `__ddx_{id}_`; the `__ddx_` prefix is reserved.
//!
//! [`jvp`] is the forward-mode half: it rewrites the query so each relation
//! carries the tangent of its columns beside them, along a tangent of the
//! `wrt` columns the caller supplies, and returns a [`ForwardProgram`] that runs
//! by the same protocol.
//!
//! All three take a query's plan or a program of either kind
//! ([`Differentiable`]), so they compose as JAX's do: [`jvp`] of a `grad`
//! program is forward over reverse, a Hessian-vector product beside each
//! gradient; [`vjp`] of a `jvp` program is reverse over forward.
//!
//! The modules that read and write plans (`forward`, `emit`, `expr`,
//! `relation`) are public only with the `internals` feature, for this
//! workspace's tests: they are not part of the API, and a field renamed in
//! them is not a breaking change. They may become a supported plan builder
//! once a second adapter shows what it needs.
//!
//! # What you can extend, and what you cannot yet
//!
//! - **A scalar function's derivative.** Register a rule on a `ddx-core`
//!   engine ([`ddx_core::Ddx::register`]) and pass it with [`Options::ddx`],
//!   much as `jax.custom_jvp` does for one function. A unary function with a
//!   rule is differentiated wherever it appears in a projected expression.
//! - **What not to differentiate.** `ddx_stop_gradient(x)`, an identity the
//!   engine registers under that name, is a constant to ddx, like JAX's
//!   `lax.stop_gradient`.
//! - **The engine.** A program is plain Substrait plans, and [`run`] runs one
//!   on any [`Backend`], so a new engine writes four primitives and nothing
//!   about AD.
//!
//! A relational operator of the host's own has no extension point: a
//! user-defined aggregate, or a Substrait `ExtensionSingleRel`,
//! `ExtensionMultiRel` or `ExtensionLeafRel`, on a path the gradient flows
//! along, is refused as [`AdError::NotImplemented`]. Off that path (constant
//! data, or a subtree no gradient reaches) it is copied as it is.
//!
//! [`rewrite`] runs `grad(f, column)`, `vjp(f, column, cotangent)` and
//! `jvp(e, table.column, tangent)`, columns of a `SELECT`, in SQL statements
//! on any [`Backend`] that can also plan SQL, and rewrites each statement to
//! read what they computed: SQL calculus for any engine, in one call.
//!
//! # `substrait` version policy
//!
//! The public API takes and returns [`substrait::proto`] types, so the version
//! is pinned exactly and re-exported as [`crate::substrait`], like
//! `ddx_core::sqlparser`. An adapter should reach for plan types through this
//! re-export.

#![forbid(unsafe_code)]
// The Google Rust style guide's rules that clippy checks
// (https://google.github.io/styleguide/rustguide.html).
#![warn(
    missing_docs,
    clippy::unwrap_used,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::wildcard_imports
)]

mod compose;
mod contraction;
mod elementwise;
mod equal;
mod error;
mod functions;
mod inlined;
mod jvp;
mod opt;
mod optics;
mod partition;
mod program;
mod reduce;
mod run;
mod shift;
mod sql;
mod tables;
mod tangent;
mod to_sql;
mod totals;
mod transpose;

// Public only with the `internals` feature (see the crate docs).
#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod emit;
#[cfg(not(feature = "internals"))]
mod emit;
#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod expr;
#[cfg(not(feature = "internals"))]
mod expr;
#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod forward;
#[cfg(not(feature = "internals"))]
mod forward;
#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod relation;
#[cfg(not(feature = "internals"))]
mod relation;

pub use compose::Differentiable;
pub use emit::{rename_tables, tables_read};
pub use error::{AdError, Result};
pub use functions::STOP_GRADIENT;
pub use inlined::inlined_size;
pub use jvp::{jvp, jvp_with};
pub use program::{
    decode_plan, grad, grad_with, vjp, vjp_with, BackwardProgram, Bound, Check, ForwardProgram,
    Options, Step, Unbound,
};
pub use relation::ColumnRef;
pub use run::{run, Backend, Program, RunError};
pub use sql::{prepare, prepare_with, rewrite, view_probe, Prepared, Programs, Rewritten};
pub use tables::{InputTable, Of, OutputTable, Tangent};
pub use to_sql::{to_sql, Dialect};
#[cfg(feature = "internals")]
#[doc(hidden)]
pub use {
    elementwise::Elementwise,
    forward::Forward,
    functions::{normalize, Extensions, Function, Functions},
    relation::Table,
};

/// The exact `substrait` this crate was built against, re-exported so an
/// adapter links the same version.
pub use substrait;

/// The exact `ddx-core` this crate was built against.
pub use ddx_core;
