// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! A `grad` in a SQL statement does not compute the loss, which the statement
//! does not read. Its gradients are checked against those of the same loss
//! less a count, which needs the loss (for whether it is NULL).

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::error::Result;
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::dialect::GenericDialect;
use ddx_ad::substrait::proto::{NamedStruct, Plan};
use ddx_ad::{Backend, Bound, Programs};
use ddx_datafusion::ad;
use ddx_datafusion::engine::DataFusion;

/// `w` has a NULL value and a NULL dim; `x` joins it, with a row that matches
/// nothing; `n` holds only a NULL value, `e` no row.
async fn tables() -> SessionContext {
    let ctx = SessionContext::new();
    for sql in [
        "CREATE TABLE w (i BIGINT, g BIGINT, val DOUBLE, r REAL) AS VALUES \
         (0, 0, 0.5, 0.25), (1, 0, -1.0, 2.0), (2, 1, 2.0, NULL), (3, 1, NULL, 1.0), \
         (4, 1, 2.0, -0.5), (NULL, 0, 0.25, 4.0)",
        "CREATE TABLE x (i BIGINT, a DOUBLE) AS VALUES (0, 1.5), (1, -0.5), (2, 4.0), (9, 1.0)",
        "CREATE TABLE n (i BIGINT, val DOUBLE) AS VALUES (0, CAST(NULL AS DOUBLE))",
        "CREATE TABLE e (i BIGINT, val DOUBLE) AS SELECT 0, 1.0 WHERE false",
    ] {
        exec(&ctx, sql).await;
    }
    ctx
}

async fn exec(ctx: &SessionContext, sql: &str) {
    ctx.sql(sql).await.unwrap().collect().await.unwrap();
}

async fn show(ctx: &SessionContext, sql: &str) -> String {
    let df = ad::sql(ctx, sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    let batches = df.collect().await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    pretty_format_batches(&batches).unwrap().to_string()
}

/// DataFusion, recording the tables made.
struct Recording(DataFusion, Vec<String>);

impl Backend for Recording {
    type Error = datafusion::error::DataFusionError;
    type Compiled = ();

    async fn table_schema(&mut self, name: &str) -> Result<NamedStruct> {
        self.0.table_schema(name).await
    }
    async fn returns_rows(&mut self, plans: &[&Bound]) -> Result<Vec<bool>> {
        self.0.returns_rows(plans).await
    }
    async fn materialize(&mut self, name: &str, plan: &Bound) -> Result<()> {
        self.1.push(name.to_string());
        self.0.materialize(name, plan).await
    }
    async fn drop_table(&mut self, name: &str) -> Result<()> {
        self.0.drop_table(name).await
    }
    async fn plan_sql(&mut self, sql: &str) -> Result<Plan> {
        self.0.plan_sql(sql).await
    }
}

const GRAD: &str = "SELECT i, grad(l, w.val) AS d FROM w";

#[tokio::test]
async fn only_the_gradient_is_computed() {
    let vjp = "SELECT i, vjp(l, w.val, c) AS d FROM w";
    for (loss, call, steps) in [
        ("SUM(val * val)", GRAD, 1),
        ("AVG(val * val)", GRAD, 1),
        ("-AVG(val * val)", GRAD, 1),
        ("1 - SUM(val * val) / 2", GRAD, 1),
        // The cotangent is a table too.
        ("SUM(val * val)", vjp, 2),
        // Its derivative reads the sum, so the sum is a step or part of one,
        // but the value itself is not one.
        ("sqrt(SUM(val * val))", GRAD, 2),
    ] {
        let sql = format!("WITH l AS (SELECT {loss} AS l FROM w), c AS (SELECT 2.0 AS l) {call}");
        let mut backend = Recording(DataFusion(tables().await), Vec::new());
        let programs = Programs::new();
        let done = ddx_ad::rewrite(&mut backend, &programs, &[&sql], &GenericDialect {})
            .await
            .unwrap();
        assert!(!done.tables.iter().any(|t| t.ends_with("_value")));
        done.release(&mut backend, &programs).await.unwrap();
        assert!(backend.1.len() <= steps, "{loss}: {:?}", backend.1);
        assert!(!backend.1.iter().any(|t| t.ends_with("_value")));
        // Nor by a prepared run told that nothing reads it.
        let (prepared, run) =
            ddx_ad::prepare_with(&mut backend, &[&sql], &GenericDialect {}, false)
                .await
                .unwrap();
        run.release(&mut backend, &programs).await.unwrap();
        assert!(prepared.primals().is_empty());
        assert!(!backend.1.iter().any(|t| t.ends_with("_value")));
        // One that may read it computes it, for `Prepared::primals`.
        let (prepared, run) = ddx_ad::prepare(&mut backend, &[&sql], &GenericDialect {})
            .await
            .unwrap();
        let primal = &prepared.primals()[0].step;
        assert!(run.tables.contains(primal) && backend.1.contains(primal));
        run.release(&mut backend, &programs).await.unwrap();
    }
}

#[tokio::test]
async fn the_gradient_is_that_of_a_loss_that_is_computed() {
    let ctx = tables().await;
    for (loss, from, wrt) in [
        ("SUM(val * val)", "w", vec!["w.val"]),
        ("AVG(val * val)", "w", vec!["w.val"]),
        // A constant times an aggregate, plus one.
        ("-AVG(val * val)", "w", vec!["w.val"]),
        ("-SUM(val * val)", "n", vec!["n.val"]),
        ("1 - SUM(val * r) / 2", "w", vec!["w.val", "w.r"]),
        ("0.5 * MAX(val * val) * 3 + 1", "w", vec!["w.val"]),
        ("-SUM(val * val)", "w HAVING COUNT(*) > 100", vec!["w.val"]),
        // A row whose argument is NULL sends nothing to its other inputs.
        ("SUM(val * r)", "w", vec!["w.val", "w.r"]),
        ("AVG(val + r)", "w", vec!["w.val", "w.r"]),
        // A contraction, and an infinite term.
        (
            "SUM(x.a * w.val)",
            "x JOIN w ON x.i = w.i",
            vec!["w.val", "x.a"],
        ),
        (
            "AVG(x.a * w.val)",
            "x JOIN w ON x.i = w.i",
            vec!["w.val", "x.a"],
        ),
        ("SUM(ln(val - 0.5))", "w", vec!["w.val"]),
        // A NULL loss: no row, no row whose argument is not NULL.
        ("SUM(val * val)", "w WHERE i > 100", vec!["w.val"]),
        ("AVG(val * val)", "w WHERE i = 3", vec!["w.val"]),
        ("SUM(val * val)", "n", vec!["n.val"]),
        ("AVG(val * val)", "e", vec!["e.val"]),
        // An extreme, with a tie.
        ("MAX(val * val)", "w", vec!["w.val"]),
        // A sum of a sum, a mean of group means, a row number.
        (
            "SUM(s * s)",
            "(SELECT g, SUM(val) AS s, AVG(r) AS a FROM w GROUP BY g)",
            vec!["w.val"],
        ),
        (
            "AVG(s * a)",
            "(SELECT g, SUM(val) AS s, AVG(r) AS a FROM w GROUP BY g)",
            vec!["w.val", "w.r"],
        ),
        (
            "SUM(val * m)",
            "(SELECT val, MAX(val) OVER (PARTITION BY g) AS m FROM w)",
            vec!["w.val"],
        ),
        // No row of loss at all: HAVING drops it.
        ("SUM(val * val)", "w HAVING COUNT(*) > 100", vec!["w.val"]),
        ("SUM(val * val)", "w HAVING SUM(val) > 0", vec!["w.val"]),
        ("SUM(val * val)", "w OFFSET 1", vec!["w.val"]),
    ] {
        for of in &wrt {
            let table = of.split('.').next().unwrap();
            let grad = |l: &str| {
                format!(
                    "WITH l AS (SELECT {l} AS l FROM {from}) \
                     SELECT i, grad(l, {of}) AS d FROM {table} ORDER BY i"
                )
            };
            assert_eq!(
                show(&ctx, &grad(loss)).await,
                show(&ctx, &grad(&format!("{loss} - COUNT(*)"))).await,
                "{loss} FROM {from}, {of}"
            );
        }
    }
}

#[tokio::test]
async fn columns_that_cannot_be_null_have_the_same_gradient() {
    // DataFusion plans a CASE by whether its columns are declared NOT NULL.
    let ctx = SessionContext::new();
    for (t, not_null) in [("a", ""), ("b", "NOT NULL")] {
        exec(
            &ctx,
            &format!(
                "CREATE TABLE {t} (i BIGINT {not_null}, x DOUBLE {not_null}, val DOUBLE {not_null}) \
                 AS VALUES (0, 2.0, 0.5), (1, 0.5, 0.25), (2, 1.5, 0.1)"
            ),
        )
        .await;
    }
    for f in [
        "ln(val)",
        "log2(val)",
        "atan(val)",
        "sqrt(val)",
        "exp(val)",
        "power(val, 2)",
        "abs(val)",
        "x * ln(val)",
        "power(val * x - 1, 2)",
        "val * val",
        "val",
        "CASE WHEN val > 0.2 THEN ln(val) ELSE val END",
    ] {
        for loss in ["SUM", "-AVG", "MIN"] {
            for q in [
                "SELECT i, grad(l, val) AS d FROM {t} ORDER BY i",
                "SELECT i, vjp(l, val, c) AS d FROM {t} ORDER BY i",
                "SELECT i, jvp(d, {t}.val, 1) AS d FROM g ORDER BY i",
            ] {
                let sql = |t: &str| {
                    format!(
                        "WITH l AS (SELECT {loss}({f}) AS l FROM {t}), c AS (SELECT 2.0 AS l), \
                              g AS (SELECT i, grad(l, val) AS d FROM {t}) {}",
                        q.replace("{t}", t)
                    )
                };
                assert_eq!(
                    show(&ctx, &sql("b")).await,
                    show(&ctx, &sql("a")).await,
                    "{loss}({f}): {q}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_program_over_one_with_no_loss_still_runs() {
    // f = Σ val³: its Hessian's diagonal is 6 val.
    let ctx = tables().await;
    let nested = "WITH l AS (SELECT SUM(val * val * val) AS l FROM w), \
                       g AS (SELECT i, grad(l, val) AS d FROM w) \
                  SELECT i, jvp(d, w.val, 1) AS d FROM g ORDER BY i";
    assert_eq!(
        show(&ctx, nested).await,
        show(&ctx, "SELECT i, 6 * val AS d FROM w ORDER BY i").await
    );
}
