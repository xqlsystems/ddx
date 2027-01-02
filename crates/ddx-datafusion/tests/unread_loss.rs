// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! A `grad` in a SQL statement does not compute the loss, which the statement
//! does not read, or computes it from its own groups. Its gradients are
//! checked against those of a prepared run that computes the loss first.

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::error::Result;
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::dialect::GenericDialect;
use ddx_ad::substrait::proto::{NamedStruct, Plan};
use ddx_ad::{Backend, Bound, Dialect, Programs};
use ddx_datafusion::ad;
use ddx_datafusion::engine::DataFusion;

/// `w` has a NULL value and a NULL dim; `x` joins it, with a row that matches
/// nothing; `n` holds only a NULL value, `e` no row, `dc` a DECIMAL, `h` weights
/// that add to 1.
async fn tables() -> SessionContext {
    let ctx = SessionContext::new();
    for sql in [
        "CREATE TABLE w (i BIGINT, g BIGINT, val DOUBLE, r REAL) AS VALUES \
         (0, 0, 0.5, 0.25), (1, 0, -1.0, 2.0), (2, 1, 2.0, NULL), (3, 1, NULL, 1.0), \
         (4, 1, 2.0, -0.5), (NULL, 0, 0.25, 4.0)",
        "CREATE TABLE x (i BIGINT, a DOUBLE) AS VALUES (0, 1.5), (1, -0.5), (2, 4.0), (9, 1.0)",
        "CREATE TABLE n (i BIGINT, val DOUBLE) AS VALUES (0, CAST(NULL AS DOUBLE))",
        "CREATE TABLE e (i BIGINT, val DOUBLE) AS SELECT 0, 1.0 WHERE false",
        "CREATE TABLE dc (i BIGINT, s DOUBLE, c DECIMAL(9, 2)) AS VALUES \
         (0, 0.5, 1.5), (1, -1.0, 2.25), (2, 2.0, 0.1)",
        "CREATE TABLE h (i BIGINT, k BIGINT, p DOUBLE, val DOUBLE) AS VALUES \
         (0, 0, 0.1, 1.0), (1, 1, 0.3, 2.0), (2, 0, 0.25, 3.0), (3, 1, 0.35, 4.0)",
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

/// What `sql` gives when its losses are computed first, for
/// [`ddx_ad::Prepared::primals`].
async fn show_computed(ctx: &SessionContext, sql: &str) -> String {
    let (mut backend, programs) = (DataFusion(ctx.clone()), Programs::new());
    let (prepared, run) = ddx_ad::prepare(&mut backend, &[sql], &GenericDialect {})
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert!(run.tables.contains(&prepared.primals()[0].step));
    let df = ctx.sql(&run.statements[0]).await.unwrap();
    let batches = df.collect().await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    run.release(&mut backend, &programs).await.unwrap();
    pretty_format_batches(&batches).unwrap().to_string()
}

/// DataFusion, recording the tables made, and how many times the steps that
/// make them read `w`.
struct Recording(DataFusion, Vec<String>, usize);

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
        let sql = ddx_ad::to_sql(plan, Dialect::DuckDb).unwrap();
        self.2 += sql.matches("FROM \"w\"").count();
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
    // The gradient's step reads `w` for its rows and for those of the loss;
    // a third read is of the loss itself.
    for (loss, call, steps, reads) in [
        ("SUM(val * val)", GRAD, 1, 2),
        ("AVG(val * val)", GRAD, 1, 2),
        ("1 - AVG(val * val) / 2", GRAD, 1, 2),
        ("sqrt(SUM(val * val) / COUNT(*))", GRAD, 1, 2),
        ("-SUM(val * val) / COUNT(*)", GRAD, 1, 2),
        ("sqrt(AVG(val * val))", GRAD, 1, 2),
        ("SUM(val * val) / COUNT(val)", GRAD, 1, 2),
        // The cotangent is a table too.
        ("SUM(val * val) / SUM(r)", vjp, 2, 2),
        ("-MAX(val * val)", GRAD, 1, 2),
        // Not from its groups.
        ("sqrt(MAX(val * val))", GRAD, 1, 3),
        ("SUM(val * val) / COUNT(DISTINCT g)", GRAD, 2, 3),
        ("abs(SUM(val * val) - 1)", GRAD, 1, 3),
    ] {
        let sql = format!("WITH l AS (SELECT {loss} AS l FROM w), c AS (SELECT 2.0 AS l) {call}");
        let mut backend = Recording(DataFusion(tables().await), Vec::new(), 0);
        let programs = Programs::new();
        let done = ddx_ad::rewrite(&mut backend, &programs, &[&sql], &GenericDialect {})
            .await
            .unwrap();
        assert!(!done.tables.iter().any(|t| t.ends_with("_value")));
        done.release(&mut backend, &programs).await.unwrap();
        assert_eq!(backend.1.len(), steps, "{loss}: {:?}", backend.1);
        assert_eq!(backend.2, reads, "{loss}");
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
        // Formulas of sums, counts and means of the same rows.
        ("SUM(val * val) / COUNT(*)", "w", vec!["w.val"]),
        ("SUM(r * val * val) / SUM(r)", "w", vec!["w.val"]),
        ("sqrt(AVG(val * r) + 2)", "w", vec!["w.val", "w.r"]),
        ("SUM(val * val) / COUNT(*)", "n", vec!["n.val"]),
        ("SUM(val * r) / COUNT(val)", "w", vec!["w.val", "w.r"]),
        ("sqrt(COUNT(val)) * COUNT(r)", "w", vec!["w.val"]),
        ("SUM(val * val) / COUNT(*)", "e", vec!["e.val"]),
        (
            "CASE WHEN COUNT(*) > 9 THEN 1 ELSE 3 END * SUM(val)",
            "w",
            vec!["w.val"],
        ),
        (
            "sqrt(SUM(val * val))",
            "w HAVING COUNT(*) > 2",
            vec!["w.val"],
        ),
        (
            "sqrt(SUM(val * val))",
            "w HAVING COUNT(*) > 100",
            vec!["w.val"],
        ),
        // DataFusion rounds a DECIMAL's mean: 1.283333.
        ("SUM(s * s) / AVG(c)", "dc", vec!["dc.s"]),
        // Two that move, a mean whose argument a window reads.
        ("AVG(val) * AVG(r)", "w", vec!["w.val", "w.r"]),
        ("SUM(val) / SUM(r)", "w", vec!["w.val", "w.r"]),
        (
            "AVG(val * r - m)",
            "(SELECT val, r, AVG(val) OVER (PARTITION BY g) AS m FROM w)",
            vec!["w.val", "w.r"],
        ),
        // Three inputs.
        (
            "AVG(x.a * w.val * y.a)",
            "x JOIN w ON x.i = w.i JOIN x AS y ON y.i = w.g",
            vec!["w.val", "x.a"],
        ),
        // Groups of a join by a computed key, of tables and of aggregates.
        (
            "SUM(v * v)",
            "(SELECT SUM(x.a * w.val) AS v FROM x JOIN w ON x.i = w.i GROUP BY x.i + 1)",
            vec!["w.val", "x.a"],
        ),
        (
            "SUM(v * v)",
            "(SELECT SUM(a.v * b.v * c.v) AS v FROM m AS a JOIN m AS b ON a.g = b.g \
             JOIN m AS c ON b.g = c.g GROUP BY a.g + 1)",
            vec!["w.val"],
        ),
        // A window over the loss's one row, not over its groups.
        (
            "SUM(val * val) / COUNT(*) * ROW_NUMBER() OVER ()",
            "w",
            vec!["w.val"],
        ),
        (
            "SUM(SUM(val * val)) OVER (ORDER BY COUNT(*))",
            "w",
            vec!["w.val"],
        ),
        (
            "sqrt(s)",
            "(SELECT SUM(val * val) AS s, ROW_NUMBER() OVER () AS n FROM w) WHERE n = 1",
            vec!["w.val"],
        ),
        // Σ p is 1, and just below it added by group: the gradient takes the
        // branch the loss took.
        (
            "SUM(h.p * h.val * x.a)",
            "h JOIN x ON h.k = x.i HAVING SUM(h.p) >= 1",
            vec!["h.val", "x.a"],
        ),
        (
            "CASE WHEN SUM(h.p) >= 1 THEN SUM(h.p * h.val * x.a) ELSE 0 END",
            "h JOIN x ON h.k = x.i",
            vec!["h.val", "x.a"],
        ),
        // Of one-row tables joined to it.
        (
            "l.v * k.v",
            "(SELECT SUM(val * val) / COUNT(*) AS v, MAX(i) AS i FROM w) AS l \
             JOIN (SELECT MAX(a) AS v, MAX(i) - 5 AS i FROM x) AS k ON k.i = l.i",
            vec!["w.val"],
        ),
        (
            "l.v / (1 + k.v)",
            "(SELECT SUM(val * val) / COUNT(*) AS v FROM w) AS l \
             CROSS JOIN (SELECT MAX(a) AS v FROM x) AS k",
            vec!["w.val"],
        ),
        (
            "k.v * l.v",
            "(SELECT MAX(a) AS v FROM x) AS k \
             CROSS JOIN (SELECT SUM(val * val) / COUNT(*) AS v FROM w) AS l",
            vec!["w.val"],
        ),
        (
            "k.v * l.v",
            "(SELECT SUM(a) / COUNT(*) AS v FROM x) AS k \
             CROSS JOIN (SELECT SUM(val * val) / COUNT(*) AS v FROM w) AS l",
            vec!["w.val", "x.a"],
        ),
    ] {
        for of in &wrt {
            let table = of.split('.').next().unwrap();
            // `vjp` refuses an output joined to data that does not move.
            let calls = match from.contains(" AS k") {
                true => &["grad(l, {of})"][..],
                false => &["grad(l, {of})", "vjp(l, {of}, c)"],
            };
            for call in calls {
                let sql = format!(
                    "WITH m AS (SELECT g, AVG(val) AS v FROM w GROUP BY g), \
                     l AS (SELECT {loss} AS l FROM {from}), c AS (SELECT 2.0 AS l) \
                     SELECT i, {} AS d FROM {table} ORDER BY i",
                    call.replace("{of}", of)
                );
                assert_eq!(
                    show(&ctx, &sql).await,
                    show_computed(&ctx, &sql).await,
                    "{sql}"
                );
            }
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

#[tokio::test]
async fn a_constant_factor_is_that_of_the_loss() {
    // A run that computes the loss takes the same factor, so check by hand.
    let ctx = tables().await;
    for (loss, by_hand) in [
        ("-SUM(val * val)", "-2 * val"),
        ("3 - 2 * SUM(val * val) / 4", "-val"),
        ("-AVG(5 * val * val)", "-2 * val"),
        ("0.5 * SUM(val * val) * -3 + 1", "-3 * val"),
    ] {
        let sql = format!("WITH l AS (SELECT {loss} AS l FROM w) {GRAD} ORDER BY i");
        let expected = format!("SELECT i, {by_hand} AS d FROM w ORDER BY i");
        assert_eq!(
            show(&ctx, &sql).await,
            show(&ctx, &expected).await,
            "{loss}"
        );
    }
}
