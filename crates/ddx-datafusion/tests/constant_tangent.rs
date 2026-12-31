// SPDX-FileCopyrightText: 2026 Alexander Merose <al@merose.com> & ddx Authors
//
// SPDX-License-Identifier: Apache-2.0

//! `jvp(e, t.c, 1)`, along one number: the number is written into the plan,
//! so the program is one step over the query's own tables. Its results are
//! checked against the same `jvp` along a table that holds that number at
//! every row, which joins.

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::error::Result;
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::dialect::GenericDialect;
use ddx_ad::substrait::proto::{NamedStruct, Plan};
use ddx_ad::{Backend, Bound, Programs};
use ddx_datafusion::ad;
use ddx_datafusion::engine::DataFusion;

async fn exec(ctx: &SessionContext, sql: &str) {
    ctx.sql(sql).await.unwrap().collect().await.unwrap();
}

/// The rows of `sql`, as text that shows every bit of a number.
async fn show(ctx: &SessionContext, sql: &str) -> String {
    let df = ad::sql(ctx, sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    let batches = df.collect().await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    pretty_format_batches(&batches).unwrap().to_string()
}

/// `w` has a NULL value, a NULL dim and a tie for its largest value; `x`
/// joins it, with a row that matches nothing.
async fn tables() -> SessionContext {
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE w (i BIGINT, g BIGINT, val DOUBLE, r REAL) AS VALUES \
         (0, 0, 0.5, 0.25), (1, 0, -1.0, 2.0), (2, 1, 2.0, NULL), (3, 1, NULL, 1.0), \
         (4, 1, 2.0, -0.5), (NULL, 0, 0.25, 4.0)",
    )
    .await;
    exec(
        &ctx,
        "CREATE TABLE x (i BIGINT, a DOUBLE) AS VALUES (0, 1.5), (1, -0.5), (2, 4.0), (9, 1.0)",
    )
    .await;
    ctx
}

#[tokio::test]
async fn it_agrees_with_a_tangent_table_of_the_same_number() {
    let ctx = tables().await;
    for (column, query) in [
        // Row by row, over NULLs and either float type.
        (
            "val",
            "SELECT i, val, jvp(sin(val) * val, w.val, T) AS d FROM w ORDER BY i",
        ),
        (
            "r",
            "SELECT i, r, jvp(r * r, w.r, T) AS d FROM w ORDER BY i",
        ),
        (
            "val",
            "SELECT i, jvp(coalesce(val, 0), w.val, T) AS d FROM w ORDER BY i",
        ),
        (
            "val",
            "SELECT i, jvp(CASE WHEN val > 0 THEN val * val ELSE 0 END, w.val, T) AS d \
                 FROM w ORDER BY i",
        ),
        (
            "val",
            "SELECT i, jvp(val * val, w.val, T) AS d FROM w WHERE i < 3 AND val > 0 \
                 ORDER BY i",
        ),
        // Through joins: inner, outer (rows of `x` that match no row of
        // `w`), and `w` with itself.
        (
            "val",
            "SELECT x.i, jvp(x.a * w.val * w.val, w.val, T) AS d \
                 FROM x JOIN w ON x.i = w.i ORDER BY i",
        ),
        (
            "val",
            "SELECT x.i, jvp(x.a * w.val, w.val, T) AS d \
                 FROM x LEFT JOIN w ON x.i = w.i ORDER BY i",
        ),
        (
            "val",
            "SELECT w.i, jvp(w.val * u.val, w.val, T) AS d \
                 FROM w JOIN w AS u ON w.i = u.i ORDER BY i",
        ),
        // Through reductions, with a tie for the MAX, and a window.
        (
            "val",
            "SELECT g, jvp(SUM(val * val), w.val, T) AS s, jvp(AVG(val), w.val, T) AS a, \
                 jvp(MAX(val * val), w.val, T) AS m FROM w GROUP BY g ORDER BY g",
        ),
        (
            "val",
            "SELECT i, jvp(SUM(val) OVER (PARTITION BY g) * val, w.val, T) AS d \
                 FROM w ORDER BY i",
        ),
        (
            "val",
            "SELECT jvp(SUM(val), w.val, T) AS d FROM w WHERE i > 100",
        ),
        // Through a CTE read twice.
        (
            "val",
            "SELECT a.i, jvp(a.y * b.y, w.val, T) AS d \
                 FROM c AS a JOIN c AS b ON a.i = b.i ORDER BY i",
        ),
    ] {
        for number in ["1", "-0.5"] {
            let table = format!(
                "WITH c AS (SELECT i, val * val AS y FROM w), v AS (SELECT {}, \
                 CAST({number} AS DOUBLE) AS {column} FROM w) {}",
                if column == "val" {
                    "i, g, r"
                } else {
                    "i, g, val"
                },
                query.replace(", T)", ", v)")
            );
            let along = format!(
                "WITH c AS (SELECT i, val * val AS y FROM w) {}",
                query.replace(", T)", &format!(", {number})"))
            );
            assert_eq!(
                show(&ctx, &along).await,
                show(&ctx, &table).await,
                "{along}"
            );
        }
    }
}

#[tokio::test]
async fn it_nests() {
    // d²/dval² of val³ is 6 val, and grad of Σ d/dval (val³) is the same.
    let ctx = tables().await;
    let want = show(
        &ctx,
        "SELECT i, 6 * val AS d FROM w WHERE i >= 0 ORDER BY i",
    )
    .await;
    let twice = "WITH a AS (SELECT i, jvp(val * val * val, w.val, 1) AS d1 FROM w), \
                      b AS (SELECT i, jvp(d1, w.val, 1) AS d FROM a) \
                 SELECT i, d FROM b WHERE i >= 0 ORDER BY i";
    assert_eq!(show(&ctx, twice).await, want);
    exec(
        &ctx,
        "CREATE TABLE u (i BIGINT, val DOUBLE) AS SELECT i, val FROM w WHERE val IS NOT NULL",
    )
    .await;
    let want = show(&ctx, "SELECT i, 6 * val AS d FROM u ORDER BY i").await;
    let reverse = "WITH a AS (SELECT i, jvp(val * val * val, u.val, 1) AS d1 FROM u), \
                        l AS (SELECT SUM(d1) AS l FROM a) \
                   SELECT i, grad(l, val) AS d FROM u ORDER BY i";
    assert_eq!(show(&ctx, reverse).await, want);
    let forward = "WITH l AS (SELECT SUM(val * val * val) AS l FROM u), \
                        g AS (SELECT i, grad(l, val) AS g FROM u) \
                   SELECT i, jvp(g, u.val, 1) AS d FROM g ORDER BY i";
    assert_eq!(show(&ctx, forward).await, want);
}

#[tokio::test]
async fn a_program_kept_for_one_number_is_not_run_for_another() {
    // The number is in the plan, so along 2 must not find along 1's program.
    let ctx = tables().await;
    let d = |n: &str| format!("SELECT i, jvp(val * val, w.val, {n}) AS d FROM w ORDER BY i");
    let hand = |n: &str| format!("SELECT i, {n} * 2 * val AS d FROM w ORDER BY i");
    for n in ["1.0", "2.0", "1.0", "-3.0"] {
        assert_eq!(show(&ctx, &d(n)).await, show(&ctx, &hand(n)).await, "{n}");
    }
}

#[tokio::test]
async fn rows_that_share_their_dims_each_have_their_derivative() {
    // Nothing is joined, so nothing needs to tell the rows apart.
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE t (i BIGINT, z DOUBLE) AS VALUES (0, 1.0), (0, 2.0), (0, 2.0), (1, 3.0)",
    )
    .await;
    assert_eq!(
        show(&ctx, "SELECT z, jvp(z * z, t.z, 1) AS d FROM t ORDER BY z").await,
        show(&ctx, "SELECT z, 2 * z AS d FROM t ORDER BY z").await
    );
    // Along a table they still must be told apart.
    let e = ad::sql(
        &ctx,
        "WITH v AS (SELECT DISTINCT i, 1.0 AS z FROM t) SELECT z, jvp(z * z, t.z, v) AS d FROM t",
    )
    .await
    .unwrap_err();
    assert!(e.to_string().contains("share their dims"), "{e}");
}

#[tokio::test]
async fn a_table_whose_every_column_moves_needs_no_dim() {
    // A bare list of depths, one repeated and one NULL, along with a table
    // of two columns that both move.
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE t (z DOUBLE) AS VALUES (1.0), (2.0), (2.0), (NULL)",
    )
    .await;
    exec(
        &ctx,
        "CREATE TABLE p (a DOUBLE, b REAL) AS VALUES (3.0, 0.5), (-1.0, 2.0)",
    )
    .await;
    for (jvp, hand) in [
        (
            "SELECT z, jvp(z * z, t.z, 1) AS d FROM t ORDER BY z",
            "SELECT z, 2 * z AS d FROM t ORDER BY z",
        ),
        // A curve per row of `p` at each depth, along each.
        (
            "SELECT p.a, z, jvp(p.a * z * z, t.z, 1) AS dz, jvp(p.a * z * z, p.a, 1) AS da, \
             jvp(p.a * p.b, p.a, p.b, 1) AS ab FROM p CROSS JOIN t ORDER BY a, z",
            "SELECT p.a, z, 2 * p.a * z AS dz, z * z AS da, p.b + p.a AS ab \
             FROM p CROSS JOIN t ORDER BY a, z",
        ),
        (
            "SELECT jvp(SUM(z * z), t.z, 1) AS s, jvp(MAX(z * z), t.z, 1) AS m FROM t",
            "SELECT 2 * SUM(z) AS s, 2 * MAX(z) AS m FROM t",
        ),
        // The second derivative.
        (
            "WITH f AS (SELECT z, jvp(z * z * z, t.z, 1) AS d FROM t) \
             SELECT z, jvp(d, t.z, 1) AS d FROM f ORDER BY z",
            "SELECT z, 6 * z AS d FROM t ORDER BY z",
        ),
    ] {
        assert_eq!(show(&ctx, jvp).await, show(&ctx, hand).await, "{jvp}");
    }
    // What joins or sums by the dims still needs one.
    for sql in [
        "WITH v AS (SELECT 1.0 AS z) SELECT z, jvp(z * z, t.z, v) AS d FROM t",
        "WITH l AS (SELECT SUM(z * z) AS l FROM t) SELECT z, grad(l, t.z) AS d FROM t",
        "WITH f AS (SELECT z, jvp(z * z * z, t.z, 1) AS d FROM t), \
              l AS (SELECT SUM(d) AS l FROM f) SELECT z, grad(l, t.z) AS d FROM t",
    ] {
        let e = ad::sql(&ctx, sql).await.unwrap_err().to_string();
        assert!(e.contains("no column identifies its rows"), "{sql}: {e}");
    }
}

/// DataFusion, recording the tables a rewrite makes and the checks it runs.
struct Recording {
    inner: DataFusion,
    made: Vec<String>,
    checks: usize,
}

impl Backend for Recording {
    type Error = datafusion::error::DataFusionError;
    type Compiled = ();

    async fn table_schema(&mut self, name: &str) -> Result<NamedStruct> {
        self.inner.table_schema(name).await
    }

    async fn returns_rows(&mut self, plans: &[&Bound]) -> Result<Vec<bool>> {
        self.checks += plans.len();
        self.inner.returns_rows(plans).await
    }

    async fn materialize(&mut self, name: &str, plan: &Bound) -> Result<()> {
        self.made.push(name.to_string());
        self.inner.materialize(name, plan).await
    }

    async fn drop_table(&mut self, name: &str) -> Result<()> {
        self.inner.drop_table(name).await
    }

    async fn plan_sql(&mut self, sql: &str) -> Result<Plan> {
        self.inner.plan_sql(sql).await
    }
}

/// The steps and checks a rewrite of `sql` over [`tables`] runs.
async fn runs(sql: &str) -> (Vec<String>, usize) {
    let mut backend = Recording {
        inner: DataFusion(tables().await),
        made: Vec::new(),
        checks: 0,
    };
    let programs = Programs::new();
    let done = ddx_ad::rewrite(&mut backend, &programs, &[sql], &GenericDialect {})
        .await
        .unwrap();
    done.release(&mut backend, &programs).await.unwrap();
    (backend.made, backend.checks)
}

#[tokio::test]
async fn it_runs_one_step_and_no_check() {
    let (made, checks) = runs("SELECT i, jvp(val * val, w.val, 1) AS d FROM w").await;
    assert_eq!((made.len(), checks), (1, 0), "{made:?}");
    // Along several columns too, of either table.
    let (made, checks) = runs(
        "SELECT w.i, jvp(x.a * w.val * w.r, w.val, 1) AS a, jvp(x.a * w.val * w.r, w.r, 1) AS b, \
         jvp(x.a * w.val * w.r, x.a, 2) AS c FROM w JOIN x ON w.i = x.i",
    )
    .await;
    assert_eq!((made.len(), checks), (1, 0), "{made:?}");
}

#[tokio::test]
async fn several_in_one_select_agree_with_each_in_its_own() {
    let ctx = tables().await;
    // Each: the SELECT's own columns, its jvp calls, and what follows them.
    let y = "x.a * w.val * w.val / (1 + w.r * w.r)";
    let on = "FROM x JOIN w ON x.i = w.i ORDER BY i";
    for (keys, calls, rest) in [
        // One expression along each of its columns, a row of a Jacobian;
        // and one column along two numbers.
        (
            "x.i",
            vec![
                format!("jvp({y}, x.a, 1)"),
                format!("jvp({y}, w.val, 1)"),
                format!("jvp({y}, w.r, 1)"),
                format!("jvp({y}, w.r, -0.5)"),
                format!("jvp({y}, w.val, w.r, 1)"),
            ],
            on,
        ),
        // Different expressions, a column among them, and one that does
        // not move along its column.
        (
            "x.i, w.val",
            vec![
                "jvp(sin(w.val), w.val, 1)".into(),
                "jvp(w.r, w.r, 3)".into(),
                "jvp(x.a * w.r, w.r, 1)".into(),
                "jvp(x.a * w.r, w.val, 1)".into(),
            ],
            on,
        ),
        // Reductions: the extreme's window is the same along either.
        (
            "g",
            vec![
                "jvp(SUM(val * r), w.val, 1)".into(),
                "jvp(SUM(val * r), w.r, 1)".into(),
                "jvp(MAX(val * val + r), w.val, 1)".into(),
                "jvp(MAX(val * val + r), w.r, 1)".into(),
                "jvp(AVG(r), w.r, 1)".into(),
            ],
            "FROM w GROUP BY g ORDER BY g",
        ),
        // Windows.
        (
            "i",
            vec![
                "jvp(SUM(val) OVER (PARTITION BY g) * r, w.val, 1)".into(),
                "jvp(SUM(val) OVER (PARTITION BY g) * r, w.r, 1)".into(),
                "jvp(MAX(val) OVER (PARTITION BY g), w.val, 1)".into(),
                "jvp(MAX(val) OVER (PARTITION BY g), w.r, 1)".into(),
            ],
            "FROM w ORDER BY i",
        ),
        // A UNION ALL whose inputs move along different columns, and a CTE
        // read twice, which is a step of its own.
        (
            "i, y",
            vec!["jvp(y, w.val, 1)".into(), "jvp(y, w.r, 1)".into()],
            "FROM u ORDER BY i, y",
        ),
        (
            "p.i",
            vec![
                "jvp(p.y * q.y, w.val, 1)".into(),
                "jvp(p.y * q.y, w.r, 1)".into(),
            ],
            "FROM c AS p JOIN c AS q ON p.i = q.i ORDER BY i",
        ),
    ] {
        let with = "WITH c AS (SELECT i, val * val + r AS y FROM w), \
                    u AS (SELECT i, val * val AS y FROM w UNION ALL SELECT i, r * val AS y FROM w)";
        let all: Vec<String> = calls
            .iter()
            .enumerate()
            .map(|(k, c)| format!("{c} AS d{k}"))
            .collect();
        let together = show(
            &ctx,
            &format!("{with} SELECT {keys}, {} {rest}", all.join(", ")),
        )
        .await;
        let cells = |table: &str, from_end: usize| -> Vec<String> {
            table
                .lines()
                .filter(|l| l.starts_with('|'))
                .map(|l| {
                    l.split('|')
                        .rev()
                        .nth(from_end + 1)
                        .unwrap()
                        .trim()
                        .to_string()
                })
                .collect()
        };
        for (k, call) in all.iter().enumerate() {
            let alone = show(&ctx, &format!("{with} SELECT {keys}, {call} {rest}")).await;
            assert_eq!(
                cells(&together, all.len() - 1 - k),
                cells(&alone, 0),
                "{call} {rest}\n{together}\n{alone}"
            );
        }
    }
}

#[tokio::test]
async fn several_over_a_gradient_are_its_hessian_where_rows_do_not_mix() {
    // f = Σ a² b: the Hessian of each row is [[2b, 2a], [2a, 0]].
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE p (i BIGINT, a DOUBLE, b DOUBLE) AS VALUES (0, 1.0, 2.0), (1, 3.0, -1.0)",
    )
    .await;
    let hessian = "WITH l AS (SELECT SUM(a * a * b) AS l FROM p), \
                        g AS (SELECT i, grad(l, a) AS ga, grad(l, b) AS gb FROM p) \
                   SELECT i, jvp(ga, p.a, 1) AS aa, jvp(ga, p.b, 1) AS ab, \
                          jvp(gb, p.a, 1) AS ba, jvp(gb, p.b, 1) AS bb FROM g ORDER BY i";
    assert_eq!(
        show(&ctx, hessian).await,
        show(
            &ctx,
            "SELECT i, 2 * b AS aa, 2 * a AS ab, 2 * a AS ba, 0 * a AS bb FROM p ORDER BY i"
        )
        .await
    );
    // f = (Σ a)² Σ b has every row's `a` in each gradient, and a number moves
    // them all at once: H·1, the sum over the rows' entries, not the entry.
    let mixed = hessian.replace("SUM(a * a * b)", "SUM(a) * SUM(a) * SUM(b)");
    assert_eq!(
        show(&ctx, &mixed).await,
        show(
            &ctx,
            "WITH s AS (SELECT SUM(a) AS a, SUM(b) AS b, COUNT(*) AS n FROM p) \
             SELECT i, n * 2 * s.b AS aa, n * 2 * s.a AS ab, n * 2 * s.a AS ba, 0 * s.a AS bb \
             FROM p CROSS JOIN s ORDER BY i"
        )
        .await
    );
}

#[tokio::test]
async fn columns_whose_names_differ_only_in_case_are_two_directions() {
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE t (\"a\" DOUBLE, \"A\" DOUBLE) AS VALUES (2.0, 5.0)",
    )
    .await;
    let f = "\"a\" * \"a\" * \"A\"";
    assert_eq!(
        show(
            &ctx,
            &format!("SELECT jvp({f}, t.\"a\", 1) AS x, jvp({f}, t.\"A\", 1) AS y FROM t")
        )
        .await,
        show(
            &ctx,
            "SELECT 2 * \"a\" * \"A\" AS x, \"a\" * \"a\" AS y FROM t"
        )
        .await
    );
}

#[tokio::test]
async fn a_program_kept_for_some_directions_is_not_run_for_others() {
    let ctx = tables().await;
    let d = |a: &str, b: &str| {
        format!(
            "SELECT i, jvp(val * val * i, w.{a}, 1) AS x, jvp(val * val * i, w.{b}, 1) AS y \
             FROM w WHERE i < 3 ORDER BY i"
        )
    };
    let hand = |x: &str, y: &str| {
        format!("SELECT i, {x} * i AS x, {y} * i AS y FROM w WHERE i < 3 ORDER BY i")
    };
    for (a, b, x, y) in [
        ("val", "r", "2 * val", "0 * val * val"),
        ("r", "val", "0 * val * val", "2 * val"),
    ] {
        // `r` does not enter the expression, so its derivative is 0.
        let got = show(&ctx, &d(a, b)).await.replace("-0.0", "0.0");
        let want = show(&ctx, &hand(x, y)).await.replace("-0.0", "0.0");
        assert_eq!(got, want);
    }
}

#[tokio::test]
async fn a_tangent_ddx_cannot_give_is_refused_only_where_it_is_asked_for() {
    // `k`, a GROUP BY key computed from `val`, has no tangent along `val`,
    // but moves with nothing along `r`.
    let ctx = tables().await;
    let q = |column: &str| {
        format!(
            "WITH c AS (SELECT val * 2 AS k, SUM(r) AS s FROM w GROUP BY val * 2) \
             SELECT jvp(s, w.r, 1) AS ds, jvp(k, w.{column}, 1) AS dk FROM c"
        )
    };
    ad::sql(&ctx, &q("r")).await.unwrap();
    // Nor along one direction, a number or a table.
    for along in ["1", "v"] {
        let sql = format!(
            "WITH v AS (SELECT i, g, r, 1.0 AS val FROM w), \
                  c AS (SELECT val * 2 AS k, SUM(r * val) AS s FROM w GROUP BY val * 2) \
             SELECT k, jvp(s, w.val, {along}) AS ds FROM c ORDER BY k"
        );
        ad::sql(&ctx, &sql).await.unwrap();
        let e = ad::sql(&ctx, &sql.replace("jvp(s,", "jvp(k,"))
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("GROUP BY key"), "{e}");
    }
    let e = ad::sql(&ctx, &q("val")).await.unwrap_err().to_string();
    assert!(e.contains("GROUP BY key"), "{e}");
    // The failed statement left nothing behind.
    let left: Vec<String> = ctx
        .catalog("datafusion")
        .unwrap()
        .schema("public")
        .unwrap()
        .table_names()
        .into_iter()
        .filter(|t| t.starts_with("__ddx"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

#[tokio::test]
async fn a_window_whose_tangent_is_not_asked_for_may_have_none() {
    let ctx = tables().await;
    let q = |call: &str| {
        format!("SELECT val, SUM(val) OVER () AS w, {call} AS d FROM w GROUP BY val ORDER BY val")
    };
    ad::sql(&ctx, &q("jvp(SUM(r), w.val, 1)")).await.unwrap();
    let e = ad::sql(&ctx, &q("jvp(SUM(val) OVER (), w.val, 1)"))
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("GROUP BY key"), "{e}");
}

#[tokio::test]
async fn a_select_distinct_is_refused() {
    // Its rows would be told apart by `i * 1.0`, whose tangent is 0 in all.
    let ctx = tables().await;
    let e = ad::sql(
        &ctx,
        "SELECT DISTINCT g, jvp(i * 1.0, w.val, 1) AS d FROM w",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(e.contains("SELECT DISTINCT over a CTE"), "{e}");
}

#[tokio::test]
async fn columns_that_cannot_be_null_have_the_same_derivative() {
    // DataFusion plans a CASE by whether its columns are declared NOT NULL.
    let ctx = SessionContext::new();
    for (t, not_null) in [("a", ""), ("b", "NOT NULL")] {
        exec(
            &ctx,
            &format!(
                "CREATE TABLE {t} (i BIGINT {not_null}, g BIGINT {not_null}, x DOUBLE {not_null}, \
                 val DOUBLE {not_null}) \
                 AS VALUES (0, 0, 2.0, 0.5), (1, 0, 0.5, 0.25), (2, 1, 1.5, 0.1)"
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
        for q in [
            "SELECT i, jvp({f}, {t}.val, 1) AS d, jvp({f}, {t}.x, 2) AS e FROM {t} ORDER BY i",
            "SELECT g, jvp(SUM({f}), {t}.val, 1) AS d, jvp(AVG({f}), {t}.x, 1) AS e, \
                    jvp(MAX({f}), {t}.val, 1) AS m FROM {t} GROUP BY g ORDER BY g",
            "SELECT i, jvp(SUM({f}) OVER (PARTITION BY g), {t}.val, 1) AS d, \
                    jvp(MIN({f}) OVER (PARTITION BY g), {t}.val, 1) AS m FROM {t} ORDER BY i",
            "WITH l AS (SELECT SUM({f}) AS l FROM {t}), g AS (SELECT i, grad(l, val) AS d FROM {t}) \
             SELECT i, jvp(d, {t}.val, 1) AS d FROM g ORDER BY i",
            "WITH d AS (SELECT i, jvp({f}, {t}.val, 1) AS d FROM {t}), l AS (SELECT SUM(d) AS l FROM d) \
             SELECT i, grad(l, val) AS d FROM {t} ORDER BY i",
            "WITH v AS (SELECT i, g, x, 1.0 AS val FROM {t}) \
             SELECT i, jvp({f}, {t}.val, v) AS d FROM {t} ORDER BY i",
        ] {
            let sql = |t: &str| q.replace("{f}", f).replace("{t}", t);
            assert_eq!(
                show(&ctx, &sql("b")).await,
                show(&ctx, &sql("a")).await,
                "{}",
                sql("b")
            );
        }
    }
}

#[tokio::test]
async fn a_table_and_a_number_in_one_select_are_refused() {
    let ctx = tables().await;
    let e = ad::sql(
        &ctx,
        "WITH v AS (SELECT i, g, r, 1.0 AS val FROM w) \
         SELECT jvp(val * r, w.val, v) AS a, jvp(val * r, w.r, 1) AS b FROM w",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(e.contains("unless every tangent is a number"), "{e}");
}

#[tokio::test]
async fn only_asked_for_pairs_are_computed() {
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE p (i BIGINT, g BIGINT, a DOUBLE, b DOUBLE, c DOUBLE, d DOUBLE) AS VALUES \
         (0, 0, 1.0, 2.0, 0.5, 1.5), \
         (1, 0, 2.0, 0.5, 1.5, 0.25), \
         (2, 1, 0.5, 1.5, 2.0, 1.0)",
    )
    .await;

    // 4 distinct expressions each reading all 4 columns, each along 1 direction:
    // 4 tangents emitted, not 4 * 4 = 16.
    let wide = "SELECT i, \
                jvp(sin(a + b + c + d), p.a, 1) AS da, \
                jvp(cos(a * b + c * d), p.b, 1) AS db, \
                jvp(exp(a - b + c - d), p.c, 1) AS dc, \
                jvp(a * b * c * d, p.d, 1) AS dd \
                FROM p ORDER BY i";
    let (prepared, _) = ddx_ad::prepare(&mut DataFusion(ctx.clone()), &[wide], &GenericDialect {})
        .await
        .unwrap();
    let primals = prepared.primals();
    assert_eq!(primals.len(), 1);
    assert_eq!(primals[0].tangents.len(), 4);
    assert_eq!(
        show(&ctx, wide).await,
        show(
            &ctx,
            "WITH x0 AS (SELECT i, jvp(sin(a + b + c + d), p.a, 1) AS da FROM p), \
                  x1 AS (SELECT i, jvp(cos(a * b + c * d), p.b, 1) AS db FROM p), \
                  x2 AS (SELECT i, jvp(exp(a - b + c - d), p.c, 1) AS dc FROM p), \
                  x3 AS (SELECT i, jvp(a * b * c * d, p.d, 1) AS dd FROM p) \
             SELECT x0.i, x0.da, x1.db, x2.dc, x3.dd \
             FROM x0 JOIN x1 ON x0.i = x1.i JOIN x2 ON x0.i = x2.i JOIN x3 ON x0.i = x3.i \
             ORDER BY x0.i"
        )
        .await
    );

    // Grouped aggregate: 2 measures along 2 different directions give 2
    // tangents, not 4.
    let grouped = "SELECT g, \
                   jvp(SUM(a * b), p.a, 1) AS da, \
                   jvp(AVG(a + b), p.b, 1) AS db \
                   FROM p GROUP BY g ORDER BY g";
    let (prepared, _) =
        ddx_ad::prepare(&mut DataFusion(ctx.clone()), &[grouped], &GenericDialect {})
            .await
            .unwrap();
    assert_eq!(prepared.primals()[0].tangents.len(), 2);
    assert_eq!(
        show(&ctx, grouped).await,
        show(
            &ctx,
            "WITH x0 AS (SELECT g, jvp(SUM(a * b), p.a, 1) AS da FROM p GROUP BY g), \
                  x1 AS (SELECT g, jvp(AVG(a + b), p.b, 1) AS db FROM p GROUP BY g) \
             SELECT x0.g, x0.da, x1.db FROM x0 JOIN x1 ON x0.g = x1.g ORDER BY x0.g"
        )
        .await
    );

    // Reused expression: 3 asked-for (expression, direction) pairs give 3
    // tangents, not 4.
    let reused = "SELECT i, sin(a * b) AS y, \
                  jvp(sin(a * b), p.a, 1) AS da, \
                  jvp(sin(a * b), p.b, 1) AS db, \
                  jvp(cos(a * b), p.a, 1) AS ca \
                  FROM p ORDER BY i";
    let (prepared, _) =
        ddx_ad::prepare(&mut DataFusion(ctx.clone()), &[reused], &GenericDialect {})
            .await
            .unwrap();
    assert_eq!(prepared.primals()[0].tangents.len(), 3);
    assert_eq!(
        show(&ctx, reused).await,
        show(
            &ctx,
            "WITH x0 AS (SELECT i, sin(a * b) AS y, jvp(sin(a * b), p.a, 1) AS da FROM p), \
                  x1 AS (SELECT i, jvp(sin(a * b), p.b, 1) AS db FROM p), \
                  x2 AS (SELECT i, jvp(cos(a * b), p.a, 1) AS ca FROM p) \
             SELECT x0.i, x0.y, x0.da, x1.db, x2.ca \
             FROM x0 JOIN x1 ON x0.i = x1.i JOIN x2 ON x0.i = x2.i \
             ORDER BY x0.i"
        )
        .await
    );
}

#[tokio::test]
async fn bare_read_and_join_roots_do_not_shift_tangents() {
    let ctx = SessionContext::new();
    exec(
        &ctx,
        "CREATE TABLE t (i BIGINT, x DOUBLE, y DOUBLE) AS VALUES \
         (0, 1.0, 2.0), (1, 1.0, NULL), (2, NULL, 2.0)",
    )
    .await;
    exec(
        &ctx,
        "CREATE TABLE u (i BIGINT, y DOUBLE) AS VALUES (0, 2.0), (1, NULL), (2, 3.0)",
    )
    .await;

    // Bare ReadRel root: `y` is moved by direction 1, not wanted on `y`, so
    // `dual_plan` clears its tangent after `dual_wanted` returns. `dx` must
    // still read `x`'s tangent (1.0), not `y`'s (5.0).
    let read_sql = "SELECT i, x, y, jvp(x, t.x, 1) AS dx, jvp(x, t.y, 5) AS dx_dy \
                    FROM t ORDER BY i";
    assert_eq!(
        show(&ctx, read_sql).await,
        show(
            &ctx,
            "SELECT i, x, y, \
                    CASE WHEN x IS NULL THEN NULL ELSE 1.0 END AS dx, \
                    CAST(0.0 AS DOUBLE) AS dx_dy \
             FROM t ORDER BY i"
        )
        .await
    );

    // JoinRel root with an unwanted moved column on the joined side.
    let join_sql = "SELECT t.i, t.x, u.y, \
                           jvp(t.x, t.x, 1) AS dx, \
                           jvp(t.x, u.y, 5) AS dx_dy \
                    FROM t JOIN u ON t.i = u.i ORDER BY i";
    assert_eq!(
        show(&ctx, join_sql).await,
        show(
            &ctx,
            "SELECT t.i, t.x, u.y, \
                    CASE WHEN t.x IS NULL THEN NULL ELSE 1.0 END AS dx, \
                    CAST(0.0 AS DOUBLE) AS dx_dy \
             FROM t JOIN u ON t.i = u.i ORDER BY t.i"
        )
        .await
    );

    // SetRel (UNION ALL) root with an unwanted moved column.
    let union_sql = "WITH s AS (SELECT i, x, y FROM t UNION ALL SELECT i + 10 AS i, x, y FROM t) \
                     SELECT i, x, y, jvp(x, t.x, 1) AS dx, jvp(x, t.y, 5) AS dx_dy \
                     FROM s ORDER BY i";
    assert_eq!(
        show(&ctx, union_sql).await,
        show(
            &ctx,
            "WITH s AS (SELECT i, x, y FROM t UNION ALL SELECT i + 10 AS i, x, y FROM t) \
             SELECT i, x, y, \
                    CASE WHEN x IS NULL THEN NULL ELSE 1.0 END AS dx, \
                    CAST(0.0 AS DOUBLE) AS dx_dy \
             FROM s ORDER BY i"
        )
        .await
    );
}

#[tokio::test]
async fn a_refused_jvp_does_not_run_on_the_backend() {
    let mut backend = Recording {
        inner: DataFusion(tables().await),
        made: Vec::new(),
        checks: 0,
    };
    let programs = Programs::new();
    let sql = "SELECT i, jvp(ROW_NUMBER() OVER (ORDER BY val), w.val, 1) AS dr FROM w";
    let err = ddx_ad::rewrite(&mut backend, &programs, &[sql], &GenericDialect {})
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("window function"),
        "unexpected error: {err}"
    );
    assert!(
        backend.made.is_empty(),
        "refused jvp should not materialize steps: {:?}",
        backend.made
    );
    assert_eq!(backend.checks, 0);
}
