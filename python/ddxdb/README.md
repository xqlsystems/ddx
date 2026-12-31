# ddxdb

Calculus in SQL: the derivative of a query with respect to a table's columns,
as JAX takes the derivative of a function, computed by the engine.

```python
from ddxdb import Context

ctx = Context()
ctx.sql("CREATE TABLE w (i BIGINT, val DOUBLE) AS VALUES (0, 1.0), (1, 2.0)")
ctx.sql("""
WITH f AS (SELECT SUM(val * val) AS l FROM w)
SELECT i, val, grad(f, val) AS df_dval FROM w     -- 2·val, row by row
""")
```

In a `SELECT` over a table, `grad(f, val)` is, at each row, the derivative of
the number the CTE `f` computes with respect to that row's `val` (`w.val` when
the `SELECT` reads several tables). The query is ordinary SQL; nothing in it
is labelled for ddx, and the one function ddx gives a meaning to is
`ddx_stop_gradient(x)`, JAX's `lax.stop_gradient`.

A gradient is what an optimizer steps along, so a query scoring anything (a
model's loss, a curve's misfit, an energy) can be optimized in SQL: a step,
`params - lr * grad(f)(params)`, is one expression.

## `jvp` and `vjp` in SQL

Forward mode is `jvp(e, table.column, tangent)`, a column of the `SELECT` that
computes `e`: its tangent at each row along `tangent`, a CTE or table shaped
like `table` (its dims, then the column's tangent), or a number, the same at
every row, as `jax.jvp` returns it beside the value. Along 1, it is the
derivative of an expression row by row: `SELECT x, jvp(sin(x), t.x, 1) AS dx
FROM t` is `cos(x)`. Along a table:

```python
ctx.sql("""
WITH h AS (
  SELECT x.sample, w.out, tanh(SUM(x.val * w.val)) AS val
  FROM x JOIN w ON x.inp = w.inp GROUP BY x.sample, w.out),
dw AS (SELECT inp, out, 0.01 AS val FROM w)
SELECT sample, out, val, jvp(val, w.val, dw) AS val_tangent FROM h
""")
```

One `SELECT`'s `jvp` columns share a tangent, or each is along a number:
`jvp(f, p.a, 1) AS da, jvp(f, p.b, 1) AS db` is a row of `f`'s Jacobian, in
one pass, where each output row depends on one row of `p` (a number moves every
row at once).
Tangents along two tables are two `SELECT`s, and add.
`vjp(f, column, cotangent)` is the reverse: in a `SELECT` over a table, the
pull-back to each row of a cotangent shaped like the CTE `f`'s output. Calls nest: `f`, `e`'s `SELECT`, or a tangent can read
another call, so a `jvp` of a CTE of gradients is a Hessian-vector product, in
SQL.

This is the Python distribution of [`ddx`](https://github.com/xqlsystems/ddx),
a thin wrapper over the `ddx-ad` engine.

## Install

```bash
pip install ddxdb                  # the programs, for any engine
pip install "ddxdb[datafusion]"    # + Context and ddxdb.ad, on DataFusion
pip install "ddxdb[duckdb]"        # + ddxdb.duckdb, on DuckDB
```

## `Context`, for DataFusion

A real `SessionContext` subclass whose `.sql()` runs `grad` first: every
inherited method, property and constructor argument works unchanged. It lives
in `ddxdb.datafusion` (a subclass needs its base class at import time) and is
re-exported as `ddxdb.Context`, imported on first use, so `import ddxdb` needs
no engine.

On a plain `SessionContext`, `ddxdb.ad.sql(ctx, statement)` does the same, and
`ddxdb.ad.sql_all` runs several statements that take `grad` of one loss for
the price of one backward pass.

A training loop runs the same statements on every batch. `ddxdb.ad.prepare`
prepares them once, as `jax.jit` traces a function once:

```python
step = ad.prepare(ctx, [step_w, step_b])
for batch in batches:
    ctx.deregister_table("batch")
    ctx.register_record_batches("batch", [batch])
    w, b = step()                       # what sql_all would return
```

Its first call computes the calls as `sql_all` does. Later calls run the same
plans again, asking DataFusion for no plan of a query, so they skip what a call
of `sql_all` repeats: about a quarter of a small GPT's training step. A table
may change its rows, or be registered again, between calls. A call after a
table's schema, a view or a setting changes prepares the statements again.

## On DuckDB

`ddxdb.duckdb.sql(con, statement)` is the same on a DuckDB connection, and
`ddxdb.ad.sql` accepts one too:

```python
import duckdb
from ddxdb import duckdb as ad

con = duckdb.connect()
con.register("w", arrow_table)          # or a table, a view, a temp table
ad.sql(con, """
WITH loss AS (SELECT SUM(val * val) AS l FROM w)
SELECT i, val - 0.1 * grad(loss, val) AS val FROM w
""")
```

## Programs, and how they compose

`ddxdb.ad.grad`, `vjp` and `jvp` give the programs underneath, and each takes
SQL or a program, and the columns to differentiate with respect to (`wrt`): a
column as `"table.column"`, or a list of them, which one backward pass
differentiates together. They compose: `ad.jvp(ctx, ad.grad(ctx, loss, wrt),
wrt)` gives Hessian-vector products, checked against `jax.jvp(jax.grad(f))`. Both
kinds of program (`BackwardProgram`, `ForwardProgram`) list the tables you
register before they run (`inputs`, as `InputTable`s) and the tables they
leave (`value` and `gradients`, as `OutputTable`s). `ad.run(ctx, program,
inputs)` runs one on its inputs (a cotangent or tangents, as DataFrames or
Arrow tables, in the order of `program.inputs`) and returns what it computed,
`value` and `gradients`, as DataFrames, tangents named `{column}_tangent`;
nothing stays on the context:

```python
hvp = ad.jvp(ctx, ad.grad(ctx, "SELECT SUM(val * val * val) AS l FROM w", "w.val"), "w.val")
out = ad.run(ctx, hvp, [ctx.sql("SELECT i, 1.0 AS val FROM w")])
out.gradients[0]   # i, val (the gradient), val_tangent (H·v)
```

## Other engines

`ddxdb.grad_plan(plan_bytes, wrt)` differentiates the serialized Substrait plan
an engine's producer writes, and `ddxdb.run(backend, program)` runs the result
on any object with four methods, `select_all`, `returns_rows`, `materialize`
and `drop_table` (the `ddxdb.Backend` protocol); `vjp_plan` and `jvp_plan`
are the same for the other two. They are ddx-ad's own Rust, the same code the
Rust adapter runs. Pass `namespace="__ddx_mine_"` to get the
same program from the same plan every time.

`ddxdb.to_sql(plan_bytes, dialect)` writes a plan, its reads bound, as one
SQL query in `"duckdb"` or `"datafusion"`: for a backend that runs a
program's steps as SQL rather than through its engine's Substrait consumer,
as ddxdb's DuckDB backend does. On DataFusion, a backend of one's own can
call `ddxdb.ad.dataframe(ctx, plan_bytes)` on each plan `ddxdb.run` hands
it, to get a DataFrame the way `ddxdb.ad.run` does: as SQL when
its column names would grow too large for the Substrait consumer, and
through the consumer otherwise.

The SQL calls run on another engine too: `ddxdb.rewrite(backend, statements)`
runs the programs the statements' `grad`, `vjp` and `jvp` calls need on a
backend that also has `plan_sql` (SQL to a serialized Substrait plan), and
returns the statements rewritten to read what they computed. Run them on the
engine inside the `with` block; the tables they read are dropped when it ends:

```python
with ddxdb.rewrite(backend, [step_w, step_b]) as rewritten:
    for sql in rewritten.statements:
        engine.sql(sql)
```

In a training loop, pass the same `ddxdb.Programs()` each step
(`ddxdb.rewrite(backend, statements, programs=programs)`), and each program
is built once and run again on later steps. A program is kept under the
backend's `plan_key(sql)`, a text that changes whenever the engine's plan of
the query could (its tables' schemas, its views' definitions), so a backend
without that method gets nothing kept. `ddxdb.ad.sql` and `Context.sql` keep
programs for each context this way on their own. `ddxdb.prepare(backend,
statements)` prepares them instead, as `ddxdb.ad.prepare` does: its `run()`
returns a `Rewritten` like `ddxdb.rewrite`'s.

## What you can write

Inside the loss: `+ - * /`; the chain rule for the trig / inverse-trig / exp /
log / hyperbolic set plus `abs` and `erf`; `power` with a constant base or
exponent; joins, `GROUP BY`, `SUM`, `AVG`, `MAX`, `MIN`, `CASE`, `greatest` and
`least`.

`ddx_stop_gradient(x)` is `x`, held constant by differentiation, as JAX's
`lax.stop_gradient` is. `Context` registers it, and so does `ddxdb.duckdb`, on
the connection it's given, unless that already has one. On a plain
`SessionContext`, call `ddxdb.ad.register_stop_gradient(ctx)`. On DataFusion it
keeps its argument's type. On DuckDB it takes `DOUBLE`, so a forward value
computed through it on a `REAL` column is `DOUBLE`, though the gradient stays
`REAL`.

A loss may call a function you register, such as `erf`, which ddx
differentiates and neither engine defines. On DataFusion, register it with
`ctx.register_udf`. On DuckDB, use `ddxdb.duckdb.create_function(con, name,
function, parameters, return_type, **kwargs)`, which takes
`con.create_function`'s arguments. ddx plans on a connection of its own, so
it can't see a function registered with `con.create_function` alone. For a
cursor to plan with those functions too, make it with `ddxdb.duckdb.cursor(con)`.

```python
import math
from ddxdb import duckdb as ad

ad.create_function(con, "erf", math.erf, ["DOUBLE"], "DOUBLE", side_effects=False)
```

```python
ddxdb.supported_functions()               # ['abs', 'acos', 'asin', ...]
```

The unary functions ddx has a rule for, read from the engine rather than
restated.

## Errors are typed

An unsupported construct is always an error, never a silently wrong number —
this is a numerical-correctness library, and a plausible-looking wrong
derivative is the worst thing it could produce. The kind of failure is a class,
so you can catch the one you can act on. All of them derive from
`ddxdb.DdxError`:

- `UnsupportedExpression`: no rule for something in the query.
- `NotScalar`: `grad` of a query that is not a loss (one row, one column).
- `UnknownColumn`: a column the loss does not read.
- `InvalidColumn`: a column that cannot be differentiated (not a float, or in
  a table whose rows do not have unique dims).

## Development

```bash
pip install maturin pytest
maturin develop --uv
python -m pytest tests/
```

Building compiles `protoc` from source for the `substrait` crate (it needs
`cmake` and a C++ compiler), which takes a few minutes the first time.

## License

Licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), the
same as the rest of [ddx](https://github.com/xqlsystems/ddx).
