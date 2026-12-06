# Goals

`db <goal> <params...>`, dataset from `DATASET` (default `cohere-small-100k`), table `<dataset with _>`.
Exit codes: 0 success, 1 runtime failure, 2 bad arguments or unknown goal.

The goals are being redefined after the last class. Goals 1, 2 and 7 (and the stubs for 3-6) were removed; only the
goal 8 benchmark is kept. New goals go here and into `GOALS` in `scripts/db.py`.

Parameter checks: `k` in 1..min(100, true neighbors), `n_queries` in 1..number of test queries.

## Goal 8 — `db 8 <n_queries> <k>`

The benchmark query. The first `n` test vectors and their ground truth (`rank < k`) are read from `/data`
through ClickHouse `file()`, outside the timed part. Per search setting:

1. 200 warm-up queries (not measured).
2. The first `n` queries, 3 times; each query is timed by the client around the whole HTTP call, and ClickHouse's
   `elapsed_ns` is recorded as the database-side time.
3. recall@k = overlap of returned ids with the true neighbors / k, averaged over the queries.

```sql
SELECT id FROM t ORDER BY cosineDistance(vector, {q:Array(Float32)}) LIMIT <k>
SETTINGS hnsw_candidate_list_size_for_search = <ef>;   -- or use_skip_indexes = 0 for exact
```

One row per setting is appended to `results/search.csv`. Measured with n = 1000 and k = 10 and 100.
