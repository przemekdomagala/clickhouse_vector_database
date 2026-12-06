# Queries

`db <query> <params...>`, dataset from `DATASET` (default `cohere-small-100k`), table `<dataset with _>`.
Query numbers follow the course's query list; 8 (cluster KNN) is parked, 9 and 12 are not defined yet.

Common rules:

- A vector is given by the id of a stored training vector; a set is a comma-separated list of ids (`1000,2000,3`).
  Duplicates in a set are ignored.
- The query vectors are never returned as results.
- Distances are cosine distances (0..2); radius filters are inclusive.
- Output is plain text, one result per line, numbers with 9 significant digits. Queries 5, 6, 7 and 10 print
  `results: <n>` to stderr at the end.
- Exit codes: 0 success, 1 runtime failure (e.g. id not in the table), 2 bad arguments or unknown query.

| Query | Command | Search | Output per line |
| --- | --- | --- | --- |
| 1 | `db 1 <n_queries> <k>` | HNSW index | one line per setting: recall@k and latency |
| 2 | `db 2 <id> <k>` | HNSW index (`EF`) | `neighbor_id distance` |
| 3 | `db 3 <ids> <k>` | HNSW index (`EF`), `PARALLEL` lookups | `query_id neighbor_id distance` |
| 4 | `db 4 <ids> <k>` | HNSW index (`EF`), `PARALLEL` lookups | `neighbor_id distance closest_member` |
| 5 | `db 5 <id> <r>` | exact | `id distance` |
| 6 | `db 6 <ids> <r>` | exact | `id distance closest_member` |
| 7 | `db 7 <id_a> <id_b> <r>` | exact | `id distance_to_segment position` |
| 10 | `db 10 <id> <r1> <r3>` | exact | `id distance` |
| 11 | `db 11 <ids> <r>` | exact | statistics table, then histogram table |

Options (environment): `EF=<n>` sets `hnsw_candidate_list_size_for_search` for queries 2-4 and `EF=exact` turns
the index off (default: the server default, 256); `PARALLEL=<n>` is the number of lookups run at once in queries
3-4 (default 4, 1 = one after another).

## Query 1 — ground truth check, `db 1 <n_queries> <k>`

The first `n` test vectors are searched through the HNSW index and compared with `ground_truth.csv` as recall@k
(no pass/fail threshold). `n` can be the whole test set (10,000 for nytimes and glove, 1,000 for cohere and
ccnews); `k` is at most the number of true neighbors (1000 or 100).

The test vectors and their ground truth (`rank < k`) are read from `/data` through ClickHouse `file()`, outside
the timed part. Per search setting:

1. 200 warm-up queries (not measured).
2. The first `n` queries, 3 times; each query is timed by the client around the whole HTTP call, and ClickHouse's
   `elapsed_ns` is recorded as the database-side time.
3. recall@k = overlap of returned ids with the true neighbors / k, averaged over the queries.

```sql
SELECT id FROM t ORDER BY cosineDistance(vector, {q:Array(Float32)}) LIMIT <k>
SETTINGS hnsw_candidate_list_size_for_search = <ef>;   -- or use_skip_indexes = 0 for exact
```

One row per setting is appended to `results/search.csv`. Options: `SETTINGS` (comma list of ef_search values
and/or `exact`, default `16,64,256`), `REPEATS` (default 3), `WARMUP` (default 200). Measured with n = 1000 and
k = 10 and 100.

## Query 2 — KNN of one vector, `db 2 <id> <k>`

The vector is read by id, then sent as a query parameter (the index needs a constant reference vector). One more
row than `k` is fetched and the query id dropped. `k` is 1..rows-1; above `max_limit_for_vector_search_queries`
(1000) ClickHouse searches without the index.

```sql
SELECT vector FROM t WHERE id = <id>;
SELECT id, cosineDistance(vector, {q:Array(Float32)}) AS distance FROM t
ORDER BY cosineDistance(vector, {q:Array(Float32)}) LIMIT <k + 1>;
```

## Query 3 — KNN of each vector in a set, `db 3 <ids> <k>`

Query 2 for every id: one HNSW lookup per vector, `PARALLEL` at a time, each on its own connection (the index
cannot serve a join of many reference vectors). Each vector excludes only its own id. One block per vector, in
the order the ids were given.

## Query 4 — KNN of a set in total, `db 4 <ids> <k>`

The k vectors nearest to the set, where the distance to the set is the distance to its closest member. All
members are excluded. Each member's `k + |set|` nearest neighbours are fetched (as in query 3), merged, each
neighbour keeps its smallest distance, and the best `k` are printed with the member they are closest to.

This is exact with exact search: any of the k best non-members is preceded, in its closest member's list, only by
better non-members (fewer than k) and members (at most |set|). With the index it inherits the index's recall.

## Query 5 — sphere around a vector, `db 5 <id> <r>`

All vectors with distance ≤ r, no cap, nearest first. A distance filter cannot use the HNSW index, so this is an
exact scan.

```sql
SELECT id, cosineDistance(vector, {q:Array(Float32)}) AS d FROM t
WHERE d <= {r:Float64} AND id != <id> ORDER BY d, id;
```

## Query 6 — sphere around a set, `db 6 <ids> <r>`

The union: every vector within r of any member, listed once with its distance to the closest member. All members
are excluded. One scan computes the distance to every member:

```sql
WITH {qs:Array(Array(Float32))} AS qs, {mids:Array(UInt64)} AS mids,
     arrayMap(q -> cosineDistance(vector, q), qs) AS ds
SELECT id, arrayMin(ds) AS d, mids[indexOf(ds, d)] AS closest FROM t
WHERE d <= {r:Float64} AND NOT has(mids, id) ORDER BY d, id;
```

## Query 7 — tunnel between two vectors, `db 7 <id_a> <id_b> <r>`

Proposal pending approval at the class. The tunnel is a capsule: every vector whose Euclidean distance to the
segment from a to b is at most r, with all vectors normalized (then squared Euclidean distance = 2 × cosine
distance, so r is in 0..2). For a vector x:

```
t = clamp((x - a)·(b - a) / |b - a|², 0, 1)       position along the tunnel, 0 at a, 1 at b
d = |x - (a + t (b - a))|                         distance to the segment
```

a and b are normalized in the client; x is normalized inside the query by expanding `d` into dot products, so the
table is scanned once. Both endpoints are excluded; results are sorted by position `t`.

```sql
WITH {a:Array(Float64)} AS a, {u:Array(Float64)} AS u,           -- u = b - a
     {au:Float64} AS au, {seg2:Float64} AS seg2,                 -- au = a·u, seg2 = |u|²
     L2Norm(vector) AS nx,
     dotProduct(vector, a) / nx AS xa,
     dotProduct(vector, u) / nx AS xu,
     greatest(0., least(1., (xu - au) / seg2)) AS t,
     sqrt(greatest(0., 2 - 2 * (xa + t * xu) + 2 * t * au + t * t * seg2)) AS dist
SELECT id, dist, t FROM t
WHERE dist <= {r:Float64} AND id NOT IN (<id_a>, <id_b>) ORDER BY t, id;
```

## Query 10 — donut, `db 10 <id> <r1> <r3>`

All vectors with r1 ≤ distance ≤ r3, both inclusive: r1 is the inner radius, r3 the outer radius (inner part plus
ring). r1 > r3 is rejected. Same scan as query 5 with a lower bound.

## Query 11 — batch analytics, `db 11 <ids> <r>`

For each vector, the distances to all vectors within r (own id excluded, other query vectors kept), summarized
as count, mean, median, population standard deviation, population variance and the quartiles q1, q3
(`quantilesExact`). A vector with nothing in range has count 0 and `nan` statistics. One scan for all vectors:

```sql
SELECT qid, count(), avg(d), stddevPop(d), varPop(d), quantilesExact(0.25, 0.5, 0.75)(d),
       sumMap([least(bins - 1, toUInt32(floor(d / r * bins)))], [toUInt64(1)])
FROM (SELECT id, p.1 AS qid, p.2 AS d FROM t
      ARRAY JOIN arrayZip({mids:Array(UInt64)}, arrayMap(q -> cosineDistance(vector, q), {qs:...})) AS p)
WHERE d <= r AND id != qid GROUP BY qid;
```

Whether the distribution should be quartiles or a histogram is still open, so both are printed: the statistics
table (`query_id count mean median stddev variance q1 q3`), then a histogram of `HIST_BINS` equal bins over 0..r
(`query_id bin_from bin_to count`, default 10 bins). `DISTRIBUTION=quartiles|histogram|both` selects the tables.
