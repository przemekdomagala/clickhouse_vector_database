# Queries

`db exec <query> <params...>` runs one query on the data loaded by `db load` (table `vectors`) and prints the
result. Numbering follows the class agreement (old 10, 11, 13, 14, 15, 16 are now 7-12).

Common rules:

- **Exact search, no index.** ClickHouse can search without an index, so, as agreed, every query scans the table
  and computes `cosineDistance` (0..2) for every row. Results match the ground truth exactly (query 1).
- Input vectors come from files with one comma-separated vector per line (`inputs/vector.csv`, `pair.csv`,
  `set.csv`). A trailing comma, `[brackets]`, blank lines and a non-numeric header line are tolerated.
- Output vectors are printed one per line as comma-separated float32 values (shortest exact form), nearest first;
  ties are broken by id. Radius filters are inclusive.
- Exit codes: 0 success, 1 runtime failure (e.g. no table loaded), 2 bad arguments.

| # | Command | Output |
| --- | --- | --- |
| 1 | `db exec 1 test.csv ground_truth.csv` | recall@k against the ground truth, PASS/FAIL |
| 2 | `db exec 2 vector.csv k` | k nearest vectors |
| 3 | `db exec 3 set.csv k` or `k1,k2,...` | per input vector, its k nearest vectors (blocks in input order) |
| 4 | `db exec 4 set.csv k` | k vectors nearest to the set as a whole |
| 5 | `db exec 5 vector.csv r` | all vectors with distance ≤ r |
| 6 | `db exec 6 set.csv r` | line 1: result count per input vector; then the vectors within r of each input vector |
| 7 | `db exec 7 vector.csv r1 r2` | all vectors with r1 ≤ distance ≤ r2 |
| 8 | `db exec 8 set.csv r` | per input vector: `mean,median,stdev,variance` of the distances within r |
| 9 | `db exec 9 pair.csv` | the vector nearest to the midpoint of the two vectors |
| 10 | `db exec 10 begin end` | vectors with id begin..end (inclusive) |
| 11 | `db exec 11 k vector.csv m` | vectors that have the given vector among their k nearest neighbours |
| 12 | `db exec 12 set.csv k` | the input vector with the largest distance to its k-th nearest neighbour |

Throughput in `db test` counts query vectors: query 1 the test vectors, queries with `set.csv` (3, 4, 6, 8, 12)
the vectors in the set, all others 1.

## 1 — ground truth check

Every test vector's exact k nearest neighbours are compared with `ground_truth.csv` (columns `query_id, rank,
neighbor_id, distance`); `k = min(100, neighbours per query)`, the agreed Recall@100. Prints recall@k, the number
of test vectors whose result equals the ground truth, and `PASS` if recall@k ≥ 0.95.

Both files are uploaded with `clickhouse-client` into scratch `Memory` tables before the clock starts (that is
reading the input). The measured part searches `Q1_BATCH` (default 100) test vectors per table scan: each row's
distances to all vectors of the batch are expanded with `ARRAY JOIN`, and `groupArraySorted(k)` keeps the k best per
test vector. Every test vector is its own scalar subquery (see "One scan for many query vectors" below):

```sql
SELECT p.1 AS qi, arrayMap(x -> x.2, groupArraySorted(100)((p.2, id))) AS nn
FROM vectors
ARRAY JOIN [(0, cosineDistance(vector, (SELECT vector FROM q1_test WHERE id = 0))),
            (1, cosineDistance(vector, (SELECT vector FROM q1_test WHERE id = 1))), ...] AS p
GROUP BY qi;
```

## 2, 5, 7, 9 — one query vector

The ids are found by a scan, then only those rows are read again (primary key) to print the vectors:

```sql
SELECT <vector as text> FROM vectors
WHERE id IN (SELECT id FROM vectors ORDER BY cosineDistance(vector, {q}), id LIMIT {k})   -- query 2
ORDER BY cosineDistance(vector, {q}), id;
```

Query 5 uses `WHERE cosineDistance(vector, {q}) <= {r}`, query 7 `BETWEEN {r1} AND {r2}`. Query 9 computes the
midpoint `(a + b) / 2` in float64 and returns its nearest neighbour.

## 3, 6, 8, 12 — per vector of a set, one scan

Each row's distance to every input vector is expanded with `ARRAY JOIN`, so the whole set needs one scan:

```sql
SELECT p.1 AS qi, ... FROM vectors
ARRAY JOIN [(0, cosineDistance(vector, {q0})), (1, cosineDistance(vector, {q1})), ...] AS p
```

**One scan for many query vectors.** Every query vector is a separate constant (a query parameter, or a scalar
subquery in queries 1 and 11). The obvious form, one `Array(Array(Float32))` constant with
`arrayMap((q, i) -> ..., {qs}, ...)`, makes ClickHouse copy the whole array of query vectors for every table row:
on 20,000 cohere rows it was 10x slower for 5 vectors and 45x slower for 100 (query 1: 31 s vs 0.7 s), used up to
3.8 GB and failed in query 11 on the 768-dimensional datasets. A `CROSS JOIN` with a table of query vectors was in
between (3.4 s for 100).

- **3:** `groupArraySorted(max k)((p.2, id))` per input vector, cut to each vector's k.
- **6:** `WHERE p.2 <= {r} ORDER BY qi, p.2, id`; the first output line is the count per input vector
  (results of different input vectors may repeat a vector).
- **8:** `avg`, `quantileExactInclusive(0.5)` (median, the mean of the two middle values for an even count),
  `stddevPop`, `varPop` over `p.2 <= {r}`; `nan` if nothing is within r.
- **12:** `groupArraySorted(k)(p.2)` gives each input vector's k-th neighbour distance; the input vector with
  the largest one is printed as written in the file (the first one on ties).

## 4 — KNN of a set in total

The distance to the set is the distance to its closest member:
`ORDER BY least(cosineDistance(vector, {q0}), cosineDistance(vector, {q1}), ...), id LIMIT {k}`.

## 10 — range of vectors

`WHERE id BETWEEN {begin} AND {end} ORDER BY id`; ids are the `id` column of `train.csv` (0-based row
position), both ends inclusive, so `10 100 109` prints 10 vectors.

## 11 — reverse KNN

`11 <k> <vector.csv> <m>`: the candidates are the m vectors nearest to the given vector q. A candidate x is
returned if `distance(x, q) <= distance(x, k-th nearest neighbour of x in the table, x excluded)`, i.e. q would
enter x's k-NN list. One scan finds the candidates, a second computes all m k-NN lists at once (as in query 3,
each candidate a scalar subquery, excluding the candidate itself). Results are sorted by distance to q.

The meaning of m (number of candidates) is our reading of the shared test plan (`11 100 inputs/vector.csv 200`,
described as k = 100, m = 200); it is to be confirmed with the group that wrote the plan.
