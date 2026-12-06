# clickhouse_vector_database - group12

Vector search benchmark on **ClickHouse**, following the *Common Baseline for the Vector Database Project*.

| Component | Version (pinned) |
| --- | --- |
| ClickHouse | `clickhouse/clickhouse-server:26.10.9.12` |
| Python | 3.10 (Ubuntu 22.04 package in the image) |
| Libraries | `clickhouse-connect==1.13.0`, `psutil==7.2.2` (`requirements.txt`) |
| Runtime | Docker (Compose v2) or Podman with the same flags |

## Run

```bash
docker compose build
docker compose up -d db
docker compose run --rm populate                  # DATASET=cohere-small-100k by default
docker compose run --rm benchmark db 2 1000 10
```

Pick the dataset with `DATASET`, e.g. `DATASET=glove-200-angular docker compose run --rm benchmark db 2 1000 10`.
Every step runs without prompts and returns a non-zero exit code on failure.

Off the course server, fetch the files first (prints size and sha256 of every file):

```bash
docker compose run --rm download                                         # $DATASET
docker compose run --rm download python3 /app/scripts/download.py all    # the four available datasets
```

Everything for all four datasets (populate, query 1 benchmark at k = 10 and 100):

```bash
scripts/run_all.sh
```

## Datasets

Source: <https://huggingface.co/datasets/zuzaj/ADB>, files `train.csv`, `test.csv`, `ground_truth.csv` used unchanged.
Distance is cosine for all of them. Only train vectors are loaded; queries and ground truth are read from `/data` at
benchmark time.

| Dataset | Rows × dim | Test queries | True neighbors | Table |
| --- | --- | --- | --- | --- |
| `cohere-small-100k` | 100,000 × 768 | 1,000 | 1000 | `cohere_small_100k` |
| `nytimes-256-angular` | 290,000 × 256 | 10,000 | 1000 | `nytimes_256_angular` |
| `glove-200-angular` | 1,183,514 × 200 | 10,000 | 100 | `glove_200_angular` |
| `ccnews-nomic-768-normalized` | 495,328 × 768 | 1,000 | 100 | `ccnews_nomic_768_normalized` |

`uform-wiki-1m` is skipped, as the baseline suggests: its ground truth has only 10 neighbors per query.
`pubmed-arxiv` is dropped: it was removed from the Hugging Face repo on 2026-12-06.

## Deployment

Two containers, as in section 2 of the baseline:

- **db** - ClickHouse server. Mounts `/data` read-only (all dataset files) and keeps the database in `/db`
  (named volume `db_data`). ClickHouse reads the dataset CSVs itself through `file('data/...')`.
- **client** - the `populate` and `benchmark` services (same image, Python scripts). They talk to ClickHouse over
  HTTP (port 8123), write CSVs to `/results`, and share the db container's PID namespace so the database's RSS can
  be sampled with `psutil`.

Resource limits come from environment variables. The defaults in `compose.yaml` are the proposed server limits:

| Variable | Server default | Local `.env.example` |
| --- | --- | --- |
| `DB_CPUSET` / `DB_MEM` | `0-3` / `12g` | `0-3` / `5g` |
| `CLIENT_CPUSET` / `CLIENT_MEM` | `4` / `2g` | `4` / `1g` |

Swap is off for both containers (`memswap_limit` equals `mem_limit`). For a small machine: `cp .env.example .env`.
On the server, do not create `.env`. Set `DATA_DIR` if the dataset files are not in `./data`.

## Database design

One MergeTree table per dataset, DDL in [`sql/ddl.sql`](sql/ddl.sql) in two marked parts:

1. **Schema** (before loading): `id UInt64` (0-based row position), `vector Array(Float32)` with a
   `length(vector) = d` constraint.
2. **Index** (after loading): `vector_similarity('hnsw', 'cosineDistance', d, 'f32', 32, 128)` - HNSW with f32
   vectors, M = 32, ef_construction = 128, granularity large enough for one index per part.

## Populate

`scripts/populate.py`, in the baseline order:

1. Schema: drop and recreate the table.
2. Load: `INSERT ... SELECT FROM file('train.csv')` with insert blocks of 50,000 rows, then `OPTIMIZE ... FINAL`
   to one part. Timed as `ingest_s`.
3. Index: add and materialize the HNSW index. Timed separately as `index_s`.
4. Checks: row count, dimension, and 10 random ids compared exactly with `train.csv`.

Peak RSS of the ClickHouse server is sampled every 100 ms during load and index build.

## Queries CLI

`db <query> <params...>`, query numbers as in the course's query list. Details, decisions and the SQL behind each
query in [`docs/queries.md`](docs/queries.md). Vectors are given by id; `<ids>` is a comma-separated list.

| Query | Command | What it returns |
| --- | --- | --- |
| 1 | `db 1 <n_queries> <k>` | ground truth check: recall@k and latency of the first n test queries via the index |
| 2 | `db 2 <id> <k>` | k nearest neighbours of a vector |
| 3 | `db 3 <ids> <k>` | k nearest neighbours of each vector in the set |
| 4 | `db 4 <ids> <k>` | k nearest neighbours of the set in total (nearest to any member) |
| 5 | `db 5 <id> <r>` | all vectors within cosine distance r |
| 6 | `db 6 <ids> <r>` | all vectors within r of any vector in the set |
| 7 | `db 7 <id_a> <id_b> <r>` | tunnel: vectors within r of the segment between a and b (proposal) |
| 10 | `db 10 <id> <r1> <r3>` | donut: vectors with r1 ≤ distance ≤ r3 |
| 11 | `db 11 <ids> <r>` | distance statistics (mean, median, stddev, variance, quartiles, histogram) per vector |

Queries 8 (cluster KNN), 9 and 12 are parked or not defined yet. The meeting notes for the old goals are in
[`archive/q&a.md`](archive/q&a.md).

## Results

`results/build.csv` and `results/search.csv` use the baseline columns (section 7). Latency `p50/p95/p99_ms` is
measured by the client around the whole call; `db_p*_ms` is ClickHouse's own elapsed time for the query
(`elapsed_ns` from the `X-ClickHouse-Summary` response header). The numbers committed now come from a
machine with an AMD Ryzen 7 7840HS (native Linux, 4 db cores / 8 GB), not from the course server.

Query 1 protocol: 200 warm-up queries, then the first `n` test queries 3 times per setting. Settings are
`hnsw_candidate_list_size_for_search` (ef_search) values, default `16,64,256`; `exact` runs a brute-force scan.
Override with `SETTINGS`, `REPEATS` and `WARMUP`, e.g. `SETTINGS=64,256,exact`.

## ClickHouse limitations

- The vector index works at granule level: it selects granules, then ClickHouse computes exact distances inside
  them. Recall and latency therefore also depend on `index_granularity`.
- One HNSW index per data part. Merges rebuild it, so the table is merged to one part before the index is built.
- `hnsw_candidate_list_size_for_search` below `k` appears to behave like `k`: on cohere, k = 100 gives the same
  recall at ef 16 and 64, so k = 100 sweeps need ef values above 100.
- Index build is CPU-heavy (M = 32): on 4 cores it took 42 s (cohere), 140 s (nytimes), 234 s (ccnews)
  and 586 s (glove).
- With M = 32 / ef_construction = 128, ef_search up to 256 does not reach recall@10 = 0.95 on nytimes (0.93) and
  glove (0.87); those need larger ef_search or M (M5 tuning).
- The whole index must be in memory to search. The vector index cache defaults to 5 GB, which matters with a
  12 GB container on the larger datasets.
