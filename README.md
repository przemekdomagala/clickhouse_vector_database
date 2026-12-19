# clickhouse_vector_database - group12

Vector search on **ClickHouse** with the common course CLI (`db load / exec / clean / test`), run through
**Podman**.

| Component | Version (pinned) |
| --- | --- |
| ClickHouse | `docker.io/clickhouse/clickhouse-server:26.10.9.12` |
| Python | 3.10 (Ubuntu 22.04 package in the image) |
| Libraries | `clickhouse-connect==1.13.0`, `psutil==7.2.2` (`requirements.txt`) |
| Runtime | Podman (rootless); Docker works with `DB_ENGINE=docker` |

## Usage

```bash
cd ~/clickhouse_vector_database
./db load cohere
./db exec 2 ~/ADB/cohere-small-100k/inputs/vector.csv 10
./db clean
./db test cohere
```

or, after `alias db="$HOME/clickhouse_vector_database/db"`, the same with `db` from any folder.

| Command | What it does |
| --- | --- |
| `db load <dataset>` | creates table `vectors` (the same name for every dataset) and fills it with `~/ADB/<dataset>/train.csv` |
| `db exec <query> <params...>` | runs query 1-12 on the loaded data and prints the result ([`docs/queries.md`](docs/queries.md)) |
| `db clean` | empties and drops the table |
| `db test <dataset>` | measured cycle: load, every line of `~/ADB/<dataset>/test_plan.txt` (output not printed), clean |

Datasets: `cohere`, `nytimes`, `glove`, `ccnews` (folders `cohere-small-100k`, `nytimes-256-angular`,
`glove-200-angular`, `ccnews-nomic-768-normalized`). Exit codes: 0 success, 1 runtime failure, 2 bad arguments.

Helpers: `db build` (rebuild the image), `db start` / `db stop` (database container; `stop` keeps the data
volume), `db sql` (interactive `clickhouse-client`), `db download <dataset|all>` (off the server only: fetch
`train/test/ground_truth.csv` from Hugging Face into `$ADB_DIR`).

The first command builds the image (`docker.io` pull, `apt`, `pip`) and starts the database container
`group12-db`; later commands reuse it. `scripts/` and `sql/` are mounted into the client, so code changes need no
rebuild.

## Files on the server

```
~/ADB/<dataset>/
├── train.csv           id, vector ("[...]"), with header - loaded by db load
├── test.csv            id, vector - query 1
├── ground_truth.csv    query_id, rank, neighbor_id, distance - query 1
├── test_plan.txt       one `db exec` line per line, paths relative to this folder, # comments
└── inputs/             vector.csv (1 vector), pair.csv (2), set.csv (5): one comma-separated vector per line
```

These files are shared by all groups and are mounted read-only. `ADB_DIR` overrides `~/ADB`.

## Search: no index

Following the class agreement (no index if the technology can search without one, which ClickHouse can), the
table has no vector index and every query is an exact scan with `cosineDistance`. Query 1 therefore matches the
ground truth exactly (recall@100 = 1.0 up to ties).

## Deployment

Two containers from one image:

- **db** (`group12-db`): ClickHouse server. Database in the named volume `group12-db-data` (`/db`); `~/ADB`
  mounted read-only at `/adb`, so ClickHouse reads `train.csv` itself (`file('adb/...')`, parallel parsing).
  The server runs as root inside the container (`CLICKHOUSE_RUN_AS_ROOT=1`), which in rootless Podman is the
  invoking user, so it can read everything that user can.
- **client** (one per command, `--rm`): the Python CLI. It shares the db container's network (`localhost:8123`),
  PID namespace and the host cgroup namespace, so it can read the database container's CPU and memory counters.
  Every argument that names an existing file is made absolute and its folder mounted read-only at the same path,
  so relative paths work.

Limits (environment variables or `.env`, see [`.env.example`](.env.example)):

| Variable | Default |
| --- | --- |
| `DB_CPUSET` / `DB_MEM` | `0-3` / `12g` |
| `CLIENT_CPUSET` / `CLIENT_MEM` | `4` / `2g` |

Swap is off (`--memory-swap` equals `--memory`). With fewer than 5 CPUs the database gets all but the last CPU
and the client the last one. If rootless Podman has no `cpuset` cgroup controller delegated (`podman info`
→ `CgroupControllers`), `./db` warns and limits CPU with `--cpus=<number of cores>` instead of pinning cores;
without the `memory` controller there is no memory limit. `nofile` is 262144 or the user's hard limit if lower.

## `db test` measures

Per step (load, each plan line, clean), written to `results/test_<dataset>_<UTC time>Z.csv` and summarized on the
terminal (printing is not measured):

| Column | Meaning |
| --- | --- |
| `time_ms` | client clock around the step only; input files are read (and query 1's files uploaded) before the clock starts |
| `cpu_ms` | CPU time of the database container during the step, all cores (cgroup `cpu.stat` `usage_usec`) |
| `cores_used` | `cpu_ms / time_ms` |
| `ram_peak_mb` | peak of the container's `memory.current - inactive_file` (private memory plus active page cache), sampled every 5 ms |
| `throughput_per_s` | query vectors per second (query 1: test vectors, `set.csv` queries: 5, others: 1); load: rows per second |

`metrics_source` is `cgroup` normally, `psutil` (ClickHouse process CPU time and RSS) if the cgroup files cannot
be read. The load step includes `CREATE TABLE`, the insert and `OPTIMIZE TABLE FINAL` (one part, so no
background merge runs during the queries).

## Local testing

```bash
python3 scripts/make_fake_dataset.py ~/ADB          # 3000 x 32 random vectors as ~/ADB/cohere-small-100k
./db test cohere
```

Tested in rootless Podman 5.4 on WSL2 (Debian 13, no `cpuset` controller, so the `--cpus` fallback): all queries
match a brute-force Python reference on the fake dataset, and `db test` passes on shortened copies of the four
real datasets (first 20,000 train rows, 100 test rows, recomputed ground truth; recall@100 = 1.0 on all four).
Not yet run on the course server (Xeon E5-2609 v2: no AVX2, 4 cores per socket).

`db start` creates the database container with the current `ADB_DIR` mounted; if `ADB_DIR` changes later,
`./db` recreates the container (the data volume is kept, the table must be loaded again).

Earlier work (HNSW index, old goals and meeting notes) is in [`archive/`](archive/) and the git history.
