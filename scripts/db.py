#!/usr/bin/env python3
"""db <query> <params...> -- the queries CLI (query numbers follow the course's query list).

The dataset is selected with the DATASET environment variable (default cohere-small-100k).
Vectors are given by the id of a stored training vector; a list of ids is comma-separated (1000,2000,3000).
The query vectors themselves are never returned as results.
Details and the SQL behind each query: docs/queries.md.
"""
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import (DATASETS, GROUP, SEARCH_COLUMNS, SYSTEM, Monitor, UsageError, append_csv, client,
                    dataset_name, file_source, percentile, table_name)

USAGE = """usage: db <query> <params...>
  db 1  <n_queries> <k>         ground truth check: first n test queries via the index, recall@k and latency
  db 2  <id> <k>                k nearest neighbours of a vector
  db 3  <ids> <k>               k nearest neighbours of each vector in the set
  db 4  <ids> <k>               k nearest neighbours of the set in total (nearest to any member)
  db 5  <id> <r>                all vectors within cosine distance r (inclusive)
  db 6  <ids> <r>               all vectors within r of any vector in the set
  db 7  <id_a> <id_b> <r>       tunnel: vectors within r of the segment a-b (normalized vectors)
  db 10 <id> <r1> <r3>          donut: vectors with r1 <= distance <= r3
  db 11 <ids> <r>               distance statistics of the vectors within r, per vector
  queries 8, 9, 12 are parked / not defined yet
options (environment):
  DATASET=<name>                dataset (default cohere-small-100k)
  EF=<n>|exact                  queries 2-4: ef_search of the HNSW index, or exact search (default: server default)
  PARALLEL=<n>                  queries 3-4: searches run at once (default 4, 1 = one after another)
  DISTRIBUTION=quartiles|histogram|both, HIST_BINS=<n>   query 11 (default both, 10 bins over 0..r)
  SETTINGS, REPEATS, WARMUP     query 1 (default 16,64,256 / 3 / 200)"""

KNN_SQL = """SELECT id, cosineDistance(vector, {{q:Array(Float32)}}) AS distance FROM {table}
ORDER BY cosineDistance(vector, {{q:Array(Float32)}}) LIMIT {limit}"""
IDS_SQL = "SELECT id FROM {table} ORDER BY cosineDistance(vector, {{q:Array(Float32)}}) LIMIT {limit}"


# ---------- argument parsing ----------

def parse_int(value, name, lo, hi):
    try:
        n = int(value)
    except ValueError:
        raise UsageError(f"<{name}> must be an integer, got {value!r}")
    if not lo <= n <= hi:
        raise UsageError(f"<{name}> must be in {lo}..{hi}, got {n}")
    return n


def parse_float(value, name, lo, hi):
    try:
        x = float(value)
    except ValueError:
        raise UsageError(f"<{name}> must be a number, got {value!r}")
    if not (lo <= x <= hi):
        raise UsageError(f"<{name}> must be in {lo}..{hi}, got {value}")
    return x


def parse_id(value, meta, name="id"):
    return parse_int(value, name, 0, meta["rows"] - 1)


def parse_ids(value, meta):
    ids = []
    for token in value.split(","):
        vid = parse_id(token.strip(), meta, "ids entry")
        if vid not in ids:
            ids.append(vid)
    if not ids:
        raise UsageError("<ids> must list at least one id")
    return ids


def parse_radius(value, name="r"):
    return parse_float(value, name, 0.0, 2.0)  # cosine distance is in 0..2


def expect(args, n, usage):
    if len(args) != n:
        raise UsageError(usage)


def ef_settings():
    raw = os.environ.get("EF", "").strip()
    if not raw:
        return {}
    if raw == "exact":
        return {"use_skip_indexes": 0}
    return {"hnsw_candidate_list_size_for_search": parse_int(raw, "EF", 1, 100_000)}


def parallelism():
    return parse_int(os.environ.get("PARALLEL") or "4", "PARALLEL", 1, 64)


# ---------- helpers ----------

def stored_vectors(c, table, ids):
    rows = dict(c.query(f"SELECT id, vector FROM {table} WHERE id IN ({','.join(map(str, ids))})").result_rows)
    missing = [i for i in ids if i not in rows]
    if missing:
        raise RuntimeError(f"ids not found in {table}: {missing}")
    return [rows[i] for i in ids]


_local = threading.local()


def thread_client():
    if not hasattr(_local, "client"):
        _local.client = client()
    return _local.client


def knn(c, table, q, limit, settings):
    return c.query(KNN_SQL.format(table=table, limit=limit), parameters={"q": q}, settings=settings).result_rows


def knn_many(table, vectors, limit, settings):
    """One HNSW lookup per vector (the index needs one constant reference vector), PARALLEL at a time."""
    with ThreadPoolExecutor(max_workers=parallelism()) as pool:
        return list(pool.map(lambda q: knn(thread_client(), table, q, limit, settings), vectors))


def fmt(x):
    return f"{x:.9g}"


# ---------- queries ----------

def query_1(c, table, meta, args):
    """Ground truth check: the first n test queries through the index, recall@k against ground_truth.csv."""
    expect(args, 2, "db 1 <n_queries> <k>")
    dataset = dataset_name()
    n = parse_int(args[0], "n_queries", 1, meta["queries"])
    k = parse_int(args[1], "k", 1, meta["neighbors"])
    repeats = parse_int(os.environ.get("REPEATS") or "3", "REPEATS", 1, 100)
    warmup = parse_int(os.environ.get("WARMUP") or "200", "WARMUP", 0, meta["queries"])
    settings = []
    raw = os.environ.get("SETTINGS", "").strip()
    for token in (raw.split(",") if raw else ["16", "64", "256"]):
        token = token.strip()
        if token == "exact":
            settings.append(("exact", "", {"use_skip_indexes": 0}))
        else:
            ef = parse_int(token, "SETTINGS entry", 1, 100_000)
            settings.append(("hnsw_candidate_list_size_for_search", ef, {"hnsw_candidate_list_size_for_search": ef}))

    queries = c.query(f"""SELECT vector FROM {file_source(dataset, 'test.csv', 'id UInt64, vector Array(Float32)')}
                          WHERE id < {max(n, warmup)} ORDER BY id""").result_rows
    queries = [r[0] for r in queries]
    truth = c.query(f"""SELECT query_id, groupArray(neighbor_id) FROM (
            SELECT query_id, neighbor_id FROM {file_source(dataset, 'ground_truth.csv',
                'query_id UInt64, rank UInt32, neighbor_id UInt64, distance Float32')}
            WHERE query_id < {n} AND rank < {k} ORDER BY query_id, rank)
        GROUP BY query_id ORDER BY query_id""").result_rows
    truth = [set(ids) for _, ids in truth]
    if len(queries) < n or len(truth) != n:
        raise RuntimeError(f"expected {n} test queries and ground-truth rows, got {len(queries)} / {len(truth)}")

    version = c.command("SELECT version()")
    sql = IDS_SQL.format(table=table, limit=k)
    for name, value, ch_settings in settings:
        with Monitor() as mon:
            for q in queries[:warmup]:
                c.query(sql, parameters={"q": q}, settings=ch_settings)
            e2e, db_side, hits = [], [], 0
            for _ in range(repeats):
                hits = 0
                for i in range(n):
                    t = time.perf_counter()
                    r = c.query(sql, parameters={"q": queries[i]}, settings=ch_settings)
                    e2e.append((time.perf_counter() - t) * 1000)
                    db_side.append(int(r.summary.get("elapsed_ns", 0)) / 1e6)
                    hits += len(truth[i].intersection(row[0] for row in r.result_rows))
        recall = hits / (n * k)
        row = dict(group=GROUP, system=SYSTEM, version=version, dataset=dataset, k=k, setting_name=name,
                   setting_value=value, recall=round(recall, 4),
                   **{f"p{p}_ms": round(percentile(e2e, p), 3) for p in (50, 95, 99)},
                   **{f"db_p{p}_ms": round(percentile(db_side, p), 3) for p in (50, 95, 99)})
        append_csv("search.csv", SEARCH_COLUMNS, row)
        label = f"{name}={value}" if value != "" else name
        print(f"{label} recall@{k}={recall:.4f} p50={row['p50_ms']}ms p95={row['p95_ms']}ms "
              f"p99={row['p99_ms']}ms db_p50={row['db_p50_ms']}ms db_p95={row['db_p95_ms']}ms "
              f"db_p99={row['db_p99_ms']}ms queries={n * repeats} peak_mem_mb={mon.peak_mb}")


def query_2(c, table, meta, args):
    """k nearest neighbours of one vector; output: neighbor_id distance."""
    expect(args, 2, "db 2 <id> <k>")
    vid = parse_id(args[0], meta)
    k = parse_int(args[1], "k", 1, meta["rows"] - 1)
    q = stored_vectors(c, table, [vid])[0]
    rows = [(i, d) for i, d in knn(c, table, q, k + 1, ef_settings()) if i != vid][:k]
    for i, d in rows:
        print(i, fmt(d))


def query_3(c, table, meta, args):
    """k nearest neighbours of each vector; output: query_id neighbor_id distance, one block per vector."""
    expect(args, 2, "db 3 <ids> <k>")
    ids = parse_ids(args[0], meta)
    k = parse_int(args[1], "k", 1, meta["rows"] - 1)
    results = knn_many(table, stored_vectors(c, table, ids), k + 1, ef_settings())
    for vid, rows in zip(ids, results):
        for i, d in [(i, d) for i, d in rows if i != vid][:k]:
            print(vid, i, fmt(d))


def query_4(c, table, meta, args):
    """k nearest neighbours of the set in total: distance to the set = distance to its closest member.

    Each member's k + |set| nearest are enough: any of the k best non-members is preceded, in its closest
    member's list, only by better non-members (< k) and members (<= |set|). Output: neighbor_id distance member.
    """
    expect(args, 2, "db 4 <ids> <k>")
    ids = parse_ids(args[0], meta)
    k = parse_int(args[1], "k", 1, meta["rows"] - len(ids))
    results = knn_many(table, stored_vectors(c, table, ids), k + len(ids), ef_settings())
    members, best = set(ids), {}
    for vid, rows in zip(ids, results):
        for i, d in rows:
            if i not in members and (i not in best or d < best[i][0]):
                best[i] = (d, vid)
    for i, (d, vid) in sorted(best.items(), key=lambda e: (e[1][0], e[0]))[:k]:
        print(i, fmt(d), vid)


def print_with_count(rows):
    for row in rows:
        print(*[fmt(x) if isinstance(x, float) else x for x in row])
    print(f"results: {len(rows)}", file=sys.stderr)


def query_5(c, table, meta, args):
    """All vectors within r (inclusive), exact; output: id distance, nearest first."""
    expect(args, 2, "db 5 <id> <r>")
    vid, r = parse_id(args[0], meta), parse_radius(args[1])
    q = stored_vectors(c, table, [vid])[0]
    rows = c.query(f"""SELECT id, cosineDistance(vector, {{q:Array(Float32)}}) AS d FROM {table}
                       WHERE d <= {{r:Float64}} AND id != {vid} ORDER BY d, id""",
                   parameters={"q": q, "r": r}).result_rows
    print_with_count(rows)


def query_6(c, table, meta, args):
    """All vectors within r of any member (union), exact, one scan; output: id distance closest_member."""
    expect(args, 2, "db 6 <ids> <r>")
    ids, r = parse_ids(args[0], meta), parse_radius(args[1])
    qs = stored_vectors(c, table, ids)
    rows = c.query(f"""WITH {{qs:Array(Array(Float32))}} AS qs, {{mids:Array(UInt64)}} AS mids,
                            arrayMap(q -> cosineDistance(vector, q), qs) AS ds
                       SELECT id, arrayMin(ds) AS d, mids[indexOf(ds, d)] AS closest FROM {table}
                       WHERE d <= {{r:Float64}} AND NOT has(mids, id) ORDER BY d, id""",
                   parameters={"qs": qs, "mids": ids, "r": r}).result_rows
    print_with_count(rows)


def normalized(v):
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        raise RuntimeError("cannot normalize a zero vector")
    return [x / n for x in v]


def query_7(c, table, meta, args):
    """Tunnel (capsule): vectors within Euclidean distance r of the segment a-b, all vectors normalized.

    For x normalized, t = clamp((x - a).(b - a) / |b - a|^2, 0, 1) and the distance is |x - (a + t (b - a))|,
    expanded into dot products so the table is scanned once. Output: id distance position, sorted by position.
    """
    expect(args, 3, "db 7 <id_a> <id_b> <r>")
    ida, idb = parse_id(args[0], meta, "id_a"), parse_id(args[1], meta, "id_b")
    if ida == idb:
        raise UsageError("<id_a> and <id_b> must differ")
    r =parse_float(args[2], "r", 0.0, 2.0)  # Euclidean distance between unit vectors is in 0..2
    a, b = (normalized(v) for v in stored_vectors(c, table, [ida, idb]))
    u = [y - x for x, y in zip(a, b)]
    seg2 = sum(x * x for x in u)
    if seg2 == 0:
        raise RuntimeError(f"ids {ida} and {idb} point in the same direction; the tunnel has no length")
    au = sum(x * y for x, y in zip(a, u))
    rows = c.query(f"""WITH {{a:Array(Float64)}} AS a, {{u:Array(Float64)}} AS u,
                            {{au:Float64}} AS au, {{seg2:Float64}} AS seg2,
                            L2Norm(vector) AS nx,
                            dotProduct(vector, a) / nx AS xa,
                            dotProduct(vector, u) / nx AS xu,
                            greatest(0., least(1., (xu - au) / seg2)) AS t,
                            sqrt(greatest(0., 2 - 2 * (xa + t * xu) + 2 * t * au + t * t * seg2)) AS dist
                       SELECT id, dist, t FROM {table}
                       WHERE dist <= {{r:Float64}} AND id NOT IN ({ida}, {idb}) ORDER BY t, id""",
                   parameters={"a": a, "u": u, "au": au, "seg2": seg2, "r": r}).result_rows
    print_with_count(rows)


def query_10(c, table, meta, args):
    """Donut: r1 <= distance <= r3 (both inclusive), exact; output: id distance, nearest first."""
    expect(args, 3, "db 10 <id> <r1> <r3>")
    vid, r1, r3 = parse_id(args[0], meta), parse_radius(args[1], "r1"), parse_radius(args[2], "r3")
    if r1 > r3:
        raise UsageError(f"<r1> must not exceed <r3>, got {r1} > {r3}")
    q = stored_vectors(c, table, [vid])[0]
    rows = c.query(f"""SELECT id, cosineDistance(vector, {{q:Array(Float32)}}) AS d FROM {table}
                       WHERE d >= {{r1:Float64}} AND d <= {{r3:Float64}} AND id != {vid} ORDER BY d, id""",
                   parameters={"q": q, "r1": r1, "r3": r3}).result_rows
    print_with_count(rows)


def query_11(c, table, meta, args):
    """Per vector: statistics of the distances to the vectors within r (exact, own id excluded), one scan."""
    expect(args, 2, "db 11 <ids> <r>")
    ids, r = parse_ids(args[0], meta), parse_radius(args[1])
    dist = (os.environ.get("DISTRIBUTION") or "both").strip()
    if dist not in ("quartiles", "histogram", "both"):
        raise UsageError(f"DISTRIBUTION must be quartiles, histogram or both, got {dist!r}")
    bins = parse_int(os.environ.get("HIST_BINS") or "10", "HIST_BINS", 1, 1000)
    qs = stored_vectors(c, table, ids)
    rows = c.query(f"""WITH {{r:Float64}} AS r, {{bins:UInt32}} AS bins
                       SELECT qid, count(), avg(d), stddevPop(d), varPop(d), quantilesExact(0.25, 0.5, 0.75)(d),
                              sumMap([if(r > 0, least(bins - 1, toUInt32(floor(d / r * bins))), 0)], [toUInt64(1)])
                       FROM (SELECT id, p.1 AS qid, p.2 AS d FROM {table}
                             ARRAY JOIN arrayZip({{mids:Array(UInt64)}},
                                 arrayMap(q -> cosineDistance(vector, q), {{qs:Array(Array(Float32))}})) AS p)
                       WHERE d <= r AND id != qid GROUP BY qid""",
                   parameters={"qs": qs, "mids": ids, "r": r, "bins": bins}).result_rows
    stats = {row[0]: row[1:] for row in rows}
    nan = float("nan")
    empty = (0, nan, nan, nan, [nan, nan, nan], ([], []))

    if dist in ("quartiles", "both"):
        print("query_id count mean median stddev variance q1 q3")
        for vid in ids:
            n, mean, sd, var, (q1, med, q3), _ = stats.get(vid, empty)
            print(vid, n, *(fmt(float(x)) for x in (mean, med, sd, var, q1, q3)))
    if dist in ("histogram", "both"):
        print("query_id bin_from bin_to count")
        width = r / bins
        for vid in ids:
            keys, counts = stats.get(vid, empty)[5]
            per_bin = dict(zip(keys, counts))
            for b in range(bins):
                print(vid, fmt(b * width), fmt((b + 1) * width), per_bin.get(b, 0))


QUERIES = {"1": query_1, "2": query_2, "3": query_3, "4": query_4, "5": query_5, "6": query_6, "7": query_7,
           "10": query_10, "11": query_11}


def main(argv):
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in QUERIES:
        print(USAGE, file=sys.stderr)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    try:
        dataset = dataset_name()
        QUERIES[argv[0]](client(), table_name(dataset), DATASETS[dataset], argv[1:])
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
