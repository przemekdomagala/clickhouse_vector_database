#!/usr/bin/env python3
"""db <goal> <params...> -- the goals CLI. Only goal 8 (benchmark) for now; new goals are added to GOALS.

The dataset is selected with the DATASET environment variable (default cohere-small-100k).
Goal 8 options (environment): SETTINGS (comma list of ef_search values and/or 'exact', default 16,64,256),
REPEATS (default 3), WARMUP (default 200).
"""
import os
import sys
import time

from common import (DATASETS, GROUP, SEARCH_COLUMNS, SYSTEM, Monitor, UsageError, append_csv, client,
                    dataset_name, file_source, percentile, table_name)

USAGE = """usage: db <goal> <params...>
  db 8 <n_queries> <k>       benchmark: first n test queries, recall@k and latency
dataset: DATASET=<name> (default cohere-small-100k)"""

IDS_SQL = "SELECT id FROM {table} ORDER BY cosineDistance(vector, {{q:Array(Float32)}}) LIMIT {limit}"


def parse_int(value, name, lo, hi):
    try:
        n = int(value)
    except ValueError:
        raise UsageError(f"<{name}> must be an integer, got {value!r}")
    if not lo <= n <= hi:
        raise UsageError(f"<{name}> must be in {lo}..{hi}, got {n}")
    return n


def parse_k(value, meta):
    return parse_int(value, "k", 1, min(100, meta["neighbors"]))


def search_settings():
    raw = os.environ.get("SETTINGS", "").strip()
    out = []
    for token in (raw.split(",") if raw else ["16", "64", "256"]):
        token = token.strip()
        if token == "exact":
            out.append(("exact", "", {"use_skip_indexes": 0}))
        else:
            ef = parse_int(token, "SETTINGS entry", 1, 100_000)
            out.append(("hnsw_candidate_list_size_for_search", ef, {"hnsw_candidate_list_size_for_search": ef}))
    return out


def goal_8(c, table, meta, args):
    if len(args) != 2:
        raise UsageError("db 8 <n_queries> <k>")
    dataset = os.environ.get("DATASET", "cohere-small-100k")
    n = parse_int(args[0], "n_queries", 1, meta["queries"])
    k = parse_k(args[1], meta)
    repeats = parse_int(os.environ.get("REPEATS") or "3", "REPEATS", 1, 100)
    warmup = parse_int(os.environ.get("WARMUP") or "200", "WARMUP", 0, meta["queries"])
    settings = search_settings()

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


GOALS = {"8": goal_8}


def main(argv):
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in GOALS:
        print(USAGE, file=sys.stderr)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    try:
        dataset = dataset_name()
        GOALS[argv[0]](client(), table_name(dataset), DATASETS[dataset], argv[1:])
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
