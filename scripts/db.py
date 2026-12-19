#!/usr/bin/env python3
"""Common course CLI (runs in the client container; start it with ./db from the repository).

  db load <dataset>              create the table and fill it with train.csv of the dataset
  db exec <query> <params...>    run query 1-12 on the loaded data and print the result
  db clean                       empty and drop the table
  db test <dataset>              measured cycle: load, every query of test_plan.txt (output not printed), clean

Exit codes: 0 success, 1 runtime failure, 2 bad arguments.
"""
import csv
import datetime
import os
import shlex
import sys

from clickhouse_connect.driver.exceptions import ClickHouseError

from common import (GROUP, HOST_RESULTS_DIR, RESULTS_DIR, SYSTEM, QueryError, UsageError, client,
                    dataset_folder)
from metrics import DbMeter
from queries import Clean, Load, make_query

CSV_COLUMNS = ["group", "system", "version", "dataset", "step", "query", "params", "status", "time_ms", "cpu_ms",
               "cores_used", "ram_peak_mb", "items", "throughput_per_s", "output_lines", "metrics_source",
               "cpu_model", "timestamp"]


def emit(lines):
    if lines:
        sys.stdout.write("\n".join(lines) + "\n")


def cmd_load(c, args):
    if len(args) != 1:
        raise UsageError("usage: db load <dataset>")
    step = Load(c, *dataset_folder(args[0]))
    emit(step.run())


def cmd_exec(c, args):
    if not args:
        raise UsageError("usage: db exec <query> <params...>")
    step = make_query(c, args[0], args[1:])
    try:
        emit(step.run())
    finally:
        step.cleanup()


def cmd_clean(c, args):
    if args:
        raise UsageError("usage: db clean")
    emit(Clean(c, []).run())


# ---------- db test ----------

def read_plan(path, folder):
    """test_plan.txt: one `db exec` command line per line, paths relative to the dataset folder, # comments."""
    if not os.path.isfile(path):
        raise UsageError(f"test plan {path} not found")
    plan = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            words = shlex.split(line.split("#", 1)[0])
            if not words:
                continue
            params = [os.path.join(folder, w) if os.path.exists(os.path.join(folder, w)) else w for w in words[1:]]
            plan.append((number, words[0], params, words[1:]))
    return plan


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def num(x, digits=3):
    return "" if x is None else round(x, digits)


def cmd_test(c, args):
    if len(args) != 1:
        raise UsageError("usage: db test <dataset>")
    folder, path = dataset_folder(args[0])
    plan = read_plan(os.path.join(path, "test_plan.txt"), path)
    version = c.command("SELECT version()")
    meter = DbMeter()
    cpu = cpu_model()
    started = datetime.datetime.now(datetime.timezone.utc)
    rows = []

    def record(step, query, params, run, prepare):
        status, lines, m, items = "ok", [], None, ""
        obj = None
        try:
            obj = prepare()
            lines, m = meter.measure(obj.run)
            items = obj.items
        except (UsageError, QueryError, ClickHouseError) as e:
            status = f"error: {str(e).splitlines()[0][:200]}"
        finally:
            if obj is not None:
                try:
                    obj.cleanup()
                except ClickHouseError:
                    pass
        rows.append({
            "group": GROUP, "system": SYSTEM, "version": version, "dataset": folder, "step": step,
            "query": query, "params": " ".join(params), "status": status,
            "time_ms": num(m and m.time_ms), "cpu_ms": num(m and m.cpu_ms), "cores_used": num(m and m.cores, 2),
            "ram_peak_mb": num(m and m.ram_peak_mb, 1), "items": items,
            "throughput_per_s": num(items / (m.time_ms / 1000), 2) if m and items and m.time_ms > 0 else "",
            "output_lines": len(lines) if lines else 0, "metrics_source": m.source if m else meter.source,
            "cpu_model": cpu, "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        })
        return status == "ok"

    loaded = record("load", "", [args[0]], None, lambda: Load(c, folder, path))
    for number, query, params, shown in plan:
        if not loaded:
            break
        record(f"line {number}", query, shown, None, lambda: make_query(c, query, params))
    record("clean", "", [], None, lambda: Clean(c, []))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    name = f"test_{folder}_{started:%Y%m%d_%H%M%S}Z.csv"
    with open(os.path.join(RESULTS_DIR, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print_summary(folder, version, meter.source, rows)
    print(f"\nresults: {os.path.join(HOST_RESULTS_DIR, name)}")
    return 1 if any(r["status"] != "ok" for r in rows) else 0


def print_summary(folder, version, source, rows):
    print(f"db test {folder}  (ClickHouse {version}, exact search, metrics: {source}, host {os.environ.get('DB_HOSTNAME', '?')})")
    header = ["step", "query", "time [ms]", "CPU [ms]", "cores", "RAM peak [MB]", "throughput [1/s]", "status"]
    table = [header] + [[r["step"], f"{r['query']} {r['params']}".strip(), str(r["time_ms"]), str(r["cpu_ms"]),
                         str(r["cores_used"]), str(r["ram_peak_mb"]), str(r["throughput_per_s"]), r["status"]]
                        for r in rows]
    table = [[cell if len(cell) <= 48 else cell[:45] + "..." for cell in row] for row in table]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    right = {2, 3, 4, 5, 6}
    for n, row in enumerate(table):
        print("  ".join(cell.rjust(widths[i]) if i in right else cell.ljust(widths[i])
                        for i, cell in enumerate(row)).rstrip())
        if n == 0:
            print("  ".join("-" * w for w in widths))


COMMANDS = {"load": cmd_load, "exec": cmd_exec, "clean": cmd_clean, "test": cmd_test}


def main(argv):
    if not argv or argv[0] not in COMMANDS:
        sys.stderr.write(__doc__)
        return 2
    try:
        c = client()
        return COMMANDS[argv[0]](c, argv[1:]) or 0
    except UsageError as e:
        print(f"db: {e}", file=sys.stderr)
        return 2
    except (QueryError, ClickHouseError) as e:
        print(f"db: {str(e).strip()}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
