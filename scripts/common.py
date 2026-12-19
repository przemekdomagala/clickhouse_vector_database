"""Shared helpers: datasets, connection, input files, output formatting."""
import math
import os

import clickhouse_connect

GROUP = os.environ.get("GROUP", "group12")
SYSTEM = "clickhouse"
TABLE = "vectors"
ADB_DIR = os.environ.get("ADB_DIR", os.path.expanduser("~/ADB"))
RESULTS_DIR = os.environ.get("RESULTS_DIR", "/results")
HOST_RESULTS_DIR = os.environ.get("HOST_RESULTS_DIR", RESULTS_DIR)
# ~/ADB is mounted read-only at /adb in the db container and reached by ClickHouse as user_files/adb.
SERVER_ADB = "adb"

# short name -> folder name in ~/ADB
DATASETS = {
    "cohere": "cohere-small-100k",
    "nytimes": "nytimes-256-angular",
    "glove": "glove-200-angular",
    "ccnews": "ccnews-nomic-768-normalized",
}

# The vector printed by every query: float32 values in shortest form, comma-separated.
VEC_STR = "arrayStringConcat(arrayMap(x -> toString(x), vector), ',')"


class UsageError(Exception):
    """Bad arguments: exit code 2."""


class QueryError(Exception):
    """Runtime failure: exit code 1."""


def dataset_folder(name):
    """Short name (cohere) or full folder name (cohere-small-100k) -> (folder name, absolute path)."""
    folder = DATASETS.get(name, name)
    if folder not in DATASETS.values() and not os.path.isdir(os.path.join(ADB_DIR, folder)):
        raise UsageError(f"unknown dataset {name!r}; expected one of: {', '.join(DATASETS)}")
    path = os.path.join(ADB_DIR, folder)
    if not os.path.isdir(path):
        raise UsageError(f"dataset folder {path} not found")
    return folder, path


def client():
    return clickhouse_connect.get_client(
        host=os.environ.get("CH_HOST", "localhost"),
        port=int(os.environ.get("CH_PORT", "8123")),
        send_receive_timeout=36_000,
        compress=False,
    )


def table_exists(c):
    return bool(c.command(f"EXISTS TABLE {TABLE}"))


def table_dim(c):
    if not table_exists(c):
        raise QueryError(f"table {TABLE} does not exist; run 'db load <dataset>' first")
    rows = c.query(f"SELECT length(vector) FROM {TABLE} LIMIT 1").result_rows
    if not rows:
        raise QueryError(f"table {TABLE} is empty; run 'db load <dataset>' first")
    return rows[0][0]


# ---------- arguments ----------

def to_int(text, name, minimum=None):
    try:
        value = int(text)
    except ValueError:
        raise UsageError(f"{name} must be an integer, got {text!r}") from None
    if minimum is not None and value < minimum:
        raise UsageError(f"{name} must be at least {minimum}, got {value}")
    return value


def to_float(text, name):
    try:
        value = float(text)
    except ValueError:
        raise UsageError(f"{name} must be a number, got {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise UsageError(f"{name} must be a non-negative number, got {text!r}")
    return value


class Vector:
    """One input vector: float values plus the original text (printed back as is by query 12)."""

    def __init__(self, values, text):
        self.values = values
        self.text = text


def read_vectors(path, count=None):
    """Read a file with one comma-separated vector per line.

    Tolerated: a trailing comma, [brackets], blank lines and a header line that is not numeric.
    """
    if not os.path.isfile(path):
        raise UsageError(f"file {path} not found")
    vectors = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            text = line.strip().strip("[]").strip().rstrip(",").strip()
            if not text:
                continue
            tokens = [t.strip() for t in text.split(",")]
            try:
                values = [float(t) for t in tokens]
            except ValueError:
                if not vectors and number == 1:
                    continue  # header
                raise UsageError(f"{path}:{number}: not a comma-separated vector") from None
            vectors.append(Vector(values, ",".join(tokens)))
    if not vectors:
        raise UsageError(f"{path}: no vectors")
    dims = {len(v.values) for v in vectors}
    if len(dims) != 1:
        raise UsageError(f"{path}: vectors have different lengths {sorted(dims)}")
    if count is not None and len(vectors) != count:
        raise UsageError(f"{path}: expected {count} vector(s), found {len(vectors)}")
    return vectors


def check_dim(vectors, dim, path):
    if len(vectors[0].values) != dim:
        raise UsageError(f"{path}: vectors have {len(vectors[0].values)} dimensions, the table has {dim}")


def fmt(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.9g}"
