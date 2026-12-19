"""Queries 1-12 of the course query list (numbering after the class agreement), plus load and clean.

Every step is an object built in two phases so that `db test` measures only the query itself:
  __init__  parses arguments, reads input files, checks the table (not measured);
  run()     executes the database work and returns the output lines (measured);
  cleanup() removes scratch tables (not measured).
`items` is the number of query vectors handled, used for throughput.

All searches are exact (no index): ClickHouse scans the table and computes cosineDistance for every row.
Distances in radius filters are inclusive. Results are vectors, printed as comma-separated float32 values.
"""
import os
import subprocess

from common import (SERVER_ADB, TABLE, VEC_STR, QueryError, UsageError, check_dim, fmt, read_vectors,
                    table_dim, to_float, to_int)

Q = "{q:Array(Float32)}"
SQL_DIR = os.environ.get("SQL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sql"))


def set_params(vectors):
    return {f"q{i}": v.values for i, v in enumerate(vectors)}


def set_consts(n):
    return [f"{{q{i}:Array(Float32)}}" for i in range(n)]


def per_vector(exprs):
    """ARRAY JOIN that turns every table row into one row per query vector: p.1 = 0-based index of the query
    vector, p.2 = cosine distance to it.

    Each query vector is its own constant (a parameter or a scalar subquery). Passing them as one array
    constant instead (arrayMap over Array(Array(Float32))) makes ClickHouse copy the whole array for every
    table row, which measured 10-45x slower and used GBs of memory.
    """
    pairs = ", ".join(f"({i}, cosineDistance(vector, {e}))" for i, e in enumerate(exprs))
    return f"ARRAY JOIN [{pairs}] AS p"


def select_vectors(c, id_subquery, order, params):
    """Vectors whose id is returned by id_subquery, sorted by `order` then id."""
    sql = f"SELECT {VEC_STR} FROM {TABLE} WHERE id IN ({id_subquery}) ORDER BY {order}, id"
    return [r[0] for r in c.query(sql, parameters=params).result_rows]


def vectors_by_id(c, ids):
    if not ids:
        return {}
    rows = c.query(f"SELECT id, {VEC_STR} FROM {TABLE} WHERE has({{ids:Array(UInt64)}}, id)",
                   parameters={"ids": sorted(set(ids))}).result_rows
    return dict(rows)


def expect(params, names):
    if len(params) != len(names):
        raise UsageError(f"expected {len(names)} parameter(s): {' '.join(names)}; got {len(params)}")


class Step:
    items = 1

    def __init__(self, c, params):
        self.c = c

    def run(self):
        raise NotImplementedError

    def cleanup(self):
        pass


# ---------- load / clean ----------

def ddl_statements():
    with open(os.path.join(SQL_DIR, "ddl.sql")) as f:
        text = "\n".join(line for line in f if not line.lstrip().startswith("--"))
    return [s.strip().format(table=TABLE) for s in text.split(";") if s.strip()]


class Load(Step):
    """Create the table and fill it with train.csv; ClickHouse reads the file itself (parallel parsing)."""

    def __init__(self, c, folder, path):
        super().__init__(c, [])
        self.folder = folder
        train = os.path.join(path, "train.csv")
        if not os.path.isfile(train):
            raise UsageError(f"{train} not found")
        self.source = (f"file('{SERVER_ADB}/{folder}/train.csv', 'CSVWithNames', 'id UInt64, vector Array(Float32)')")
        self.statements = ddl_statements()
        c.command(f"DROP TABLE IF EXISTS {TABLE} SYNC")

    def run(self):
        for s in self.statements:
            self.c.command(s)
        self.c.command(f"INSERT INTO {TABLE} SELECT id, vector FROM {self.source} "
                       "SETTINGS input_format_with_names_use_header = 0")
        # merge into one part now, so no background merge runs during the queries
        self.c.command(f"OPTIMIZE TABLE {TABLE} FINAL")
        rows, dmin, dmax = self.c.query(
            f"SELECT count(), min(length(vector)), max(length(vector)) FROM {TABLE}").result_rows[0]
        self.items = rows
        if dmin != dmax:
            raise QueryError(f"train.csv has vectors of different lengths ({dmin}..{dmax})")
        return [f"loaded {rows} vectors of dimension {dmin} from {self.folder}/train.csv into table {TABLE}"]


class Clean(Step):
    def run(self):
        self.c.command(f"TRUNCATE TABLE IF EXISTS {TABLE}")
        self.c.command(f"DROP TABLE IF EXISTS {TABLE} SYNC")
        for t in Query1.SCRATCH:
            self.c.command(f"DROP TABLE IF EXISTS {t} SYNC")
        return [f"table {TABLE} dropped"]


# ---------- queries ----------

class Query1(Step):
    """Ground truth check: exact KNN of every test vector, compared with ground_truth.csv as recall@k.

    `1 <test.csv> <ground_truth.csv>`. k = min(100, neighbours per query in the ground truth) (the agreed
    Recall@100). Both files are uploaded to scratch tables before the clock starts (like reading the input
    files); the measured part is the search of all test vectors, Q1_BATCH (default 100) per table scan, and
    the comparison. Each test vector of a batch is a scalar subquery on the scratch table (see per_vector).
    """
    SCRATCH = ("q1_test", "q1_truth")
    PASS_RECALL = 0.95

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["test.csv", "ground_truth.csv"])
        test, truth = params
        for p in (test, truth):
            if not os.path.isfile(p):
                raise UsageError(f"file {p} not found")
        dim = table_dim(c)
        self.batch = to_int(os.environ.get("Q1_BATCH") or "100", "Q1_BATCH", 1)
        self.cleanup()
        c.command("CREATE TABLE q1_test (id UInt64, vector Array(Float32)) ENGINE = Memory")
        c.command("CREATE TABLE q1_truth (query_id UInt64, rank UInt32, neighbor_id UInt64, distance Float64) "
                  "ENGINE = Memory")
        self._upload(test, "q1_test (id, vector)")
        self._upload(truth, "q1_truth")
        n, dmin, dmax = c.query("SELECT count(), min(length(vector)), max(length(vector)) FROM q1_test"
                                ).result_rows[0]
        if n == 0:
            raise UsageError(f"{test}: no test vectors")
        if dmin != dim or dmax != dim:
            raise UsageError(f"{test}: vectors have {dmin}..{dmax} dimensions, the table has {dim}")
        per_query = c.command("SELECT count() FROM q1_truth WHERE query_id = (SELECT min(query_id) FROM q1_truth)")
        if not per_query:
            raise UsageError(f"{truth}: no rows")
        self.k = min(100, int(per_query))
        rows = c.query(f"""SELECT query_id, arraySlice(arrayMap(x -> x.2, arraySort(groupArray((rank, neighbor_id)))),
                                  1, {self.k}) FROM q1_truth GROUP BY query_id""").result_rows
        self.truth = {qid: set(ids) for qid, ids in rows}
        self.ids = [r[0] for r in c.query("SELECT id FROM q1_test ORDER BY id").result_rows]
        missing = [i for i in self.ids if i not in self.truth]
        if missing:
            raise UsageError(f"{truth}: no ground truth for {len(missing)} test vector(s), e.g. id {missing[0]}")
        self.items = len(self.ids)

    def _upload(self, path, target):
        cmd = ["clickhouse-client", "--host", os.environ.get("CH_HOST", "localhost"),
               "--query", f"INSERT INTO {target} SETTINGS input_format_with_names_use_header = 0 "
                          "FORMAT CSVWithNames"]
        with open(path, "rb") as f:
            r = subprocess.run(cmd, stdin=f, capture_output=True, text=True)
        if r.returncode != 0:
            raise QueryError(f"cannot read {path}: {r.stderr.strip()}")

    def run(self):
        found = {}
        for start in range(0, len(self.ids), self.batch):
            chunk = self.ids[start:start + self.batch]
            exprs = [f"(SELECT vector FROM q1_test WHERE id = {i})" for i in chunk]
            sql = f"""SELECT p.1 AS qi, arrayMap(x -> x.2, groupArraySorted({self.k})((p.2, id)))
                      FROM {TABLE} {per_vector(exprs)} GROUP BY qi"""
            for qi, nn in self.c.query(sql).result_rows:
                found[chunk[qi]] = nn
        hits = sum(len(self.truth[q] & set(found.get(q, []))) for q in self.ids)
        exact = sum(1 for q in self.ids if set(found.get(q, [])) == self.truth[q])
        total = len(self.ids) * self.k
        recall = hits / total
        verdict = "PASS" if recall >= self.PASS_RECALL else "FAIL"
        return [
            f"test vectors: {len(self.ids)}, k: {self.k}, search: exact (no index)",
            f"recall@{self.k}: {recall:.6f} ({hits}/{total})",
            f"test vectors matching the ground truth exactly: {exact}/{len(self.ids)}",
            f"result: {verdict} (recall@{self.k} >= {self.PASS_RECALL})",
        ]

    def cleanup(self):
        for t in self.SCRATCH:
            self.c.command(f"DROP TABLE IF EXISTS {t} SYNC")


class OneVectorStep(Step):
    def load_vector(self, path):
        vectors = read_vectors(path, count=1)
        check_dim(vectors, table_dim(self.c), path)
        return vectors[0]


class SetStep(Step):
    def load_set(self, path):
        vectors = read_vectors(path)
        check_dim(vectors, table_dim(self.c), path)
        self.items = len(vectors)
        return vectors


class Query2(OneVectorStep):
    """KNN of one vector: `2 <vector.csv> <k>` -> k vectors, nearest first."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["vector.csv", "k"])
        self.q = self.load_vector(params[0]).values
        self.k = to_int(params[1], "k", 1)

    def run(self):
        order = f"cosineDistance(vector, {Q})"
        sub = f"SELECT id FROM {TABLE} ORDER BY {order}, id LIMIT {{k:UInt64}}"
        return select_vectors(self.c, sub, order, {"q": self.q, "k": self.k})


class Query3(SetStep):
    """KNN of each vector of a set: `3 <set.csv> <k>` or `3 <set.csv> <k1,k2,...>` (one k per vector).

    Output: one block per input vector, in input order, each with its k nearest vectors. One table scan.
    """

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["set.csv", "k"])
        self.qs = self.load_set(params[0])
        ks = [to_int(k, "k", 1) for k in params[1].split(",")]
        if len(ks) == 1:
            ks *= len(self.qs)
        if len(ks) != len(self.qs):
            raise UsageError(f"{len(ks)} values of k for {len(self.qs)} vectors")
        self.ks = ks

    def run(self):
        sql = f"""SELECT p.1 AS qi, arrayMap(x -> x.2, groupArraySorted({max(self.ks)})((p.2, id)))
                  FROM {TABLE} {per_vector(set_consts(len(self.qs)))} GROUP BY qi"""
        nn = dict(self.c.query(sql, parameters=set_params(self.qs)).result_rows)
        lists = [list(nn.get(i, []))[:k] for i, k in enumerate(self.ks)]
        vecs = vectors_by_id(self.c, [i for ids in lists for i in ids])
        return [vecs[i] for ids in lists for i in ids]


class Query4(SetStep):
    """KNN of a set in total: `4 <set.csv> <k>` -> the k vectors nearest to the set, where the distance to the
    set is the distance to its closest member."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["set.csv", "k"])
        self.qs = self.load_set(params[0])
        self.k = to_int(params[1], "k", 1)

    def run(self):
        ds = [f"cosineDistance(vector, {e})" for e in set_consts(len(self.qs))]
        order = f"least({', '.join(ds)})" if len(ds) > 1 else ds[0]
        sub = f"SELECT id FROM {TABLE} ORDER BY {order}, id LIMIT {{k:UInt64}}"
        return select_vectors(self.c, sub, order, {**set_params(self.qs), "k": self.k})


class Query5(OneVectorStep):
    """Sphere: `5 <vector.csv> <r>` -> all vectors with distance <= r, nearest first."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["vector.csv", "r"])
        self.q = self.load_vector(params[0]).values
        self.r = to_float(params[1], "r")

    def run(self):
        order = f"cosineDistance(vector, {Q})"
        sub = f"SELECT id FROM {TABLE} WHERE {order} <= {{r:Float64}}"
        return select_vectors(self.c, sub, order, {"q": self.q, "r": self.r})


class Query6(SetStep):
    """Sphere around each vector of a set: `6 <set.csv> <r>`.

    Output: first line the number of results per input vector (comma-separated), then one block per input
    vector with its vectors within r, nearest first. One table scan.
    """

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["set.csv", "r"])
        self.qs = self.load_set(params[0])
        self.r = to_float(params[1], "r")

    def run(self):
        sql = f"""SELECT p.1 AS qi, id FROM {TABLE} {per_vector(set_consts(len(self.qs)))}
                  WHERE p.2 <= {{r:Float64}} ORDER BY qi, p.2, id"""
        rows = self.c.query(sql, parameters={**set_params(self.qs), "r": self.r}).result_rows
        vecs = vectors_by_id(self.c, [i for _, i in rows])
        counts = [0] * len(self.qs)
        for qi, _ in rows:
            counts[qi] += 1
        return [",".join(map(str, counts))] + [vecs[i] for _, i in rows]


class Query7(OneVectorStep):
    """Donut: `7 <vector.csv> <r1> <r2>` -> all vectors with r1 <= distance <= r2, nearest first."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["vector.csv", "r1", "r2"])
        self.q = self.load_vector(params[0]).values
        self.r1 = to_float(params[1], "r1")
        self.r2 = to_float(params[2], "r2")
        if self.r1 > self.r2:
            raise UsageError(f"r1 ({self.r1}) is larger than r2 ({self.r2})")

    def run(self):
        order = f"cosineDistance(vector, {Q})"
        sub = f"SELECT id FROM {TABLE} WHERE {order} BETWEEN {{r1:Float64}} AND {{r2:Float64}}"
        return select_vectors(self.c, sub, order, {"q": self.q, "r1": self.r1, "r2": self.r2})


class Query8(SetStep):
    """Distance statistics in a sphere: `8 <set.csv> <r>` -> one line per input vector:
    mean,median,stdev,variance of the distances to all vectors within r (population stdev and variance;
    the median of an even count is the mean of the two middle values). nan if nothing is within r."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["set.csv", "r"])
        self.qs = self.load_set(params[0])
        self.r = to_float(params[1], "r")

    def run(self):
        sql = f"""SELECT p.1 AS qi, avg(p.2), quantileExactInclusive(0.5)(p.2), stddevPop(p.2), varPop(p.2)
                  FROM {TABLE} {per_vector(set_consts(len(self.qs)))} WHERE p.2 <= {{r:Float64}} GROUP BY qi"""
        params = {**set_params(self.qs), "r": self.r}
        stats = {r[0]: r[1:] for r in self.c.query(sql, parameters=params).result_rows}
        return [",".join(fmt(x) for x in stats.get(i, (None,) * 4)) for i in range(len(self.qs))]


class Query9(Step):
    """Nearest neighbour of the midpoint of two vectors: `9 <pair.csv>` -> 1 vector.

    The midpoint (a + b) / 2 is computed in float64."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["pair.csv"])
        a, b = read_vectors(params[0], count=2)
        check_dim([a], table_dim(c), params[0])
        self.m = [(x + y) / 2 for x, y in zip(a.values, b.values)]

    def run(self):
        order = "cosineDistance(vector, {m:Array(Float64)})"
        sub = f"SELECT id FROM {TABLE} ORDER BY {order}, id LIMIT 1"
        return select_vectors(self.c, sub, order, {"m": self.m})


class Query10(Step):
    """Range of vectors: `10 <begin> <end>` -> vectors with id (0-based row of train.csv) from begin to end,
    both inclusive."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["begin", "end"])
        self.begin = to_int(params[0], "begin", 0)
        self.end = to_int(params[1], "end", 0)
        if self.begin > self.end:
            raise UsageError(f"begin ({self.begin}) is larger than end ({self.end})")
        table_dim(c)

    def run(self):
        sql = f"SELECT {VEC_STR} FROM {TABLE} WHERE id BETWEEN {{b:UInt64}} AND {{e:UInt64}} ORDER BY id"
        return [r[0] for r in self.c.query(sql, parameters={"b": self.begin, "e": self.end}).result_rows]


class Query11(OneVectorStep):
    """Reverse KNN: `11 <k> <vector.csv> <m>` -> the vectors that have the given vector among their k nearest
    neighbours, nearest first.

    Candidates are the m vectors nearest to the given vector. A candidate x qualifies if
    distance(x, query) <= distance(x, its k-th nearest neighbour in the table, x itself excluded), i.e. the
    query would enter x's k-NN list. One scan for the candidates, one scan for all their k-NN lists.
    """

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["k", "vector.csv", "m"])
        self.k = to_int(params[0], "k", 1)
        self.q = self.load_vector(params[1]).values
        self.m = to_int(params[2], "m", 1)

    def run(self):
        cand = self.c.query(f"""SELECT id, cosineDistance(vector, {Q}) AS d FROM {TABLE}
                                ORDER BY d, id LIMIT {{m:UInt64}}""",
                            parameters={"q": self.q, "m": self.m}).result_rows
        cids = [cid for cid, _ in cand]
        exprs = [f"(SELECT vector FROM {TABLE} WHERE id = {cid})" for cid in cids]
        sql = f"""SELECT p.1 AS qi, groupArraySorted({self.k})(p.2) AS ds
                  FROM {TABLE} {per_vector(exprs)}
                  WHERE id != [{', '.join(map(str, cids))}][p.1 + 1]
                  GROUP BY qi"""
        kth = {}
        for qi, ds in self.c.query(sql).result_rows:
            kth[cids[qi]] = ds[self.k - 1] if len(ds) >= self.k else float("inf")
        result = [cid for cid, d in cand if d <= kth.get(cid, float("inf"))]
        vecs = vectors_by_id(self.c, result)
        return [vecs[i] for i in result]


class Query12(SetStep):
    """Outlier: `12 <set.csv> <k>` -> the input vector with the largest distance to its k-th nearest
    neighbour in the table (the first one on ties), printed as given in the file."""

    def __init__(self, c, params):
        super().__init__(c, params)
        expect(params, ["set.csv", "k"])
        self.vectors = self.load_set(params[0])
        self.k = to_int(params[1], "k", 1)

    def run(self):
        sql = f"""SELECT p.1 AS qi, groupArraySorted({self.k})(p.2) AS ds
                  FROM {TABLE} {per_vector(set_consts(len(self.vectors)))} GROUP BY qi"""
        rows = self.c.query(sql, parameters=set_params(self.vectors)).result_rows
        kth = {qi: ds[-1] for qi, ds in rows if len(ds) == self.k}
        if len(kth) != len(self.vectors):
            raise QueryError(f"the table has fewer than k = {self.k} vectors")
        best = max(range(len(self.vectors)), key=lambda i: (kth[i], -i))
        return [self.vectors[best].text]


QUERIES = {1: Query1, 2: Query2, 3: Query3, 4: Query4, 5: Query5, 6: Query6, 7: Query7, 8: Query8,
           9: Query9, 10: Query10, 11: Query11, 12: Query12}


def make_query(c, number, params):
    try:
        cls = QUERIES[int(number)]
    except (ValueError, KeyError):
        raise UsageError(f"unknown query {number!r}; expected 1-{len(QUERIES)}") from None
    return cls(c, params)
