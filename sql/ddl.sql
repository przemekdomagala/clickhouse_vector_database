-- Table for `db load`; the same name for every dataset ({table} = vectors). Executed statement by statement.
-- No vector index: ClickHouse can search without one, so, following the class agreement, every query is an
-- exact scan with cosineDistance.

CREATE TABLE {table}
(
    id     UInt64,          -- id column of train.csv (0-based row position, matches ground_truth neighbor ids)
    vector Array(Float32)   -- embedding
)
ENGINE = MergeTree
ORDER BY id;
