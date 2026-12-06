#!/usr/bin/env bash
# Populate each dataset and run the query 1 benchmark (k = 10 and 100) through the standard compose services.
# Usage: scripts/run_all.sh [dataset ...]   (default: the four available datasets)
set -uo pipefail
cd "$(dirname "$0")/.."

datasets=("$@")
[ ${#datasets[@]} -eq 0 ] && datasets=(cohere-small-100k nytimes-256-angular glove-200-angular ccnews-nomic-768-normalized)

status=0
run() { echo "+ DATASET=$DATASET $*"; docker compose run --rm -T "$@" || { echo "FAILED: $*"; status=1; }; }

for DATASET in "${datasets[@]}"; do
    export DATASET
    echo "===== $DATASET ====="
    [ "${SKIP_POPULATE:-0}" = 1 ] || run populate
    run benchmark db 1 1000 10
    run benchmark db 1 1000 100
done
exit $status
