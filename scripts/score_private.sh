#!/bin/bash
set -e
echo "=== Guardian of Truth v3: Score Private ==="

PRIVATE="data/bench/knowledge_bench_private.csv"
SCORES="data/bench/knowledge_bench_private_scores.csv"
ARTIFACTS="model/guardian_v3_artifacts.pkl"
MODEL="model/GigaChat3-10B-A1.8B-bf16"

if [ ! -f "$PRIVATE" ]; then
    echo "ERROR: $PRIVATE not found"
    exit 1
fi
if [ ! -f "$ARTIFACTS" ]; then
    echo "ERROR: $ARTIFACTS not found. Run scripts/train.sh first."
    exit 1
fi

python src/guardian/score_private.py \
    --private_path "$PRIVATE" \
    --output_path "$SCORES" \
    --artifacts_path "$ARTIFACTS" \
    --model_dir "$MODEL"

echo "Scores: $SCORES"
