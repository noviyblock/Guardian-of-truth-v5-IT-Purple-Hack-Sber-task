#!/bin/bash
set -e

PRIVATE_CSV="${1:-data/bench/knowledge_bench_private_no_labels.csv}"
OUTPUT_CSV="${2:-data/bench/knowledge_bench_private_scores.csv}"

echo "=== Скоринг приватного бенчмарка ==="
echo "Входной файл: $PRIVATE_CSV"
echo "Выходной файл: $OUTPUT_CSV"

if [ ! -f "$PRIVATE_CSV" ]; then
    echo "Ошибка: файл $PRIVATE_CSV не найден."
    exit 1
fi

if command -v poetry &> /dev/null && [ -f "poetry.lock" ]; then
    poetry run python -c "
from src.guardian.inference import score_private_benchmark
score_private_benchmark('$PRIVATE_CSV', '$OUTPUT_CSV')
"
else
    python -c "
from src.guardian.inference import score_private_benchmark
score_private_benchmark('$PRIVATE_CSV', '$OUTPUT_CSV')
"
fi

echo "=== Скоринг завершён. Результат: $OUTPUT_CSV ==="