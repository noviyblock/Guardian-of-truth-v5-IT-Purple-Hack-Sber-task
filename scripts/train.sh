#!/bin/bash
set -e

echo "=== Обучение модели Guardian ==="

if command -v poetry &> /dev/null && [ -f "poetry.lock" ]; then
    echo "Запуск через Poetry..."
    poetry run python -c "
from src.guardian.train import generate_training_data, train_classifier
generate_training_data()
train_classifier()
"
else
    python -c "
from src.guardian.train import generate_training_data, train_classifier
generate_training_data()
train_classifier()
"
fi

echo "=== Обучение завершено. Артефакты сохранены в model/ ==="