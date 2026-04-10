#!/bin/bash
set -e

echo "=== Установка зависимостей ==="
if command -v poetry &> /dev/null && [ -f "poetry.lock" ]; then
    echo "Установка через Poetry..."
    poetry install
else
    echo "Установка через pip..."
    pip install -r requirements.txt
fi

echo "=== Загрузка модели GigaChat с Hugging Face ==="
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.guardian.config import CONFIG
print(f'Загрузка модели {CONFIG[\"hf_model_id\"]}...')
tokenizer = AutoTokenizer.from_pretrained(CONFIG['hf_model_id'], trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(CONFIG['hf_model_id'], device_map='cpu', torch_dtype='auto', trust_remote_code=True)
print('Модель успешно загружена и закеширована.')
"

echo "=== Предварительная загрузка датасетов ==="
python -c "
from datasets import load_dataset
print('Загрузка SberQuAD...')
load_dataset('kuznetsoffandrey/sberquad', split='train')
print('SberQuAD загружен.')
"

echo "Загрузка WikiOmnia..."
python -c "
import requests, json, os
url = 'https://huggingface.co/datasets/RussianNLP/wikiomnia/resolve/main/dummy/wikiomnia_ruT5_filtered/wikiomnia_ruT5_filtered_train.json'
cache_dir = os.path.expanduser('~/.cache/guardian')
os.makedirs(cache_dir, exist_ok=True)
cache_file = os.path.join(cache_dir, 'wikiomnia_sample.json')
if not os.path.exists(cache_file):
    print(f'Скачивание WikiOmnia в {cache_file}...')
    r = requests.get(url)
    with open(cache_file, 'wb') as f:
        f.write(r.content)
    print('Скачано.')
else:
    print('WikiOmnia уже в кеше.')
"

echo "=== Создание необходимых директорий ==="
mkdir -p data/bench data/train model

echo "=== Установка завершена. Проект готов к работе. ==="