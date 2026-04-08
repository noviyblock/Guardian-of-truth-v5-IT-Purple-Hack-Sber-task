# Guardian of Truth v3 — Детекция фактологических галлюцинаций LLM

## Быстрый старт

```bash
# 1. Установка (зависимости + модель + QA-датасеты)
bash scripts/install.sh

# 2. Обучение (генерация своего датасета + классификатор)
bash scripts/train.sh

# 3. Скоринг приватного теста
cp /path/to/knowledge_bench_private.csv data/bench/
bash scripts/score_private.sh
```

---

## Структура проекта

```
root/
├── README.md
├── requirements.txt
│
├── configs/
│   └── default.py                     # Гиперпараметры
│
├── data/
│   ├── bench/
│   │   ├── knowledge_bench_public.csv         # Preview (ТОЛЬКО для оценки)
│   │   ├── knowledge_bench_private.csv        # Приватный тест (от организаторов)
│   │   └── knowledge_bench_private_scores.csv # Скоры
│   └── train/
│       ├── sberquad_raw.csv           # Источник: SberQuAD (install.sh)
│       ├── wikiomnia_raw.csv          # Источник: WikiOmnia (install.sh)
│       ├── train_dataset.csv          # Наш датасет (текст + метки)
│       └── train_features.npz        # Фичи для классификатора
│
├── model/
│   ├── GigaChat3-10B-A1.8B-bf16/     # Веса (install.sh)
│   └── guardian_v3_artifacts.pkl      # Обученный классификатор
│
├── src/
│   └── guardian/
│       ├── features.py                # FeatureAccumulatorV2 + preprocess
│       ├── classifier.py             # HallucinationClassifierV2
│       ├── generate_train_data.py    # Генерация тренировочного датасета
│       ├── train_classifier.py       # Обучение классификатора
│       └── score_private.py          # Скоринг приватного теста
│
├── scripts/
│   ├── install.sh                     # Установка
│   ├── train.sh                       # Обучение
│   └── score_private.sh              # Скоринг
│
└── notebooks/
    └── guardian_of_truth_v3.ipynb     # Ноутбук (Colab/Kaggle)
```

---

## Суть решения

Прогоняем пару (prompt, model_answer) через GigaChat **один раз**
и снимаем внутренние сигналы:

1. **Uncertainty (30 фичей)** — log-probs, entropy, позиционные тренды, числовые токены
2. **Internal (170 фичей)** — logit lens, layer disagreement, KL-divergence на 14 слоях
3. **Probe vectors (3 × 128 PCA)** — отпечатки скрытых состояний

Итого ~580 фичей → **LightGBM** → вероятность галлюцинации (0..1).

Forward pass GigaChat не учитывается во времени. Overhead ~20ms (лимит 500ms).

---

## Тренировочный датасет

**На preview-бенчмарке не обучаемся** — собираем свой датасет.

### Источники

| Датасет | HuggingFace ID | Берём | Описание |
|---|---|---|---|
| **WikiOmnia** | `RussianNLP/wikiomnia` (ruT5_large_filtered) | 3500 | QA по русской Wikipedia, 3.4M пар |
| **SberQuAD** | `kuznetsoffandrey/sberquad` | 1500 | Русский аналог SQuAD, 45K пар |
| **Итого** | | **5000** | |

### Pipeline генерации

```
WikiOmnia + SberQuAD (вопросы + gold answers)
        │
        ▼
  Шаг 1: Берём 5000 вопросов с короткими ответами
        │
        ▼
  Шаг 2: Прогоняем каждый через GigaChat → model_answer
        │
        ▼
  Шаг 3: Сравниваем model_answer с gold_answer
         gold_answer в model_answer? → корректный
         нет → галлюцинация
        │
        ▼
  Шаг 4: Снимаем фичи (hidden states, logits) с того же forward pass
        │
        ▼
  Выход: train_dataset.csv (текст) + train_features.npz (фичи)
```

Текстовый датасет (`train_dataset.csv`) содержит колонки:
- `prompt` — вопрос
- `model_answer` — ответ GigaChat
- `gold_answer` — правильный ответ из источника
- `is_hallucination` — True/False
- `source` — откуда взят вопрос (wikiomnia / sberquad)

Это позволяет организаторам проверить end-to-end — что фичи получены из реальных текстов.

---

## Как запускать

### Google Colab (A100 GPU)

```python
# Ячейка 1: установка
!pip install -q lightgbm transformers accelerate bitsandbytes datasets

# Ячейка 2: загрузка QA-датасетов
from datasets import load_dataset
import pandas as pd

ds = load_dataset('RussianNLP/wikiomnia', 'ruT5_large_filtered',
                  split='train', streaming=True)
rows = []
for i, row in enumerate(ds):
    if i >= 10000: break
    rows.append({'question': row['question'], 'answer': row['answer']})
pd.DataFrame(rows).to_csv('data/train/wikiomnia_raw.csv', index=False)

ds2 = load_dataset('kuznetsoffandrey/sberquad', split='train')
ds2.to_pandas().to_csv('data/train/sberquad_raw.csv', index=False)

# Ячейка 3: генерация датасета + фичи (~1 час на A100)
!python src/guardian/generate_train_data.py \
    --model_dir ai-sage/GigaChat3-10B-A1.8B-bf16 \
    --output_dir data/train \
    --num_sberquad 1500 --num_wikiomnia 3500

# Ячейка 4: обучение классификатора (~1 мин, CPU)
!python src/guardian/train_classifier.py \
    --features_path data/train/train_features.npz \
    --output_path model/guardian_v3_artifacts.pkl

# Ячейка 5: скоринг приватного теста (~5 мин)
!python src/guardian/score_private.py \
    --private_path data/bench/knowledge_bench_private.csv \
    --output_path data/bench/knowledge_bench_private_scores.csv \
    --artifacts_path model/guardian_v3_artifacts.pkl \
    --model_dir ai-sage/GigaChat3-10B-A1.8B-bf16
```

### Kaggle (T4 x2)

То же самое, но добавить `--torch_dtype float16` (T4 не поддерживает bf16).

### Сервер

```bash
bash scripts/install.sh
bash scripts/train.sh
bash scripts/score_private.sh
```

---

## Оценка времени

| Этап | A100 | T4 x2 |
|---|---|---|
| Загрузка модели | 2-3 мин | 5 мин |
| Генерация 5000 ответов + фичи | 45-60 мин | 2-3 часа |
| Обучение LightGBM | 1 мин | 1 мин |
| Скоринг приватного теста | 3-5 мин | 10-15 мин |
| **Итого** | **~1-1.5 часа** | **~3-4 часа** |

---

## Что сдаём

1. **Датасет**: `data/train/train_dataset.csv` — текстовый, не анонимный
2. **Код обучения**: `scripts/train.sh` + `src/guardian/`
3. **Код скоринга**: `scripts/score_private.sh`
4. **Зависимости**: `requirements.txt`
5. **Скоры**: `data/bench/knowledge_bench_private_scores.csv`

---

## dtype по GPU

| GPU | torch_dtype |
|---|---|
| A100 / H100 | `bfloat16` |
| T4 / L4 | `float16` |

---

## Зависимости

```
torch>=2.0.0
transformers>=4.40.0
accelerate>=0.27.0
bitsandbytes>=0.43.0
lightgbm>=4.0.0
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
tqdm>=4.65.0
datasets>=2.18.0
```
