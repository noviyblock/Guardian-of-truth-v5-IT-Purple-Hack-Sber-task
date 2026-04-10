# Guardian of Truth v5 — Детекция фактологических галлюцинаций LLM

## Быстрый старт

```bash
# 1. Установка (зависимости + модель + QA-датасеты)
bash scripts/install.sh

# 2. Обучение (генерация датасета + классификатор)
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
│   └── default.py                         # Гиперпараметры (пути, слои, параметры LGBM)
│
├── data/
│   ├── bench/
│   │   ├── knowledge_bench_public.csv          # Публичный бенчмарк (для оценки)
│   │   ├── knowledge_bench_private_no_labels.csv # Входной приватный тест (от организаторов)
│   │   └── knowledge_bench_private_scores.csv  # Выходные скоры
│   └── train/
│       ├── train_dataset.csv                   # Сгенерированный датасет (текст + метки)
│       ├── train_dataset_checkpoint.csv        # Чекпоинт генерации
│       └── train_features.npz                  # Извлечённые фичи
│
├── model/
│   └── guardian_artifacts_improved.pkl        # Обученный классификатор + PCA + scaler
│
├── notebooks/
│   ├── guardian_of_truth_v3_project_improved.ipynb  # Обучение улучшенной модели (GridSearch + калибровка)
│   └── guardian_of_truth_v5_project.ipynb          # Финальный инференс на тестовых данных
│
├── scripts/
│   ├── install.sh                            # Установка окружения, загрузка модели и датасетов
│   ├── train.sh                              # Генерация фич и обучение классификатора
│   └── score_private.sh                      # Скоринг приватного теста
│
└── src/
    └── guardian/
        ├── __init__.py                       # Экспорт публичного API
        ├── config.py                         # Конфигурация (из default.py)
        ├── utils.py                          # check_hallucination, preprocess
        ├── features.py                       # FeatureAccumulatorV3
        ├── classifier.py                     # HallucinationClassifierV3
        ├── model_loader.py                   # Загрузка GigaChat и генерация ответа
        ├── data_loader.py                    # Загрузка WikiOmnia и SberQuAD
        ├── train.py                          # Генерация датасета и обучение классификатора
        └── inference.py                      # Скоринг одиночного ответа и батчей
```

---

## Суть решения

Прогоняем пару (prompt, model_answer) через GigaChat один раз
и извлекаем внутренние сигналы:

1. Uncertainty (30 фичей) — log-probs, энтропия, позиционные тренды, числовые токены
2. Internal (170 фичей) — logit lens, несогласие слоёв, KL‑дивергенция на 14 слоях
3. Probe vectors (3 × 128 PCA) — отпечатки скрытых состояний

Всего ~580 признаков → LightGBM (с калибровкой Isotonic Regression и подбором гиперпараметров) → вероятность галлюцинации.

Forward‑проход GigaChat не входит в лимит времени. Накладные расходы ~20 мс (лимит 500 мс).

---

## Результаты на публичном бенчмарке

| Метрика                          | Значение |
|----------------------------------|----------|
| PR‑AUC                           | 0.6461 с |
| Среднее время обработки          |  0.149 с |
| Максимальное время обработки     |  0.196 с |

> Публичный бенчмарк: `data/bench/knowledge_bench_public.csv` (1044 примера).  
> Измерения проведены на GPU A100 (Google Colab). Forward‑проход модели GigaChat не учитывается в лимите времени, накладные расходы классификатора укладываются в требуемые 500 мс.

## Тренировочный датасет

**На preview-бенчмарке не обучаемся** — собираем свой датасет.

### Источники

| Датасет | HuggingFace ID | Берём | Описание |
|---|---|---|---|
| **WikiOmnia** | `RussianNLP/wikiomnia` (ruT5_large_filtered) | ~3500 | QA по русской Wikipedia, 3.4M пар |
| **SberQuAD** | `kuznetsoffandrey/sberquad` | ~1500 | Русский аналог SQuAD, 45K пар |
| **Итого** | | **~5000** | |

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

---

## Как запускать

### 1. Через скрипты (рекомендуется для сервера/CI)

Скрипты используют модули из src/guardian/ и работают как с pip, так и с poetry.

```bash
# Установка всего окружения (зависимости, модель, датасеты)
bash scripts/install.sh

# Генерация обучающих данных и обучение классификатора
bash scripts/train.sh

# Скоринг приватного теста (предполагается, что CSV уже в data/bench/)
bash scripts/score_private.sh
```
Аргументы можно передать явно:
```bash
bash scripts/score_private.sh /path/to/private.csv /path/to/output.csv
```

### 2. Ноутбук guardian_of_truth_v5_project.ipynb (инференс)

Этот ноутбук предназначен для скоринга на новых данных (приватный или публичный бенчмарк) с уже обученными артефактами.

Порядок работы:

1. Загрузите ноутбук в Colab.
2. Убедитесь, что в корневой директории есть:
    - model/guardian_artifacts_improved.pkl
    - configs/default.py
    - нужный CSV с колонками prompt и model_answer
3. Выполните ячейки последовательно.
4. Результат сохранится в data/bench/knowledge_bench_private_scores.csv

### 3. Ноутбук guardian_of_truth_v3_project_improved.ipynb (улучшенное обучение)

Этот ноутбук реализует улучшенную версию классификатора по сравнению с базовым:

- Подбор гиперпараметров LightGBM через GridSearchCV
- Калибровка вероятностей методом IsotonicRegression
- Сохранение улучшенных артефактов (guardian_artifacts_improved.pkl)

Контекст версий:

- v3 — первый проход, генерация датасета и обучение базового LightGBM.
- v3_improved — дообучение с GridSearch и калибровкой на уже извлечённых фичах.
- v5 — финальный инференс, использующий улучшенные артефакты.

Вы можете запустить v3_improved.ipynb после того, как train_features.npz уже сгенерирован (например, после выполнения train.sh или ноутбука v3).

---

## Оценка времени

| Этап | A100 |
|---|---|
| Загрузка модели | ~ 10-15 мин |
| Генерация 5000 ответов + фичи | ~ 4 ч. |
| Обучение LightGBM | ~ 20-30 мин |
| Скоринг приватного теста | ~ 5-10 мин |
| **Итого** | **~ 4.5-5 ч.** |

---

## Что сдаём

1. **Датасет**: `data/train/train_dataset.csv`
2. **Код обучения**: `notebooks\guardian_of_truth_v5_project.ipynb` or `scripts/train.sh` + `src/guardian/`
3. **Код скоринга**: `scripts/score_private.sh`
4. **Зависимости**: `requirements.txt`
5. **Скоры**: `data/bench/knowledge_bench_private_scores.csv`

---

## dtype по GPU

| GPU | torch_dtype |
|---|---|
| A100 / H100 | `bfloat16` |

---

## Зависимости

```
lightgbm>=4.0.0
scikit-learn>=1.3.0
datasets>=2.14.0
transformers>=4.35.0
accelerate>=0.24.0
huggingface_hub>=0.17.0
requests>=2.31.0
numpy>=1.24.0
pandas>=2.0.0
torch>=2.0.0
tqdm>=4.65.0
```