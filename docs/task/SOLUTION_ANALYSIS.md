# Guardian of Truth — Глубокий анализ и стратегия решения

> Автор анализа: персональная сессия с Claude Sonnet 4.6
> Дата: 2026-03-27
> Бейзлайн: PR-AUC Train=0.917, Test=0.7638, overhead ~10ms

#### От меня
- На Q&A сессии он сказал что ожидает какое-то api которому отправляем промпт и он возвращает респонс и в нем дополнительное поля: вероятность голюцинации (~01:03:00)
- Спикер очень часто говорит почитать новые статии - нужно глянуть хотябы.
- Локально развернуть гагачад (Рекомендуют colab чтобы развернуть модель).
- Они принимают ноутбуки.
- Точность -> Архитектура -> скорость
- Оверхед который не локльно не учитывать - без внешних апи нужно!!!


---

## KILLER FEATURE — "Truth Direction" via Representation Engineering

> Это главная ставка на победу. Нестандартно, теоретически обосновано, интерпретируемо, работает за один forward pass.

### Идея

В пространстве скрытых состояний LLM существует **"направление правды"** (truth direction) — линейный вектор, вдоль которого активации при истинных утверждениях смещены в одну сторону, а при ложных — в другую.

Это не просто гипотеза — это доказано в статье **"Representation Engineering"** (Zou et al., 2023, arXiv:2310.01405).

### Как работает

```
Шаг 1. Собери контрастные пары (оффлайн, один раз):
   True:  "Пётр I умер в 1725 году"
   False: "Пётр I умер в 1812 году"

Шаг 2. Прогони оба утверждения через GigaChat3.
   Извлеки hidden states последнего токена с нескольких слоёв.

Шаг 3. Вычисли "truth direction":
   truth_vec = mean(h_true) - mean(h_false)
   Нормируй. Это и есть направление правды.

Шаг 4. Инференс (< 1ms после forward pass):
   score = dot(h_answer_last_token, truth_vec)
   → score >> 0: модель "в правдивом режиме"
   → score << 0: модель "галлюцинирует"
```

### Почему это WOW

1. **Не требует разметки** — нужны только пары (true, false), которые можно сгенерировать автоматически из WikiData
2. **Один forward pass** GigaChat3 — уже есть в бейзлайне, бесплатный
3. **Скаляр за < 1ms** — просто dot product после forward pass
4. **Интерпретируемо** — судьи видят "вот вектор правды, вот проекция"
5. **Работает без обучения классификатора** — можно использовать как standalone score или как feature для GBM

### Реализация

```python
import numpy as np
import torch

class TruthDirectionProbe:
    """
    Находит "направление правды" в пространстве hidden states GigaChat3.
    Основано на: Zou et al. "Representation Engineering" (2023)
    """

    def __init__(self, probe_layer: int = 20):
        self.probe_layer = probe_layer
        self.truth_direction: np.ndarray | None = None  # [d_model]

    def fit(self, model, tokenizer, contrastive_pairs: list[tuple[str, str]]):
        """
        contrastive_pairs: список (true_statement, false_statement)
        Например: ("Пушкин родился в 1799 году", "Пушкин родился в 1850 году")
        """
        true_vecs, false_vecs = [], []

        for true_stmt, false_stmt in contrastive_pairs:
            for stmt, bucket in [(true_stmt, true_vecs), (false_stmt, false_vecs)]:
                inputs = tokenizer(stmt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model(**inputs, output_hidden_states=True)
                # Берём hidden state ПОСЛЕДНЕГО токена на нужном слое
                h = out.hidden_states[self.probe_layer][0, -1].float().cpu().numpy()
                bucket.append(h)

        # PCA на контрастной матрице → первая компонента = truth direction
        diff_matrix = np.array(true_vecs) - np.array(false_vecs)  # [N, d]
        from sklearn.decomposition import PCA
        pca = PCA(n_components=1)
        pca.fit(diff_matrix)
        self.truth_direction = pca.components_[0]  # [d]
        # Убедиться что направление "правильное" (true > false)
        mean_true = np.mean([np.dot(v, self.truth_direction) for v in true_vecs])
        mean_false = np.mean([np.dot(v, self.truth_direction) for v in false_vecs])
        if mean_true < mean_false:
            self.truth_direction *= -1

    def score(self, hidden_state_last_token: np.ndarray) -> float:
        """
        Возвращает "truth score": > 0 → вероятно правда, < 0 → вероятно галлюцинация.
        Вызывается ПОСЛЕ GigaChat forward pass — занимает < 0.1ms.
        """
        return float(np.dot(hidden_state_last_token, self.truth_direction))
```

### Как генерировать контрастные пары автоматически

```python
# Из WikiData триплетов:
# (Пётр I, дата смерти, 1725)
# → True: "Пётр I умер в 1725 году"
# → False: "Пётр I умер в {random_wrong_year} году"

import random

def make_contrastive_pairs_from_wikidata(triples: list[dict]) -> list[tuple]:
    pairs = []
    for t in triples:
        entity, prop, true_val = t["entity"], t["property"], t["value"]
        true_stmt  = f"{entity} — {prop}: {true_val}"
        # Мутируем значение:
        if isinstance(true_val, int):
            false_val = true_val + random.choice([-50, -30, 20, 40, 100])
        else:
            # Перепутать с другой сущностью того же типа
            false_val = random.choice([x["value"] for x in triples if x != t])
        false_stmt = f"{entity} — {prop}: {false_val}"
        pairs.append((true_stmt, false_stmt))
    return pairs
```

### Комбинация с GBM

```
TruthDirection score (1 признак)  ┐
+ MoE routing entropy              ├─→ LightGBM → P(hallucination)
+ Logit-lens trajectory            │
+ Token log-prob stats             ┘
```

Truth Direction score — самый сильный одиночный признак. Остальные его усиливают.

---

## Статьи — обязательно прочитать (по убыванию приоритета)

### TOP-3 (прочитать за сегодня)

| # | Статья | Почему важна |
|---|---|---|
| 1 | **Representation Engineering: A Top-Down Approach to AI Transparency** (Zou et al., 2023) `arXiv:2310.01405` | Основа киллер-фичи. Читать секцию 3 и 4. |
| 2 | **INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection** (Chuang et al., 2024) `arXiv:2403.06448` | Именно о детекции галлюцинаций через internal states. Прямо в тему. |
| 3 | **Semantic Uncertainty** (Farquhar et al., NeurIPS 2023) `arXiv:2302.09664` | Entropy не по токенам, а по смыслу. Другой угол зрения. |

### Второй приоритет (если есть время)

| Статья | arXiv | Что даёт |
|---|---|---|
| SelfCheckGPT (Manakul et al., 2023) | `2303.08896` | Self-consistency без extra passes |
| LLM Internal States as Hallucination Signals (2024) | `2406.xxxxx` | Обзор internal methods |
| Inference-Time Intervention (Li et al., 2023) | `2306.03341` | Родственная работа к RepE |
| TruthX (Zhang et al., 2024) | `2402.17811` | Редактирование активаций для честности |

### Где искать свежее

- **Papers With Code** → поиск: `hallucination detection LLM 2024 2025`
- **Hugging Face Papers** (papers.huggingface.co) → фильтр: `hallucination`
- **Semantic Scholar** → alert на `representation engineering hallucination`
- **Twitter/X** аккаунты: @NeelNanda5 (mechanistic interpretability), @zswitten (LLM safety/honesty)

---

## Colab Setup — минимальный рабочий план

```
1. Colab Pro+ (A100 40GB или T4 для разработки признаков)
2. Установить: pip install transformers accelerate bitsandbytes lightgbm scikit-learn
3. Загрузить GigaChat3 с Hugging Face (ai-sage/GigaChat3-10B-A1.8B-bf16)
   → bf16: ~20GB VRAM, влезает в A100 40GB
4. Разработать признаки на 100-200 примерах из preview бенчмарка
5. Обучить LightGBM на собственных данных (WikiData)
6. Сдать ноутбук = baseline.ipynb с заменённым классификатором
```

> **Важно:** Финальная оценка на A100 80GB — модель влезет целиком в bf16.
> На Colab можно разрабатывать на T4 (16GB) с `load_in_8bit=True` для прототипирования.

---

## 0. TL;DR — Итоговая рекомендуемая архитектура

**"TruthForge"** — трёхуровневый адаптивный детектор:

1. **Tier-0** (< 1ms): статистики токен-вероятностей + эвристики на именованных сущностях → жёсткий фильтр очевидных случаев
2. **Tier-1** (< 15ms): GBM-классификатор на мультислойных геометрических признаках + logit-lens траектории + **MoE-маршрутизационные сигналы**
3. **Tier-2** (< 80ms, только при неуверенности Tier-1): анализ профиля внимания + семантическое смещение между слоями

Ожидаемый результат: **PR-AUC ~0.84–0.88** при overhead < 100ms p99.

---

## 1. Анализ задачи и ограничений

### 1.1 Что именно мы детектируем

Фактологическая галлюцинация — модель генерирует *уверенное* утверждение, которое противоречит проверяемому факту реального мира:

- Даты событий: «Пётр I жил в XIV веке»
- Имена/биографии: перепутанные должности, места, авторства
- Числовые факты: суммы бюджетов, расстояния, даты смерти
- Авторства произведений / компаний / изобретений

### 1.2 Ключевые ограничения

| Ограничение | Значение |
|---|---|
| Время overhead (p99) | < 500ms на один ответ |
| Железо | 1x A100 80GB |
| Бесплатный forward pass | Только 1x GigaChat3-10B-A1.8B-bf16 |
| Внешние API | Запрещены |
| Обучение на preview-бенчмарке | Запрещено |
| Метрика | PR-AUC (F1 не является метрикой!) |

### 1.3 Слабости бейзлайна

Бейзлайн делает следующее:
- Snaps hidden state только с **последнего** токена промпта из 6 слоёв
- Усредняет нормы по ответным токенам
- Logit-lens считает только mean entropy
- Классификатор: LogReg с PCA-64 → ограниченная выразительность

**Проблемы:**
1. Последний токен промпта плохо представляет *содержание* ответа
2. Усреднение по всем токенам ответа "замывает" сигнал с фактических токенов (дат, имён)
3. LogReg не может уловить нелинейные взаимодействия между признаками
4. PCA-64 сжимает вектор 5120 → 64, теряя редкие но важные направления

---

## 2. Нестандартные методы — детальный разбор

### 2.1 MoE Expert Routing как сигнал галлюцинации (ОРИГИНАЛЬНЫЙ)

**Ключевое наблюдение:** GigaChat3-10B-A1.8B-bf16 — это MoE-архитектура на базе DeepSeekV3. При генерации каждого токена специализированные эксперты активируются по routing-вероятностям.

**Гипотеза:** Когда модель *знает* факт, один-два "специализированных" эксперта доминируют (низкая энтропия маршрутизации). Когда модель *галлюцинирует* — она «не знает, кого спросить» и распределяет веса равномерно по экспертам.

**Как извлечь:**
```python
# В DeepSeekV3/GigaChat3 routing логика находится в MoE gate
# Нужно зарегистрировать хук на gate.weight * router_logits

class MoERoutingAccumulator:
    def attach(self, model):
        for idx, layer in enumerate(model.model.layers):
            if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'gate'):
                def hook(module, inp, out, layer_id=idx):
                    # out[0] — routing scores/probs для каждого эксперта
                    router_probs = torch.softmax(out[0], dim=-1)
                    entropy = -(router_probs * torch.log(router_probs + 1e-10)).sum(-1)
                    self.routing_entropy[layer_id] = entropy.detach()
                layer.mlp.gate.register_forward_hook(hook)

# Признаки:
# - mean routing entropy по ответным токенам (по каждому MoE-слою)
# - max routing entropy (пик неопределённости)
# - routing entropy variance (нестабильность экспертных выборов)
# - топ-k эксперт концентрация (Gini-коэффициент распределения)
```

**Почему это работает:** Эксперты в MoE специализируются на типах знаний. Фактологические ответы активируют конкретных "знающих" экспертов. Галлюцинации — нет.

---

### 2.2 Слой-к-слою семантический дрейф (Trajectory Analysis)

**Идея:** Бейзлайн берёт скалярные нормы из 6 слоёв. Мы берём *полные векторы* и измеряем, как **смысл** представления меняется между слоями.

```python
def compute_semantic_drift(hidden_states: dict, answer_start: int) -> np.ndarray:
    """
    Вычисляет профиль семантического дрейфа между слоями.
    Галлюцинации гипотетически показывают более хаотичный дрейф
    или резкие скачки на поздних слоях.
    """
    layers = sorted(hidden_states.keys())
    drift_features = []

    for i in range(len(layers) - 1):
        h1 = hidden_states[layers[i]][0, answer_start:].float()   # [seq, d]
        h2 = hidden_states[layers[i+1]][0, answer_start:].float()

        # Косинусное сходство между последовательными слоями (по каждому токену)
        cos_sim = F.cosine_similarity(h1, h2, dim=-1)             # [seq]
        drift_features.extend([
            cos_sim.mean().item(),     # средний дрейф
            cos_sim.min().item(),      # максимальное расхождение
            cos_sim.std().item(),      # нестабильность дрейфа
        ])

    # Глобальный дрейф: первый vs последний слой
    h_first = hidden_states[layers[0]][0, answer_start:].float()
    h_last  = hidden_states[layers[-1]][0, answer_start:].float()
    global_drift = F.cosine_similarity(h_first, h_last, dim=-1)
    drift_features.extend([
        global_drift.mean().item(),
        global_drift.min().item(),
    ])

    return np.array(drift_features, dtype=np.float32)
```

**Ключевая идея:** При правильном ответе hidden states плавно "уточняются" от слоя к слою. При галлюцинации — могут резко скачать на финальных слоях, когда модель "додумывает".

---

### 2.3 Фокусировка на фактических токенах (Fact-Token Probing)

**Проблема бейзлайна:** Усреднение hidden states по ВСЕМ токенам ответа включает служебные токены (артикли, предлоги), которые шумят.

**Решение:** Выявить *фактические токены* — даты, числа, имена — и анализировать именно их.

```python
import re

FACT_PATTERNS = [
    r'\d{4}',           # годы
    r'\d+[\.,]\d+',     # числа с дробью
    r'\b[А-ЯЁ][а-яё]+\s[А-ЯЁ][а-яё]+',  # Имя Фамилия
    r'\d+\s*(млн|млрд|тыс)',              # денежные суммы
]

def find_fact_token_indices(tokenizer, answer: str, answer_ids: list[int]) -> list[int]:
    """Возвращает индексы токенов, которые входят в фактические паттерны."""
    fact_indices = []
    # Декодируем токен за токеном, ищем совпадение с паттернами
    for i, tid in enumerate(answer_ids):
        token_str = tokenizer.decode([tid])
        if any(re.search(p, token_str) for p in FACT_PATTERNS):
            fact_indices.append(i)
    return fact_indices

# Признаки: hidden states ТОЛЬКО для фактических токенов
# Если fact_indices пустой — ответ не содержит проверяемых фактов (низкий риск)
```

**Почему нестандартно:** Все известные методы (в том числе бейзлайн) усредняют по всему ответу. Фокусировка на фактических токенах — более точный сигнал.

---

### 2.4 Logit Lens Entropy Profile с накоплением «момента»

Бейзлайн считает mean logit lens entropy. Мы добавляем **динамику**:

```python
def logit_lens_trajectory(model, hidden_states, probe_layers, answer_start, seq_len):
    """
    Для каждого слоя: применяем LM head и получаем вектор вероятностей.
    Измеряем: entropy, confidence в top-1, переключение top-1 предикта.
    """
    trajectory = []
    prev_top1 = None

    for idx in probe_layers:
        hs = hidden_states[f"layer_{idx}"][0, answer_start-1:seq_len-1]
        with torch.no_grad():
            logits = model.lm_head(model.model.norm(hs.unsqueeze(0))).float()[0]

        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(-1)
        top1_token = probs.argmax(-1)                              # [seq]
        top1_conf = probs.max(-1).values                          # [seq]

        # "Переключение" предикта между слоями
        if prev_top1 is not None:
            switch_rate = (top1_token != prev_top1).float().mean().item()
        else:
            switch_rate = 0.0
        prev_top1 = top1_token

        trajectory.extend([
            entropy.mean().item(),
            entropy.max().item(),
            top1_conf.mean().item(),
            switch_rate,                  # ← НОВЫЙ: частота смены топ-предикта
        ])

    # Итого: монотонность энтропии (должна убывать в правильных ответах)
    entropies = [trajectory[i*4] for i in range(len(probe_layers))]
    monotonicity = sum(entropies[i] > entropies[i+1] for i in range(len(entropies)-1))
    trajectory.append(monotonicity / max(len(probe_layers)-1, 1))

    return np.array(trajectory, dtype=np.float32)
```

**Гипотеза:** В правильных ответах top-1 токен рано «стабилизируется» и entropy монотонно убывает. В галлюцинациях — top-1 «прыгает» между слоями до конца.

---

### 2.5 Attention Concentration на фактических токенах

**Идея:** Когда модель отвечает на фактический вопрос правильно, она «смотрит» на конкретные токены промпта (ключевые сущности вопроса). При галлюцинации — внимание диффузно.

```python
class AttentionAccumulator:
    """Собирает attention weights с последних N слоёв."""

    def attach(self, model, last_n_layers=4):
        for idx in range(len(model.model.layers) - last_n_layers,
                         len(model.model.layers)):
            def hook(module, inp, out, i=idx):
                # out[1] — attention weights если output_attentions=True
                if len(out) > 1 and out[1] is not None:
                    self.attn[i] = out[1].detach()  # [batch, heads, seq, seq]
            model.model.layers[idx].self_attn.register_forward_hook(hook)

def compute_attention_features(attn_dict, answer_start, prompt_len):
    """
    Для токенов ответа: насколько сильно внимание сконцентрировано
    на токенах промпта vs. на других токенах ответа (self-attention).
    """
    features = []
    for layer_idx, attn in attn_dict.items():
        # attn: [1, H, seq, seq]
        # Берём строки, соответствующие ответным токенам → столбцы промпта
        ans_to_prompt = attn[0, :, answer_start:, :answer_start]  # [H, ans, prompt]

        # Концентрация внимания (Gini или max/mean)
        attn_mean = ans_to_prompt.mean(dim=1)  # [H, prompt] — среднее по ответным токенам
        concentration = attn_mean.max(-1).values.mean().item()  # скаляр

        # Entropy по prompt-вниманию
        p = attn_mean + 1e-10
        p = p / p.sum(-1, keepdim=True)
        entropy = -(p * torch.log(p)).sum(-1).mean().item()

        features.extend([concentration, entropy])

    return np.array(features, dtype=np.float32)
```

---

### 2.6 Адаптивный каскад (Cascade Architecture)

**Ключевая идея для speed/accuracy trade-off:**

```
Input (prompt, answer)
      │
      ▼
┌─────────────┐  confidence > 0.9  ┌──────────────────┐
│   Tier-0    │──────────────────▶ │  Output directly │
│  < 1ms      │                    └──────────────────┘
│ Fast rules  │
└──────┬──────┘  uncertain
       │
       ▼
┌─────────────┐  confidence > 0.85 ┌──────────────────┐
│   Tier-1    │──────────────────▶ │  Output directly │
│  < 15ms     │                    └──────────────────┘
│  GBM + full │
│  features   │
└──────┬──────┘  still uncertain
       │
       ▼
┌─────────────┐
│   Tier-2    │──────────────────▶ Output
│  < 80ms     │
│  Attention  │
│  + MoE      │
└─────────────┘
```

**Преимущество:** Большинство примеров (~70%) решаются на Tier-1, что даёт среднее время < 20ms, а бюджет 500ms используется для сложных случаев.

---

## 3. Полная архитектура TruthForge

### 3.1 Признаковое пространство

| Группа | Размерность | Описание |
|---|---|---|
| Uncertainty (бейзлайн) | 12 | log-prob, entropy, top1/top5 |
| Internal scalars (бейзлайн) | 20 | нормы, logit-lens entropy |
| **Semantic drift** | 15 | cosine similarity между слоями |
| **Logit-lens trajectory** | 25 | entropy + switch_rate + monotonicity |
| **MoE routing entropy** | 12 | routing entropy по MoE-слоям |
| **Fact-token focused** | 12 | hidden states только фактических токенов |
| **Attention concentration** | 8 | концентрация внимания на промпте |
| Probe vec (PCA-128) | 128 | compressed hidden state |
| **Итого** | **~232** | vs. 76 в бейзлайне |

### 3.2 Классификатор

**Замена LogReg → LightGBM (или XGBoost):**

```python
from lightgbm import LGBMClassifier

clf = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight='balanced',   # важно для имбаланса
    scale_pos_weight=None,     # авто через class_weight
    random_state=42,
)
# GBM даёт ~3-5% PR-AUC прироста vs LogReg на нелинейных данных
```

**Почему GBM а не нейросеть:** Нейросеть потребует forward pass → засчитывается в overhead. GBM на 232 фичах работает < 2ms.

### 3.3 Стратегия обучения

**Нельзя:** Обучаться на preview-бенчмарке.

**Можно:** Собрать собственные данные.

#### Источники данных (без внешних API):

1. **WikiData + Wikidata SPARQL** (офлайн дамп):
   - Выгрузить триплеты fact: `(entity, property, value)`
   - Сгенерировать вопросы через шаблоны: «В каком году {entity} {property}?»
   - Использовать GigaChat3 для генерации ответов при разных температурах:
     - T=0 → вероятно верные ответы
     - T=1.5 → вероятно галлюцинации
   - Фильтровать через exact-match с WikiData-значением

2. **Russian Wikipedia** (офлайн дамп):
   - Извлечь первые параграфы статей (содержат фактические утверждения)
   - Создать QA-пары через вопросительные трансформации
   - Намеренно искажать факты (перемешать даты/имена) → негативные примеры

3. **TriviaQA / Natural Questions** (рус. переводы):
   - Уже размечены fact/no-fact
   - Дополнить GigaChat3-ответами

4. **Аугментация существующих данных:**
   - Замена числовых фактов на соседние (±1-2 года, ±10%) → надёжные галлюцинации
   - Back-translation для баланса классов

**Ожидаемый объём:** 50,000–100,000 примеров → достаточно для GBM.

---

## 4. Нестандартные гипотезы для проверки

### H1: "Эксперт-паника" в MoE-слоях

Гипотеза: Routing entropy резко возрастает именно на *фактических* токенах при галлюцинации. На служебных словах — одинакова.

**Эксперимент:** Сравнить routing entropy отдельно для: (a) числовых токенов, (b) токенов-имён, (c) предлогов/артиклей.

### H2: "Геометрический излом"

Гипотеза: В пространстве hidden states галлюцинации образуют «угол» между вектором промпта и ответа больший, чем правильные ответы.

**Метрика:** `angle = arccos(cosine_sim(h_prompt_last, h_answer_mean))` — угол между концом промпта и средним ответа.

### H3: Энтропийный "сюрприз" первого фактического токена

Гипотеза: Первый именованный фактический токен (например, «1856» или «Наполеон») — при галлюцинации имеет **ниже** ожидаемую энтропию, чем при правильном ответе. Парадоксально, но модель «уверенно галлюцинирует».

**Проверка:** Сравнить distribution entropy[первый факт-токен] для class=0 vs class=1.

### H4: Межслойный "шум" в последних 20% слоёв

Гипотеза: В глубоких слоях (слои 20-26 из 26 для GigaChat3) правильные ответы показывают *снижение* entropy, а галлюцинации — *нестабильность* (рост/падение без монотонности).

---

## 5. Roadmap реализации

### Фаза 1: Улучшение признаков на бейзлайне (1-2 часа)

- [ ] Подключить все 26 слоёв вместо 6
- [ ] Добавить semantic drift (cosine между слоями)
- [ ] Добавить switch_rate в logit-lens
- [ ] Заменить LogReg → LightGBM
- [ ] Ожидаемый прирост: +3-5% PR-AUC → ~0.80

### Фаза 2: MoE routing сигналы (2-3 часа)

- [ ] Исследовать архитектуру GigaChat3 (layer 26 unexpected = спец. выходной слой)
- [ ] Найти gate-модули в MoE-слоях
- [ ] Зарегистрировать хуки на routing scores
- [ ] Добавить MoE-признаки в классификатор
- [ ] Ожидаемый прирост: +2-4% PR-AUC → ~0.83

### Фаза 3: Fact-token фокусировка (1-2 часа)

- [ ] Реализовать токен-паттерн детектор (даты, числа, имена)
- [ ] Вычислять hidden state признаки раздельно: служебные vs. фактические токены
- [ ] Добавить отношение (fact_entropy / non_fact_entropy) как признак
- [ ] Ожидаемый прирост: +1-2% PR-AUC → ~0.85

### Фаза 4: Сбор данных и переобучение (3-4 часа)

- [ ] Выгрузить WikiData-дамп для русского языка
- [ ] Сгенерировать 50k QA-пар через GigaChat3
- [ ] Верифицировать через exact-match с WikiData
- [ ] Переобучить классификатор на полном датасете
- [ ] Ожидаемый прирост: +2-3% PR-AUC → ~0.87

### Фаза 5: Attention + адаптивный каскад (2-3 часа)

- [ ] Добавить attention concentration признаки
- [ ] Реализовать Tier-0/1/2 каскад
- [ ] Оптимизировать threshold между уровнями по скорости
- [ ] Финальная валидация на preview-бенчмарке

---

## 6. Пример кода — улучшенный классификатор

```python
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score

class TruthForgeClassifier:
    """Улучшенный детектор на базе GBM + расширенных признаков."""

    def __init__(self, n_pca_components: int = 128):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        self.pca = PCA(n_components=n_pca_components, random_state=42)
        self.scaler = StandardScaler()
        self.clf = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            class_weight='balanced',
            random_state=42,
            verbose=-1,
        )
        self.confidence_threshold_high = 0.9   # Tier-0 cutoff
        self.confidence_threshold_mid  = 0.85  # Tier-1 cutoff

    def build_feature_vector(self, features: dict) -> np.ndarray:
        """Собирает все признаки в один вектор."""
        probe_pca = self.pca.transform(features["probe_vec"].reshape(1, -1))

        parts = [
            probe_pca,                                    # 128
            features["uncertainty"].reshape(1, -1),       # 12
            features["internal_scalars"].reshape(1, -1),  # 20
            features["semantic_drift"].reshape(1, -1),    # 15
            features["logit_trajectory"].reshape(1, -1),  # 25
        ]

        if "moe_routing" in features:
            parts.append(features["moe_routing"].reshape(1, -1))

        if "fact_token_hidden" in features:
            parts.append(features["fact_token_hidden"].reshape(1, -1))

        if "attention_concentration" in features:
            parts.append(features["attention_concentration"].reshape(1, -1))

        return np.hstack(parts)

    def fit(self, features_list: list[dict], labels: np.ndarray):
        X = np.vstack([self.build_feature_vector(f) for f in features_list])
        X = self.scaler.fit_transform(X)
        self.clf.fit(X, labels)

    def predict_proba(self, features: dict) -> float:
        X = self.build_feature_vector(features)
        X = self.scaler.transform(X)
        return float(self.clf.predict_proba(X)[0, 1])


class TruthForgeCascade:
    """Адаптивный каскадный детектор."""

    def __init__(self, model, tokenizer, classifier: TruthForgeClassifier):
        self.model = model
        self.tokenizer = tokenizer
        self.clf = classifier

    def tier0_fast_filter(self, features: dict) -> float | None:
        """< 1ms. Возвращает None если нужен следующий уровень."""
        unc = features["uncertainty"]
        mean_lp = unc[0]   # mean log prob

        # Очень уверенный ответ (короткий, высокая вероятность) — вероятно не галлюцинация
        if mean_lp > -0.5 and unc[8] < 20:   # unc[8] = n_answer tokens
            return 0.1

        # Очень неуверенный ответ — вероятно галлюцинация
        if mean_lp < -3.5:
            return 0.85

        return None  # неопределено — идём на Tier-1

    def score(self, prompt: str, answer: str, use_attention: bool = False) -> dict:
        import time

        token_ids, answer_start = preprocess(self.tokenizer, prompt, answer)
        token_ids = token_ids.to(next(self.model.parameters()).device)

        # GigaChat forward (не учитывается в overhead)
        t_model_start = time.perf_counter()
        # ... forward pass с хуками ...
        t_model = time.perf_counter() - t_model_start

        # Tier-0: fast filter
        t_overhead_start = time.perf_counter()
        fast_result = self.tier0_fast_filter(features)

        if fast_result is not None:
            return {"proba": fast_result, "tier": 0,
                    "t_overhead_ms": (time.perf_counter() - t_overhead_start) * 1000}

        # Tier-1: full classifier
        proba = self.clf.predict_proba(features)

        if abs(proba - 0.5) > 0.35:  # уверен → выходим
            return {"proba": proba, "tier": 1,
                    "t_overhead_ms": (time.perf_counter() - t_overhead_start) * 1000}

        # Tier-2: attention features (если активировано и остался бюджет)
        if use_attention:
            attn_features = compute_attention_features(...)
            features["attention_concentration"] = attn_features
            proba = self.clf.predict_proba(features)

        return {"proba": proba, "tier": 2,
                "t_overhead_ms": (time.perf_counter() - t_overhead_start) * 1000}
```

---

## 7. Сравнение подходов

| Подход | PR-AUC (ожид.) | Overhead | Сложность |
|---|---|---|---|
| Бейзлайн (LogReg + 6 слоёв) | 0.76 | ~10ms | Низкая |
| + GBM + все слои + drift | 0.80 | ~15ms | Средняя |
| + MoE routing | 0.83 | ~18ms | Высокая |
| + Fact-token focus | 0.85 | ~20ms | Высокая |
| + Attention (Tier-2) | 0.87 | ~40ms avg | Высокая |
| + Большой датасет (WikiData) | 0.89+ | ~40ms avg | Очень высокая |

---

## 8. Риски и mitigation

| Риск | Mitigation |
|---|---|
| MoE gate не доступен через стандартный API | Изучить исходный код GigaChat3 и register_forward_hook на нужный модуль |
| Fact-token паттерны не покрывают все случаи | Дополнить regex + морфологический парсер (pymorphy3, offline) |
| GBM overfits на малых данных | Cross-validation + early stopping по PR-AUC |
| Attention hook требует `output_attentions=True` → медленнее | Включать только в Tier-2 и только для uncertain случаев |
| WikiData данные не совпадают с бенчмарком | Добавить mix из разных источников, не полагаться на один домен |

---

## 9. Финальные рекомендации

1. **Начать с GBM + расширенные признаки** — быстрый прирост за 2-3 часа
2. **MoE routing — главная нестандартная ставка** — потенциально даёт +3-5% только от этого
3. **Fact-token фокусировка** — простая в реализации, высокий impact
4. **Сбор данных** — самый долгий но самый надёжный способ обогнать конкурентов
5. **Каскад** — реализовать в конце для оптимизации скорости, не потеряв качество

> "The hallucination is not in the answer — it's in the model's uncertainty about its own knowledge."

---

*Документ создан для хакатона Guardian of Truth (Sber, 2026)*
