"""
generate_train_data.py — полный pipeline генерации тренировочного датасета

Шаг 1: Загрузка вопросов из WikiOmnia + SberQuAD
Шаг 2: Генерация ответов через GigaChat
Шаг 3: Автоматическая разметка (gold_answer vs model_answer)
Шаг 4: Извлечение фичей (hidden states, logits)

Выход:
  - data/train/train_dataset.csv   — текстовый датасет (prompt, model_answer, gold_answer, is_hallucination)
  - data/train/train_features.npz  — числовые фичи для классификатора
"""
import argparse
import gc
import os
import re
import ast

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.guardian.features import FeatureAccumulatorV2, preprocess


# ============================================================
# Шаг 1: Загрузка и подготовка вопросов
# ============================================================
def load_qa_sources(sberquad_path, wikiomnia_path, num_sberquad=1500, num_wikiomnia=3500, seed=42):
    """
    Загружает QA-пары из двух источников и объединяет.
    Стратегия: 3500 WikiOmnia + 1500 SberQuAD = 5000 пар.
    """
    dfs = []

    # --- WikiOmnia ---
    if os.path.exists(wikiomnia_path):
        wo = pd.read_csv(wikiomnia_path)
        if 'question' in wo.columns and 'answer' in wo.columns:
            wo_clean = wo[['question', 'answer']].rename(
                columns={'question': 'prompt', 'answer': 'gold_answer'}
            )
        else:
            wo_clean = wo.iloc[:, :2]
            wo_clean.columns = ['prompt', 'gold_answer']
        
        # Фильтры качества
        wo_clean = wo_clean.dropna()
        wo_clean = wo_clean[wo_clean['gold_answer'].str.len().between(1, 100)]
        wo_clean = wo_clean[wo_clean['prompt'].str.len() >= 10]
        wo_clean = wo_clean[wo_clean['prompt'].str.contains(r'\?', na=False)]  # только вопросы
        
        if len(wo_clean) > num_wikiomnia:
            wo_clean = wo_clean.sample(n=num_wikiomnia, random_state=seed)
        
        wo_clean['source'] = 'wikiomnia'
        dfs.append(wo_clean)
        print(f"  WikiOmnia: {len(wo_clean)} QA pairs")

    # --- SberQuAD ---
    if os.path.exists(sberquad_path):
        sq = pd.read_csv(sberquad_path)
        
        # SberQuAD может иметь разные форматы колонок
        if 'question' in sq.columns:
            prompt_col = 'question'
        else:
            prompt_col = sq.columns[0]
        
        # Извлечение ответа (может быть JSON строка)
        if 'answer_text' in sq.columns:
            answer_col = 'answer_text'
            sq_clean = sq[[prompt_col, answer_col]].rename(
                columns={prompt_col: 'prompt', answer_col: 'gold_answer'}
            )
        elif 'answers' in sq.columns:
            def extract_answer(x):
                try:
                    if isinstance(x, str):
                        x = ast.literal_eval(x)
                    if isinstance(x, dict):
                        texts = x.get('text', [])
                        return texts[0] if isinstance(texts, list) and texts else str(texts)
                    if isinstance(x, list) and len(x) > 0:
                        return str(x[0])
                except:
                    pass
                return str(x)[:100]
            
            sq_clean = pd.DataFrame({
                'prompt': sq[prompt_col],
                'gold_answer': sq['answers'].apply(extract_answer)
            })
        else:
            sq_clean = sq.iloc[:, :2]
            sq_clean.columns = ['prompt', 'gold_answer']
        
        # Фильтры
        sq_clean = sq_clean.dropna()
        sq_clean = sq_clean[sq_clean['gold_answer'].str.len().between(1, 100)]
        sq_clean = sq_clean[sq_clean['prompt'].str.len() >= 10]
        # Дедупликация вопросов
        sq_clean = sq_clean.drop_duplicates(subset='prompt')
        
        if len(sq_clean) > num_sberquad:
            sq_clean = sq_clean.sample(n=num_sberquad, random_state=seed)
        
        sq_clean['source'] = 'sberquad'
        dfs.append(sq_clean)
        print(f"  SberQuAD: {len(sq_clean)} QA pairs")

    if not dfs:
        raise FileNotFoundError("No QA sources found! Run scripts/install.sh first.")

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle
    
    print(f"  Total: {len(combined)} QA pairs")
    return combined


# ============================================================
# Шаг 2: Генерация ответов GigaChat
# ============================================================
def generate_answer(model, tokenizer, prompt, max_new_tokens=256):
    """Генерирует ответ GigaChat на вопрос."""
    messages = [{"role": "user", "content": prompt}]
    input_enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        tokenize=True, return_tensors="pt"
    )
    if isinstance(input_enc, dict):
        input_ids = input_enc["input_ids"]
    else:
        input_ids = input_enc
    
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=1.0,
        )

    new_tokens = output_ids[0, input_ids.shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()


# ============================================================
# Шаг 3: Автоматическая разметка
# ============================================================
def check_hallucination(model_answer, gold_answer):
    """
    Сравнивает ответ модели с правильным ответом.
    Returns: True = галлюцинация, False = корректный ответ.
    """
    ma = model_answer.lower().strip()
    ga = gold_answer.lower().strip()

    # Пустой ответ модели = галлюцинация
    if not ma:
        return True

    # Прямое вхождение gold answer в model answer
    if ga in ma:
        return False

    # Числовая проверка: все числа из gold_answer есть в model_answer
    ga_nums = re.findall(r'\d+', ga)
    if ga_nums:
        ma_nums = re.findall(r'\d+', ma)
        if all(n in ma_nums for n in ga_nums):
            return False

    # Проверка по словам (для коротких ответов из 1-2 слов)
    ga_words = set(ga.split())
    ma_words = set(ma.split())
    if len(ga_words) <= 3 and ga_words.issubset(ma_words):
        return False

    return True


# ============================================================
# Шаг 4: Извлечение фичей
# ============================================================
def extract_features_for_row(accumulator, model, tokenizer, prompt, answer, device):
    """Извлекает фичи для одной пары (prompt, answer)."""
    token_ids, ans_start = preprocess(tokenizer, prompt, answer)
    token_ids = token_ids.to(device)

    with accumulator:
        with torch.no_grad():
            outputs = model(token_ids)

    feats = accumulator.compute_features(
        outputs.logits, token_ids, ans_start, tokenizer=tokenizer
    )
    del outputs
    return feats


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Generate training dataset for Guardian of Truth")
    parser.add_argument('--model_dir', required=True, help='Path to GigaChat3-10B')
    parser.add_argument('--sberquad_path', default='data/train/sberquad_raw.csv')
    parser.add_argument('--wikiomnia_path', default='data/train/wikiomnia_raw.csv')
    parser.add_argument('--output_dir', default='data/train')
    parser.add_argument('--num_sberquad', type=int, default=1500)
    parser.add_argument('--num_wikiomnia', type=int, default=3500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--torch_dtype', default='bfloat16')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    probe_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25]

    # ---- Шаг 1: Загрузка вопросов ----
    print("=" * 60)
    print("  Шаг 1: Загрузка QA-источников")
    print("=" * 60)
    qa_df = load_qa_sources(
        args.sberquad_path, args.wikiomnia_path,
        args.num_sberquad, args.num_wikiomnia, args.seed
    )

    # ---- Загрузка модели ----
    print("\nLoading GigaChat model...")
    dtype = torch.bfloat16 if args.torch_dtype == 'bfloat16' else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, device_map='auto', torch_dtype=dtype, trust_remote_code=True
    )
    model.eval()
    device = next(model.parameters()).device
    print(f"  Model loaded on {device}")

    # ---- Шаг 2 + 3 + 4: Генерация + разметка + фичи (в одном цикле) ----
    print("=" * 60)
    print("  Шаг 2-4: Генерация ответов + разметка + фичи")
    print("=" * 60)

    accumulator = FeatureAccumulatorV2(model, probe_layers)
    
    results = []
    unc_list, int_list = [], []
    p1_list, p2_list, p3_list = [], [], []
    label_list = []
    errors = 0

    for i, (_, row) in enumerate(tqdm(qa_df.iterrows(), total=len(qa_df), desc="pipeline")):
        try:
            # Шаг 2: Генерация ответа
            model_answer = generate_answer(model, tokenizer, row['prompt'])

            # Шаг 3: Разметка
            is_hall = check_hallucination(model_answer, row['gold_answer'])

            # Сохраняем текст
            results.append({
                'prompt': row['prompt'],
                'model_answer': model_answer,
                'gold_answer': row['gold_answer'],
                'is_hallucination': is_hall,
                'source': row.get('source', 'unknown'),
            })

            # Шаг 4: Фичи
            feats = extract_features_for_row(
                accumulator, model, tokenizer,
                row['prompt'], model_answer, device
            )

            if (i + 1) % 20 == 0:
                torch.cuda.empty_cache()

            if feats is None:
                errors += 1
                continue

            unc_list.append(feats["uncertainty"])
            int_list.append(feats["internal_scalars"])
            p1_list.append(feats["probe_prompt_last"])
            p2_list.append(feats["probe_answer_mean"])
            p3_list.append(feats["probe_mid_mean"])
            label_list.append(int(is_hall))

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"\n  Error row {i}: {e}")

        # Промежуточное сохранение каждые 500
        if (i + 1) % 500 == 0:
            _save_intermediate(results, args.output_dir)
            gc.collect()

    # ---- Сохранение ----
    print("\n" + "=" * 60)
    print("  Сохранение результатов")
    print("=" * 60)

    # Текстовый датасет
    results_df = pd.DataFrame(results)
    text_path = os.path.join(args.output_dir, 'train_dataset.csv')
    results_df.to_csv(text_path, index=False)

    n_hall = results_df['is_hallucination'].sum()
    n_correct = len(results_df) - n_hall
    print(f"  Text dataset: {text_path}")
    print(f"    Total:          {len(results_df)}")
    print(f"    Корректных:     {n_correct} ({n_correct/len(results_df):.1%})")
    print(f"    Галлюцинаций:   {n_hall} ({n_hall/len(results_df):.1%})")
    print(f"    Errors:         {errors}")

    # По источникам
    if 'source' in results_df.columns:
        print(f"\n  По источникам:")
        for src, grp in results_df.groupby('source'):
            print(f"    {src}: {len(grp)} samples, "
                  f"hallucination rate {grp['is_hallucination'].mean():.1%}")

    # Числовые фичи
    features = {
        "uncertainty_X": np.stack(unc_list).astype(np.float32),
        "internal_scalar_X": np.stack(int_list).astype(np.float32),
        "probe_prompt_last": np.stack(p1_list).astype(np.float32),
        "probe_answer_mean": np.stack(p2_list).astype(np.float32),
        "probe_mid_mean": np.stack(p3_list).astype(np.float32),
        "labels": np.array(label_list, dtype=np.int32),
    }
    feat_path = os.path.join(args.output_dir, 'train_features.npz')
    np.savez_compressed(feat_path, **features)
    print(f"\n  Features: {feat_path}")
    print(f"    Samples with features: {len(label_list)}")
    print(f"    Uncertainty shape:     {features['uncertainty_X'].shape}")
    print(f"    Internal shape:        {features['internal_scalar_X'].shape}")
    print(f"    Probe shape:           {features['probe_prompt_last'].shape}")

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


def _save_intermediate(results, output_dir):
    """Промежуточное сохранение на случай крэша."""
    pd.DataFrame(results).to_csv(
        os.path.join(output_dir, 'train_dataset_partial.csv'), index=False
    )


if __name__ == '__main__':
    main()
