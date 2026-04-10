import os
import gc
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import average_precision_score

from .config import CONFIG
from .utils import check_hallucination, preprocess
from .features import FeatureAccumulatorV3
from .classifier import HallucinationClassifierV3
from .model_loader import load_model, generate_answer
from .data_loader import load_qa_sources_fixed

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def generate_training_data():
    """Генерирует датасет и признаки для обучения, если они ещё не существуют."""
    if os.path.exists(CONFIG['features_path']) and os.path.exists(CONFIG['train_data_path']):
        print(f"Found existing features at {CONFIG['features_path']}")
        print(f"Found existing dataset at {CONFIG['train_data_path']}")
        print("Skipping generation and using saved data.")
        return

    print("No precomputed features found. Starting generation pipeline...")
    qa_df = load_qa_sources_fixed(num_sberquad=1500, num_wikiomnia=3500, seed=42)

    model, tokenizer = load_model()
    accumulator = FeatureAccumulatorV3(model, CONFIG['probe_layers'])

    results = []
    unc_list, int_list, p1_list, p2_list, p3_list, label_list = [], [], [], [], [], []

    CHECKPOINT_EVERY = 100
    for i, (_, row) in enumerate(tqdm(qa_df.iterrows(), total=len(qa_df))):
        try:
            model_answer = generate_answer(model, tokenizer, row['prompt'])
            if not model_answer:
                continue
            is_hall = check_hallucination(model_answer, row['gold_answer'])
            results.append({
                'prompt': row['prompt'],
                'model_answer': model_answer,
                'gold_answer': row['gold_answer'],
                'is_hallucination': is_hall,
                'source': row.get('source', 'unknown')
            })

            token_ids, ans_start = preprocess(tokenizer, row['prompt'], model_answer)
            token_ids = token_ids.to(device)
            start_time = time.time()
            with accumulator:
                with torch.no_grad():
                    outputs = model(token_ids)
            feats = accumulator.compute_features(outputs.logits, token_ids, ans_start, tokenizer=tokenizer)
            elapsed = time.time() - start_time
            if elapsed > 0.5:
                print(f"Warning: sample {i} took {elapsed:.2f}s")
            del outputs

            if feats is not None:
                unc_list.append(feats["uncertainty"])
                int_list.append(feats["internal_scalars"])
                p1_list.append(feats["probe_prompt_last"])
                p2_list.append(feats["probe_answer_mean"])
                p3_list.append(feats["probe_mid_mean"])
                label_list.append(int(is_hall))

            if (i + 1) % CHECKPOINT_EVERY == 0:
                torch.cuda.empty_cache()
                gc.collect()
                pd.DataFrame(results).to_csv('data/train/train_dataset_checkpoint.csv', index=False)
                np.savez_compressed('data/train/train_features_checkpoint.npz',
                                    uncertainty_X=np.stack(unc_list),
                                    internal_scalar_X=np.stack(int_list),
                                    probe_prompt_last=np.stack(p1_list),
                                    probe_answer_mean=np.stack(p2_list),
                                    probe_mid_mean=np.stack(p3_list),
                                    labels=np.array(label_list))

        except Exception as e:
            print(f"Error at {i}: {e}")
            continue

    if len(label_list) > 0:
        pd.DataFrame(results).to_csv(CONFIG['train_data_path'], index=False)
        np.savez_compressed(CONFIG['features_path'],
                            uncertainty_X=np.stack(unc_list).astype(np.float32),
                            internal_scalar_X=np.stack(int_list).astype(np.float32),
                            probe_prompt_last=np.stack(p1_list).astype(np.float32),
                            probe_answer_mean=np.stack(p2_list).astype(np.float32),
                            probe_mid_mean=np.stack(p3_list).astype(np.float32),
                            labels=np.array(label_list, dtype=np.int32))
        print(f"Dataset saved: {len(label_list)} samples, {sum(label_list)} hallucinations")
    else:
        print("No features extracted")

def train_classifier():
    """Обучает классификатор галлюцинаций, если модель ещё не обучена."""
    if os.path.exists(CONFIG['model_artifacts_path']):
        print(f"✅ Found existing model artifacts at {CONFIG['model_artifacts_path']}")
        print("Skipping training. Delete the file if you want to retrain.")
        return

    print("No precomputed model found. Starting training...")
    data = dict(np.load(CONFIG['features_path']))

    param_grid = [
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "num_leaves": 15,
         "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8,
         "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05, "num_leaves": 31,
         "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8,
         "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 700, "max_depth": 8, "learning_rate": 0.03, "num_leaves": 63,
         "min_child_samples": 5, "subsample": 0.8, "colsample_bytree": 0.7,
         "reg_alpha": 0.05, "reg_lambda": 0.5},
    ]

    best_prauc = 0
    best_clf = None
    best_params = None

    for i, params in enumerate(param_grid):
        clf = HallucinationClassifierV3(pca_components=CONFIG['pca_components'])
        clf.fit(data, lgbm_params=params)
        proba = clf.predict_proba_batch(data)
        prauc = average_precision_score(data['labels'], proba)
        print(f"Params {i+1}: PR-AUC={prauc:.4f}")
        if prauc > best_prauc:
            best_prauc = prauc
            best_clf = clf
            best_params = params

    best_clf.save(CONFIG['model_artifacts_path'])
    print(f"Best model saved. PR-AUC={best_prauc:.4f}")