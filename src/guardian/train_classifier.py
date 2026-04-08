"""
train_classifier.py — обучение LightGBM из сохранённых фичей

Вход:  data/train/train_features.npz
Выход: model/guardian_v3_artifacts.pkl
"""
import argparse
import gc
import os
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.guardian.classifier import HallucinationClassifierV2
from src.guardian.features import FeatureAccumulatorV2, preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features_path', required=True)
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--eval_bench_path', default=None, help='Public bench for eval only')
    parser.add_argument('--model_dir', default=None, help='GigaChat path (for bench eval)')
    parser.add_argument('--pca_components', type=int, default=128)
    args = parser.parse_args()

    print("Loading features...")
    data = dict(np.load(args.features_path))
    print(f"  Samples: {len(data['labels'])}")
    print(f"  Hallucinations: {data['labels'].sum()} ({data['labels'].mean():.1%})")

    # Grid search
    print("\nGrid search...")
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
        {"n_estimators": 1000, "max_depth": 6, "learning_rate": 0.01, "num_leaves": 31,
         "min_child_samples": 10, "subsample": 0.9, "colsample_bytree": 0.9,
         "reg_alpha": 0.01, "reg_lambda": 0.1},
    ]

    best_prauc = 0
    best_clf = None
    best_params = None

    for i, params in enumerate(param_grid):
        clf = HallucinationClassifierV2(pca_components=args.pca_components)
        clf.fit(data, lgbm_params=params)
        proba = clf.predict_proba_batch(data)
        prauc = average_precision_score(data['labels'], proba)
        marker = " *** BEST" if prauc > best_prauc else ""
        print(f"  [{i+1}/{len(param_grid)}] Train PR-AUC={prauc:.4f}  "
              f"trees={params['n_estimators']} depth={params['max_depth']}{marker}")
        if prauc > best_prauc:
            best_prauc = prauc
            best_clf = clf
            best_params = params

    print(f"\nBest train PR-AUC: {best_prauc:.4f}")

    # Save
    config = {
        "probe_layers": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25],
        "pca_components": args.pca_components,
    }
    artifacts = {
        "classifier": best_clf.clf,
        "scaler": best_clf.scaler,
        "pca1": best_clf.pca1,
        "pca2": best_clf.pca2,
        "pca3": best_clf.pca3,
        "pca_components": best_clf.pca_components,
        "use_lgbm": best_clf.use_lgbm,
        "config": config,
        "best_params": best_params,
    }
    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    with open(args.output_path, 'wb') as f:
        pickle.dump(artifacts, f)
    print(f"Saved to {args.output_path}")

    # Eval on bench (optional)
    if args.eval_bench_path and args.model_dir:
        print(f"\nEvaluating on bench: {args.eval_bench_path}")
        evaluate_on_bench(best_clf, config, args.eval_bench_path, args.model_dir)


def evaluate_on_bench(clf, config, bench_path, model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    df = pd.read_csv(bench_path)
    print(f"  Bench: {len(df)} samples")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, device_map='auto', torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model.eval()
    device = next(model.parameters()).device

    accumulator = FeatureAccumulatorV2(model, config['probe_layers'])
    scores, labels = [], []

    for _, row in __import__('tqdm').tqdm(df.iterrows(), total=len(df), desc="bench"):
        try:
            token_ids, ans_start = preprocess(tokenizer, row['prompt'], row['model_answer'])
            token_ids = token_ids.to(device)
            with accumulator:
                with torch.no_grad():
                    outputs = model(token_ids)
            feats = accumulator.compute_features(outputs.logits, token_ids, ans_start, tokenizer)
            del outputs
            torch.cuda.empty_cache()
            if feats:
                scores.append(clf.predict_proba_single(feats))
                labels.append(int(row['is_hallucination']))
        except:
            continue

    prauc = average_precision_score(labels, scores)
    print(f"  Bench PR-AUC: {prauc:.4f}")
    del model; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
