"""
score_private.py — скоринг приватного теста

Вход:  knowledge_bench_private.csv (prompt, response)
Выход: knowledge_bench_private_scores.csv (prompt, response, score)
"""
import argparse
import gc
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.guardian.features import FeatureAccumulatorV2, preprocess
from src.guardian.classifier import HallucinationClassifierV2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private_path', required=True)
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--artifacts_path', required=True)
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--torch_dtype', default='bfloat16')
    args = parser.parse_args()

    # Load classifier
    print("Loading classifier...")
    with open(args.artifacts_path, 'rb') as f:
        artifacts = pickle.load(f)
    clf = HallucinationClassifierV2(pca_components=artifacts['pca_components'])
    clf.clf = artifacts['classifier']
    clf.scaler = artifacts['scaler']
    clf.pca1 = artifacts['pca1']
    clf.pca2 = artifacts['pca2']
    clf.pca3 = artifacts['pca3']
    clf.use_lgbm = artifacts['use_lgbm']
    config = artifacts['config']

    # Load model
    print("Loading GigaChat...")
    dtype = torch.bfloat16 if args.torch_dtype == 'bfloat16' else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, device_map='auto', torch_dtype=dtype, trust_remote_code=True
    )
    model.eval()
    device = next(model.parameters()).device

    # Load data
    df = pd.read_csv(args.private_path)
    ans_col = 'response' if 'response' in df.columns else 'model_answer'
    print(f"Private test: {len(df)} samples, answer col: '{ans_col}'")

    # Score
    accumulator = FeatureAccumulatorV2(model, config['probe_layers'])
    scores = []
    t_overheads = []

    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="scoring")):
        try:
            token_ids, ans_start = preprocess(tokenizer, row['prompt'], row[ans_col])
            token_ids = token_ids.to(device)

            # Forward (not counted)
            with accumulator:
                with torch.no_grad():
                    outputs = model(token_ids)

            # Overhead (counted)
            t1 = time.perf_counter()
            feats = accumulator.compute_features(outputs.logits, token_ids, ans_start, tokenizer)
            del outputs
            if (i + 1) % 20 == 0:
                torch.cuda.empty_cache()

            if feats is None:
                scores.append(0.5)
                t_overheads.append(0)
                continue

            prob = clf.predict_proba_single(feats)
            t_overhead = time.perf_counter() - t1
            scores.append(prob)
            t_overheads.append(t_overhead * 1000)

        except Exception as e:
            print(f"  Error row {i}: {e}")
            scores.append(0.5)
            t_overheads.append(0)

    # Save
    df_out = df.copy()
    df_out['score'] = scores
    df_out.to_csv(args.output_path, index=False)

    print(f"\nDone! Saved to {args.output_path}")
    print(f"  Overhead mean: {np.mean(t_overheads):.1f} ms")
    print(f"  Overhead p99:  {np.percentile(t_overheads, 99):.1f} ms")
    print(f"  {'PASS' if np.percentile(t_overheads, 99) < 500 else 'FAIL'}: p99 < 500ms")


if __name__ == '__main__':
    main()
