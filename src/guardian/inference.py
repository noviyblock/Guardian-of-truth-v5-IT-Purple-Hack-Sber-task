import time
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import CONFIG
from .utils import preprocess
from .features import FeatureAccumulatorV3
from .classifier import HallucinationClassifierV3
from .model_loader import load_model

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def detect_hallucination_score(prompt, response, model, tokenizer, accumulator, classifier):
    start_time = time.time()
    token_ids, ans_start = preprocess(tokenizer, prompt, response)
    token_ids = token_ids.to(device)
    with accumulator:
        with torch.no_grad():
            outputs = model(token_ids)
    feats = accumulator.compute_features(outputs.logits, token_ids, ans_start, tokenizer)
    del outputs
    score = classifier.predict_proba_single(feats) if feats is not None else 0.5
    elapsed = time.time() - start_time
    return score, elapsed

def score_private_benchmark(private_csv_path, output_csv_path):
    """Скоринг приватного теста."""
    if not os.path.exists(private_csv_path):
        print(f"File {private_csv_path} not found. Upload it to data/bench/")
        return

    df_private = pd.read_csv(private_csv_path)

    model, tokenizer = load_model()
    classifier = HallucinationClassifierV3.load(CONFIG['model_artifacts_path'])
    accumulator = FeatureAccumulatorV3(model, CONFIG['probe_layers'])

    scores = []
    times = []
    for _, row in tqdm(df_private.iterrows(), total=len(df_private)):
        score, elapsed = detect_hallucination_score(
            row['prompt'], row['model_answer'],
            model, tokenizer, accumulator, classifier
        )
        scores.append(score)
        times.append(elapsed)
        torch.cuda.empty_cache()

    df_private['score'] = scores
    if 'id' not in df_private.columns:
        df_private['id'] = range(len(df_private))
    df_private[['id', 'score']].to_csv(output_csv_path, index=False)
    print(f"Scores saved to {output_csv_path}")
    print(f"Time stats: mean {np.mean(times):.3f}s, max {np.max(times):.3f}s")

def evaluate_public_benchmark(public_csv_path):
    """Оценка PR-AUC на публичном бенчмарке."""
    if not os.path.exists(public_csv_path):
        print(f"Публичный бенчмарк не найден по пути: {public_csv_path}")
        return

    df_public = pd.read_csv(public_csv_path)
    required_cols = {'prompt', 'model_answer', 'is_hallucination'}
    if not required_cols.issubset(df_public.columns):
        print(f"В файле отсутствуют нужные колонки. Ожидаются: {required_cols}")
        return

    model, tokenizer = load_model()
    classifier = HallucinationClassifierV3.load(CONFIG['model_artifacts_path'])
    accumulator = FeatureAccumulatorV3(model, CONFIG['probe_layers'])

    y_true = []
    y_pred = []
    times = []

    print("Вычисление предсказаний для публичного бенчмарка...")
    for _, row in tqdm(df_public.iterrows(), total=len(df_public)):
        score, elapsed = detect_hallucination_score(
            row['prompt'], row['model_answer'],
            model, tokenizer, accumulator, classifier
        )
        y_pred.append(score)
        y_true.append(row['is_hallucination'])
        times.append(elapsed)
        torch.cuda.empty_cache()

    from sklearn.metrics import average_precision_score
    prauc = average_precision_score(y_true, y_pred)
    print(f"\n✅ PR-AUC на публичном бенчмарке: {prauc:.4f}")
    print(f"Среднее время обработки: {np.mean(times):.3f} сек, макс: {np.max(times):.3f} сек")