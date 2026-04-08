#!/bin/bash
set -e
echo "=== Guardian of Truth v3: Train ==="

echo "[1/2] Generating training dataset + features..."
python src/guardian/generate_train_data.py \
    --model_dir model/GigaChat3-10B-A1.8B-bf16 \
    --sberquad_path data/train/sberquad_raw.csv \
    --wikiomnia_path data/train/wikiomnia_raw.csv \
    --output_dir data/train \
    --num_sberquad 1500 \
    --num_wikiomnia 3500

echo "[2/2] Training classifier..."
python src/guardian/train_classifier.py \
    --features_path data/train/train_features.npz \
    --output_path model/guardian_v3_artifacts.pkl \
    --eval_bench_path data/bench/knowledge_bench_public.csv \
    --model_dir model/GigaChat3-10B-A1.8B-bf16

echo "=== Done ==="
