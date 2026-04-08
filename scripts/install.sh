#!/bin/bash
set -e
echo "=== Guardian of Truth v3: Install ==="

echo "[1/3] Python dependencies..."
pip install -q -r requirements.txt

echo "[2/3] Downloading GigaChat3-10B (if needed)..."
MODEL_DIR="model/GigaChat3-10B-A1.8B-bf16"
if [ ! -d "$MODEL_DIR" ]; then
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('ai-sage/GigaChat3-10B-A1.8B-bf16', local_dir='$MODEL_DIR')
"
else
    echo "  Model exists, skipping."
fi

echo "[3/3] Downloading QA datasets..."
python -c "
from datasets import load_dataset
import pandas as pd

# SberQuAD
ds = load_dataset('kuznetsoffandrey/sberquad', split='train')
ds.to_pandas().to_csv('data/train/sberquad_raw.csv', index=False)
print(f'  SberQuAD: {len(ds)} rows')

# WikiOmnia filtered (10K sample)
ds2 = load_dataset('RussianNLP/wikiomnia', 'ruT5_large_filtered', split='train', streaming=True)
rows = []
for i, row in enumerate(ds2):
    if i >= 10000: break
    rows.append({'question': row['question'], 'answer': row['answer']})
pd.DataFrame(rows).to_csv('data/train/wikiomnia_raw.csv', index=False)
print(f'  WikiOmnia: {len(rows)} rows')
"
echo "=== Done ==="
