import json
import requests
import pandas as pd
import numpy as np
from datasets import load_dataset

def load_wikiomnia_direct(sample_size=3500):
    url = "https://huggingface.co/datasets/RussianNLP/wikiomnia/resolve/main/dummy/wikiomnia_ruT5_filtered/wikiomnia_ruT5_filtered_train.json"
    rows = []
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        for i, line in enumerate(response.iter_lines(decode_unicode=True)):
            if i >= sample_size:
                break
            if not line:
                continue
            try:
                row = json.loads(line)
                q = row.get('question', '')
                a = row.get('answer', '')
                if q and a and 1 <= len(str(a)) <= 100 and '?' in str(q):
                    rows.append({'prompt': str(q).strip(), 'gold_answer': str(a).strip(), 'source': 'wikiomnia'})
            except:
                continue
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"WikiOmnia error: {e}")
        return pd.DataFrame()

def extract_sberquad_answer(answers):
    try:
        texts = answers.get('text', [])
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        if isinstance(texts, (list, tuple)) and len(texts) > 0:
            return str(texts[0]).strip()
        return None
    except:
        return None

def load_qa_sources_fixed(num_sberquad=1500, num_wikiomnia=3500, seed=42):
    dfs = []
    print("Loading WikiOmnia...")
    wo = load_wikiomnia_direct(num_wikiomnia)
    if not wo.empty:
        dfs.append(wo)
        print(f"WikiOmnia: {len(wo)} samples")

    print("Loading SberQuAD...")
    try:
        sq = load_dataset('kuznetsoffandrey/sberquad', split='train').to_pandas()
        sq['gold_answer'] = sq['answers'].apply(extract_sberquad_answer)
        sq = sq.rename(columns={'question': 'prompt'})
        sq_clean = sq.dropna(subset=['prompt', 'gold_answer'])[['prompt', 'gold_answer']].copy()
        sq_clean = sq_clean[sq_clean['gold_answer'].str.len().between(1, 100)]
        sq_clean = sq_clean[sq_clean['prompt'].str.len() >= 10]
        sq_clean = sq_clean.drop_duplicates(subset='prompt')
        if len(sq_clean) > num_sberquad:
            sq_clean = sq_clean.sample(n=num_sberquad, random_state=seed)
        sq_clean['source'] = 'sberquad'
        dfs.append(sq_clean)
        print(f"SberQuAD: {len(sq_clean)} samples")
    except Exception as e:
        print(f"SberQuAD error: {e}")

    if not dfs:
        raise ValueError("No data loaded")

    combined = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"Total: {len(combined)} samples")
    return combined