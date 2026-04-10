import torch

CONFIG = {
    "hf_model_id": "ai-sage/GigaChat3-10B-A1.8B-bf16",
    "bench_path": "data/bench/knowledge_bench_private_scores.csv",
    "train_data_path": "data/train/train_dataset.csv",
    "features_path": "data/train/train_features.npz",
    "model_artifacts_path": "model/guardian_artifacts_improved.pkl",
    "probe_layers": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25],
    "pca_components": 128,
    "torch_dtype": torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16,
    "lgbm_params": {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    },
}

if torch.cuda.is_available():
    if 'T4' in torch.cuda.get_device_name(0):
        CONFIG['torch_dtype'] = torch.float16