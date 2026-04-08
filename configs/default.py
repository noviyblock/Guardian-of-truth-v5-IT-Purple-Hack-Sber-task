# configs/default.py
CONFIG = {
    "model_dir": "ai-sage/GigaChat3-10B-A1.8B-bf16",
    "bench_path": "data/bench/knowledge_bench_public.csv",
    "train_data_path": "data/train/train_dataset.csv",
    "output_dir": "outputs",
    "probe_layers": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25],
    "pca_components": 128,
    "torch_dtype": "bfloat16",  # float16 для T4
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
