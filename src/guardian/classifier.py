"""
classifier.py — Классификатор галлюцинаций

LightGBM + PCA + StandardScaler
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression


class HallucinationClassifierV2:
    """
    Классификатор галлюцинаций.
    - PCA на 3 типа probe-векторов
    - StandardScaler
    - LightGBM (fallback: LogisticRegression)
    """
    def __init__(self, pca_components=128):
        self.pca_components = pca_components
        self.pca1 = PCA(n_components=pca_components, random_state=42)
        self.pca2 = PCA(n_components=pca_components, random_state=42)
        self.pca3 = PCA(n_components=pca_components, random_state=42)
        self.scaler = StandardScaler()
        self.clf = None
        self.use_lgbm = False

    def _build_X(self, data, fit=False):
        """Собирает матрицу фичей: PCA(probes) + internal + uncertainty."""
        if fit:
            p1 = self.pca1.fit_transform(data["probe_prompt_last"])
            p2 = self.pca2.fit_transform(data["probe_answer_mean"])
            p3 = self.pca3.fit_transform(data["probe_mid_mean"])
        else:
            p1 = self.pca1.transform(data["probe_prompt_last"])
            p2 = self.pca2.transform(data["probe_answer_mean"])
            p3 = self.pca3.transform(data["probe_mid_mean"])

        X = np.hstack([p1, p2, p3, data["internal_scalar_X"], data["uncertainty_X"]])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X

    def fit(self, data, lgbm_params=None):
        """Обучает классификатор."""
        y = data["labels"]
        X = self._build_X(data, fit=True)
        X = self.scaler.fit_transform(X)

        print(f"  Feature matrix: {X.shape}")

        # Пробуем LightGBM
        try:
            import lightgbm as lgb
            
            params = lgbm_params or {
                "n_estimators": 500,
                "max_depth": 6,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
            }
            
            self.clf = lgb.LGBMClassifier(
                **params,
                is_unbalance=True,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )
            self.clf.fit(X, y)
            self.use_lgbm = True
            print(f"  Trained: LightGBM ({params['n_estimators']} trees)")
            
        except ImportError:
            print("  LightGBM not found, using LogisticRegression")
            self.clf = LogisticRegression(
                C=1.0, max_iter=3000, class_weight="balanced", random_state=42
            )
            self.clf.fit(X, y)
            self.use_lgbm = False

    def predict_proba_batch(self, data):
        """Вероятности для батча."""
        X = self._build_X(data, fit=False)
        X = self.scaler.transform(X)
        return self.clf.predict_proba(X)[:, 1]

    def predict_proba_single(self, features):
        """Вероятность для одного примера."""
        data = {
            "probe_prompt_last": features["probe_prompt_last"].reshape(1, -1),
            "probe_answer_mean": features["probe_answer_mean"].reshape(1, -1),
            "probe_mid_mean": features["probe_mid_mean"].reshape(1, -1),
            "internal_scalar_X": features["internal_scalars"].reshape(1, -1),
            "uncertainty_X": features["uncertainty"].reshape(1, -1),
        }
        X = self._build_X(data, fit=False)
        X = self.scaler.transform(X)
        return float(self.clf.predict_proba(X)[0, 1])


print("HallucinationClassifierV2 ready")
