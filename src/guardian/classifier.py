import pickle
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from .config import CONFIG

class HallucinationClassifierV3:
    def __init__(self, pca_components=128):
        self.pca_components = pca_components
        self.pca1 = PCA(n_components=pca_components, random_state=42)
        self.pca2 = PCA(n_components=pca_components, random_state=42)
        self.pca3 = PCA(n_components=pca_components, random_state=42)
        self.scaler = StandardScaler()
        self.clf = None
        self.use_lgbm = False

    def _build_X(self, data, fit=False):
        if fit:
            p1 = self.pca1.fit_transform(data["probe_prompt_last"])
            p2 = self.pca2.fit_transform(data["probe_answer_mean"])
            p3 = self.pca3.fit_transform(data["probe_mid_mean"])
        else:
            p1 = self.pca1.transform(data["probe_prompt_last"])
            p2 = self.pca2.transform(data["probe_answer_mean"])
            p3 = self.pca3.transform(data["probe_mid_mean"])
        X = np.hstack([p1, p2, p3, data["internal_scalar_X"], data["uncertainty_X"]])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data, lgbm_params=None):
        y = data["labels"]
        X = self._build_X(data, fit=True)
        X = self.scaler.fit_transform(X)
        params = lgbm_params or CONFIG['lgbm_params']
        self.clf = lgb.LGBMClassifier(**params, is_unbalance=True, random_state=42, verbose=-1, n_jobs=-1)
        self.clf.fit(X, y)
        self.use_lgbm = True

    def predict_proba_batch(self, data):
        X = self._build_X(data, fit=False)
        X = self.scaler.transform(X)
        return self.clf.predict_proba(X)[:, 1]

    def predict_proba_single(self, features):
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

    def save(self, path):
        artifacts = {
            "clf": self.clf,
            "scaler": self.scaler,
            "pca1": self.pca1,
            "pca2": self.pca2,
            "pca3": self.pca3,
            "pca_components": self.pca_components,
            "use_lgbm": self.use_lgbm
        }
        with open(path, 'wb') as f:
            pickle.dump(artifacts, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            artifacts = pickle.load(f)
        obj = cls(pca_components=artifacts['pca_components'])
        obj.clf = artifacts['clf']
        obj.scaler = artifacts['scaler']
        obj.pca1 = artifacts['pca1']
        obj.pca2 = artifacts['pca2']
        obj.pca3 = artifacts['pca3']
        obj.use_lgbm = artifacts['use_lgbm']
        return obj