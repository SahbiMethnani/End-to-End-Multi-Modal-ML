import hashlib
import hmac
import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

from showroom_app.config import (
    ARABIC_MODEL_DIR,
    BASE_DIR,
    IMAGE_MODEL_DIR,
    MODEL_HASHES_PATH,
    NUMERIC_MODEL_DIR,
    SPAM_MODEL_DIR,
)

class ScratchLinearRegression:
    """Fallback / compatible class so joblib can unpickle models saved in __main__."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        lr: float | None = None,
        epochs: int | None = None,
        fit_intercept: bool = True,
    ):
        self.learning_rate = float(lr if lr is not None else learning_rate)
        self.n_iters = int(epochs if epochs is not None else n_iters)
        self.fit_intercept = bool(fit_intercept)
        self.weights = None
        self.coef_ = None
        self.bias = 0.0
        self.intercept_ = 0.0

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        n_samples, n_features = X_arr.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        use_intercept = bool(getattr(self, "fit_intercept", True))
        step_lr = float(getattr(self, "learning_rate", 0.01))
        iters = max(1, int(getattr(self, "n_iters", 1000)))

        for _ in range(iters):
            y_pred = X_arr @ self.weights + (self.bias if use_intercept else 0.0)
            error = y_pred - y_arr
            dw = (X_arr.T @ error) / max(1, n_samples)
            self.weights -= step_lr * dw
            if use_intercept:
                db = float(np.mean(error))
                self.bias -= step_lr * db

        self.coef_ = self.weights
        self.intercept_ = self.bias
        return self

    def _get_weights_and_bias(self):
        if getattr(self, "coef_", None) is not None:
            w = np.asarray(self.coef_, dtype=float).reshape(-1)
        elif getattr(self, "weights", None) is not None:
            w = np.asarray(self.weights, dtype=float).reshape(-1)
        else:
            w = None

        if getattr(self, "intercept_", None) is not None:
            b = float(np.asarray(self.intercept_).reshape(-1)[0])
        elif getattr(self, "bias", None) is not None:
            b = float(np.asarray(self.bias).reshape(-1)[0])
        else:
            b = 0.0
        return w, b

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        w, b = self._get_weights_and_bias()
        if w is None:
            raise ValueError("ScratchLinearRegression has no trained weights loaded.")
        use_intercept = bool(getattr(self, "fit_intercept", True))
        return X_arr @ w + (b if use_intercept else 0.0)

    def get_params(self, deep: bool = True):
        return {
            "learning_rate": float(getattr(self, "learning_rate", 0.01)),
            "n_iters": int(getattr(self, "n_iters", 1000)),
            "fit_intercept": bool(getattr(self, "fit_intercept", True)),
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


def _safe_load_joblib(path: Path, artifacts: dict, key: str):
    if not path.exists():
        artifacts["errors"].append(f"Missing model artifact: `{path.name}`")
        return None
    if path.is_symlink():
        artifacts["errors"].append(f"Refusing symbolic-link model artifact: `{path.name}`")
        return None
    try:
        with MODEL_HASHES_PATH.open("r", encoding="utf-8-sig") as manifest_file:
            hashes = json.load(manifest_file)
        relative_path = path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
        expected_hash = hashes.get(relative_path)
        if not isinstance(expected_hash, str):
            artifacts["errors"].append(f"No trusted hash for model artifact: `{path.name}`")
            return None
        digest = hashlib.sha256()
        with path.open("rb") as artifact_file:
            for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if not hmac.compare_digest(digest.hexdigest(), expected_hash.lower()):
            artifacts["errors"].append(f"Integrity check failed for model artifact: `{path.name}`")
            return None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        artifacts["errors"].append(f"Could not verify model artifact `{path.name}`: {type(exc).__name__}")
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        artifacts["errors"].append(f"Failed loading model artifact `{path.name}`: {type(exc).__name__}")
        return None


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def _safe_predict_classifier(model, X):
    """Handles scikit-learn version mismatches such as missing 'multi_class' on older LogisticRegression pickles."""
    try:
        pred_idx = int(model.predict(X)[0])
        probs = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X)[0]
            except AttributeError as exc:
                if "multi_class" not in str(exc):
                    raise
                if hasattr(model, "decision_function"):
                    dec = np.asarray(model.decision_function(X), dtype=float)
                    if dec.ndim == 1:
                        p1 = 1.0 / (1.0 + np.exp(-dec[0]))
                        probs = np.array([1.0 - p1, p1], dtype=float)
                    else:
                        probs = _softmax(dec)[0]
        return pred_idx, probs
    except AttributeError as exc:
        if "multi_class" in str(exc) and hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            intercept = np.asarray(getattr(model, "intercept_", 0.0), dtype=float)
            scores = np.asarray(X, dtype=float) @ coef.T + intercept
            if scores.ndim == 1 or scores.shape[1] == 1:
                s = float(np.asarray(scores).reshape(-1)[0])
                p1 = 1.0 / (1.0 + np.exp(-s))
                probs = np.array([1.0 - p1, p1], dtype=float)
                classes = getattr(model, "classes_", [0, 1])
                pred_idx = int(classes[1 if p1 >= 0.5 else 0])
                return pred_idx, probs
            probs = _softmax(scores)[0]
            classes = getattr(model, "classes_", np.arange(len(probs)))
            pred_idx = int(classes[int(np.argmax(probs))])
            return pred_idx, probs
        raise


@st.cache_resource(show_spinner="Loading Flower Image Classification artifacts...")
def load_flower_artifacts():
    artifacts = {"errors": [], "bundle": None, "config": None}
    bundle = _safe_load_joblib(IMAGE_MODEL_DIR / "flower_models.joblib", artifacts, "bundle")
    cfg = _safe_load_joblib(IMAGE_MODEL_DIR / "config.joblib", artifacts, "config")

    if not isinstance(bundle, dict):
        bundle = {}

    if "scaler" not in bundle or bundle["scaler"] is None:
        bundle["scaler"] = _safe_load_joblib(IMAGE_MODEL_DIR / "scaler.joblib", artifacts, "scaler")
    if "pca" not in bundle or bundle["pca"] is None:
        bundle["pca"] = _safe_load_joblib(IMAGE_MODEL_DIR / "pca.joblib", artifacts, "pca")
    if "pca_knn" not in bundle or bundle["pca_knn"] is None:
        bundle["pca_knn"] = _safe_load_joblib(IMAGE_MODEL_DIR / "pca_knn.joblib", artifacts, "pca_knn")
    if "pca_km" not in bundle or bundle["pca_km"] is None:
        bundle["pca_km"] = _safe_load_joblib(IMAGE_MODEL_DIR / "pca_kmeans.joblib", artifacts, "pca_km")
    if "lr" not in bundle or bundle["lr"] is None:
        bundle["lr"] = _safe_load_joblib(IMAGE_MODEL_DIR / "logistic_regression_best.joblib", artifacts, "lr")
    if "knn" not in bundle or bundle["knn"] is None:
        bundle["knn"] = _safe_load_joblib(IMAGE_MODEL_DIR / "knn_best.joblib", artifacts, "knn")
    if "kmeans" not in bundle or bundle["kmeans"] is None:
        bundle["kmeans"] = _safe_load_joblib(IMAGE_MODEL_DIR / "kmeans_best.joblib", artifacts, "kmeans")

    merged_cfg = {}
    if isinstance(cfg, dict):
        merged_cfg.update(cfg)
    for k in ("display_names", "img_size", "cluster_to_label"):
        if k in bundle and bundle[k] is not None:
            merged_cfg[k] = bundle[k]

    if "display_names" not in merged_cfg:
        merged_cfg["display_names"] = ["sunflower", "passionflower", "petunia"]
    if "img_size" not in merged_cfg:
        merged_cfg["img_size"] = 64
    if "cluster_to_label" in merged_cfg and isinstance(merged_cfg["cluster_to_label"], dict):
        merged_cfg["cluster_to_label"] = {
            int(c): int(lbl) for c, lbl in merged_cfg["cluster_to_label"].items()
        }

    artifacts["bundle"] = bundle
    artifacts["config"] = merged_cfg
    return artifacts


@st.cache_resource(show_spinner="Loading Car Price Prediction models...")
def load_car_artifacts():
    artifacts = {"errors": [], "models": {}}
    model_specs = [
        ("lr_scratch", NUMERIC_MODEL_DIR / "lr_scratch_model.joblib"),
        ("lr_sklearn", NUMERIC_MODEL_DIR / "lr_sklearn_model.joblib"),
        ("knn_sklearn", NUMERIC_MODEL_DIR / "knn_sklearn_model.joblib"),
    ]
    for key, path in model_specs:
        loaded = _safe_load_joblib(path, artifacts, key)
        if loaded is not None:
            if key == "lr_scratch" and not isinstance(loaded, dict) and hasattr(loaded, "predict"):
                loaded = {"model": loaded, "model_name": "Linear Regression (From Scratch)"}
            artifacts["models"][key] = loaded
    return artifacts


@st.cache_resource(show_spinner="Loading English Spam Detection models...")
def load_spam_artifacts():
    artifacts = {"errors": [], "vectorizer": None, "svm": None, "lr": None}
    artifacts["vectorizer"] = _safe_load_joblib(
        SPAM_MODEL_DIR / "tfidf_vectorizer.joblib", artifacts, "vectorizer"
    )
    artifacts["svm"] = _safe_load_joblib(
        SPAM_MODEL_DIR / "linear_svm_best.joblib", artifacts, "svm"
    )
    artifacts["lr"] = _safe_load_joblib(
        SPAM_MODEL_DIR / "logistic_regression_best.joblib", artifacts, "lr"
    )
    return artifacts


@st.cache_resource(show_spinner="Loading Arabic Sentiment Analysis model...")
def load_arabic_artifacts():
    artifacts = {"errors": [], "vectorizer": None, "svm": None}
    artifacts["vectorizer"] = _safe_load_joblib(
        ARABIC_MODEL_DIR / "tfidf_vectorizer.joblib", artifacts, "vectorizer"
    )
    artifacts["svm"] = _safe_load_joblib(
        ARABIC_MODEL_DIR / "linear_svm.joblib", artifacts, "svm"
    )
    return artifacts
