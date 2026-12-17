import cv2
import numpy as np
from PIL import Image

from showroom_app.utils.artifacts import _safe_predict_classifier

def _center_crop(img_float_rgb: np.ndarray) -> np.ndarray:
    h, w = img_float_rgb.shape[:2]
    return img_float_rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]


def _hsv_hist(img_float_rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    img_u8 = np.clip(img_float_rgb * 255.0, 0, 255).astype("uint8")
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)
    ranges = [(0, 180), (0, 256), (0, 256)]
    h = np.concatenate(
        [np.histogram(hsv[:, :, i], bins=bins, range=ranges[i])[0] for i in range(3)]
    ).astype("float32")
    total = h.sum()
    return h / total if total > 0 else h


def _rgb_hist(img_float_rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    h = np.concatenate(
        [np.histogram(img_float_rgb[:, :, i], bins=bins, range=(0.0, 1.0))[0] for i in range(3)]
    ).astype("float32")
    total = h.sum()
    return h / total if total > 0 else h


def extract_flower_features(pil_image: Image.Image, img_size: int = 64) -> np.ndarray:
    rgb_u8 = cv2.resize(np.array(pil_image.convert("RGB")), (img_size, img_size))
    img_norm = rgb_u8.astype("float32") / 255.0
    cropped = _center_crop(img_norm)
    feat = np.concatenate([_hsv_hist(cropped, bins=16), _rgb_hist(cropped, bins=16)])
    return feat.reshape(1, -1)


def predict_flower_all_models(pil_image: Image.Image, artifacts: dict) -> dict:
    bundle = artifacts["bundle"]
    cfg = artifacts["config"]
    img_size = int(cfg.get("img_size", 64))
    display_names = cfg.get("display_names", ["sunflower", "passionflower", "petunia"])
    cluster_to_label = cfg.get("cluster_to_label", {})

    raw_feat = extract_flower_features(pil_image, img_size=img_size)
    out = {
        "raw_shape": raw_feat.shape,
        "knn": None,
        "lr": None,
        "kmeans": None,
    }

    scaler = bundle.get("scaler")
    scaled_feat = scaler.transform(raw_feat) if scaler is not None else None

    try:
        knn_model = bundle.get("knn")
        pca_knn = bundle.get("pca_knn")
        if knn_model is None:
            out["knn"] = {"status": "error", "message": "KNN model (`knn_best.joblib`) is unavailable."}
        elif scaled_feat is None:
            out["knn"] = {"status": "error", "message": "Scaler (`scaler.joblib`) is unavailable."}
        else:
            x_knn = pca_knn.transform(scaled_feat) if pca_knn is not None else scaled_feat
            pred_idx, p = _safe_predict_classifier(knn_model, x_knn)
            label = display_names[pred_idx] if pred_idx < len(display_names) else str(pred_idx)
            probs_dict = None
            conf_val = None
            if p is not None:
                classes = getattr(knn_model, "classes_", np.arange(len(p)))
                probs_dict = {
                    (display_names[int(c)] if int(c) < len(display_names) else str(c)): float(val)
                    for c, val in zip(classes, p)
                }
                conf_val = float(np.max(p))
            out["knn"] = {
                "status": "ok",
                "model_name": "K-Nearest Neighbors (KNN)",
                "label": label,
                "confidence": conf_val,
                "probs": probs_dict,
                "pca_dims": x_knn.shape[1],
            }
    except Exception as exc:
        out["knn"] = {"status": "error", "message": f"KNN inference error: {exc}"}

    try:
        lr_model = bundle.get("lr")
        pca_lr = bundle.get("pca")
        if lr_model is None:
            out["lr"] = {
                "status": "error",
                "message": "Logistic Regression model (`logistic_regression_best.joblib`) is unavailable.",
            }
        elif scaled_feat is None:
            out["lr"] = {"status": "error", "message": "Scaler (`scaler.joblib`) is unavailable."}
        else:
            x_lr = pca_lr.transform(scaled_feat) if pca_lr is not None else scaled_feat
            pred_idx, p = _safe_predict_classifier(lr_model, x_lr)
            label = display_names[pred_idx] if pred_idx < len(display_names) else str(pred_idx)
            probs_dict = None
            conf_val = None
            if p is not None:
                classes = getattr(lr_model, "classes_", np.arange(len(p)))
                probs_dict = {
                    (display_names[int(c)] if int(c) < len(display_names) else str(c)): float(val)
                    for c, val in zip(classes, p)
                }
                conf_val = float(np.max(p))
            out["lr"] = {
                "status": "ok",
                "model_name": "Logistic Regression",
                "label": label,
                "confidence": conf_val,
                "probs": probs_dict,
                "pca_dims": x_lr.shape[1],
            }
    except Exception as exc:
        out["lr"] = {"status": "error", "message": f"Logistic Regression inference error: {exc}"}

    try:
        km_model = bundle.get("kmeans")
        pca_km = bundle.get("pca_km")
        if km_model is None:
            out["kmeans"] = {
                "status": "error",
                "message": "KMeans model (`kmeans_best.joblib`) is unavailable.",
            }
        else:
            sqrt_feat = np.sqrt(np.clip(raw_feat, 0.0, None))
            x_km = pca_km.transform(sqrt_feat) if pca_km is not None else sqrt_feat
            cluster_id = int(km_model.predict(x_km)[0])
            mapped_label = None
            if isinstance(cluster_to_label, dict) and cluster_id in cluster_to_label:
                lbl_idx = int(cluster_to_label[cluster_id])
                if 0 <= lbl_idx < len(display_names):
                    mapped_label = display_names[lbl_idx]
            out["kmeans"] = {
                "status": "ok",
                "model_name": "K-Means Clustering (Unsupervised)",
                "cluster": cluster_id,
                "mapped_label": mapped_label,
                "pca_dims": x_km.shape[1],
            }
    except Exception as exc:
        out["kmeans"] = {"status": "error", "message": f"KMeans inference error: {exc}"}

    return out
