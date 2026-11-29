"""Image inference for the three deployed SOHAS classifiers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Callable

import cv2
import joblib
import numpy as np

from skimage.feature import hog

from scripts.build_resized_branches import direct, padded
from scripts.predict_rf import CLASSES, HOG_CONFIG, extract_hog

LOGGER = logging.getLogger(__name__)

CLASS_NAMES = {
    "billete": "Tiền giấy",
    "knife": "Dao",
    "monedero": "Ví tiền",
    "pistol": "Súng ngắn",
    "smartphone": "Điện thoại",
    "tarjeta": "Thẻ ngân hàng",
}


@dataclass(frozen=True)
class ModelSpec:
    path: Path
    branch: str
    local_resize: bool = False


@dataclass(frozen=True)
class Prediction:
    class_name: str
    score: float
    is_probability: bool
    distribution: tuple[tuple[str, float], ...]


def deployed_models(root: Path) -> dict[str, ModelSpec]:
    """Deploy one saved pipeline per algorithm, never train in the app."""
    return {
        "SVM": ModelSpec(root / "outputs/svm/rbf_svc_direct_model.joblib", "direct"),
        "KNN": ModelSpec(root / "outputs/knn_direct/knn_direct_best.joblib", "direct", local_resize=True),
        "Random Forest": ModelSpec(root / "outputs/rf/rf_padding_model.joblib", "padding"),
    }


def decode_image(contents: bytes) -> np.ndarray:
    if not contents:
        raise ValueError("File ảnh rỗng. Hãy chọn ảnh JPG hoặc PNG khác.")
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Không đọc được ảnh. Hãy chọn file JPG hoặc PNG hợp lệ.")
    return image


def class_name(label) -> str:
    """Training labels are normally integer IDs; also accept named classes."""
    if isinstance(label, (str, np.str_)) and label in CLASS_NAMES:
        return str(label)
    if isinstance(label, (int, np.integer)) and 0 <= int(label) < len(CLASSES):
        return CLASSES[int(label)]
    raise ValueError(f"Nhãn không thuộc bộ dữ liệu SOHAS: {label!r}")


def predict_features(model, features: np.ndarray) -> Prediction:
    predicted = class_name(model.predict(features)[0])
    labels = [class_name(label) for label in model.classes_]
    is_probability = hasattr(model, "predict_proba")
    if is_probability:
        scores = np.asarray(model.predict_proba(features)[0])
    else:
        scores = np.asarray(model.decision_function(features)[0])
    if scores.ndim != 1 or len(scores) != len(labels):
        raise ValueError("Điểm dự đoán không khớp với các lớp của model.")
    distribution = tuple(sorted(zip(labels, map(float, scores)), key=lambda item: item[1], reverse=True))
    return Prediction(
        class_name=predicted,
        score=float(scores[labels.index(predicted)]),
        is_probability=is_probability,
        distribution=distribution,
    )


def compare_image(
    image: np.ndarray,
    models: dict[str, ModelSpec],
    load_model: Callable = joblib.load,
) -> dict[str, Prediction | str]:
    """A missing/broken model must not prevent the others from predicting."""
    results: dict[str, Prediction | str] = {}
    features: dict[tuple[str, bool], np.ndarray] = {}
    for name, spec in models.items():
        if not spec.path.is_file():
            results[name] = f"Thiếu file model: {spec.path}"
            continue
        try:
            model = load_model(spec.path)
            feature_key = (spec.branch, spec.local_resize)
            if feature_key not in features:
                if spec.local_resize:
                    # Local KNN training upscales with Cubic; Kaggle SVM/RF use Linear.
                    resize = direct if spec.branch == "direct" else padded
                    resized, _ = resize(image, 224)
                    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    features[feature_key] = hog(gray, **HOG_CONFIG).astype(np.float32).reshape(1, -1)
                else:
                    features[feature_key] = extract_hog(image, spec.branch)
            results[name] = predict_features(model, features[feature_key])
        except Exception as error:
            LOGGER.exception("Inference failed for %s (%s)", name, spec.path)
            results[name] = f"Không chạy được model: {type(error).__name__}: {error}"
    return results
