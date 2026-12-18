from pathlib import Path
from typing import Iterable

import numpy as np
import tensorflow as tf

from config import SAVED_MODELS_DIR


class ModelNotTrainedError(RuntimeError):
    pass


def find_trained_model(model_path: str | Path | None = None) -> Path:
    if model_path:
        path = Path(model_path)
        if not path.exists():
            raise ModelNotTrainedError(
                f"Configured model does not exist: {path}. Train a model first."
            )
        return path

    for filename in ("mobilenet_v2.keras", "custom_cnn.keras"):
        candidate = SAVED_MODELS_DIR / filename
        if candidate.exists():
            return candidate
    raise ModelNotTrainedError(
        "No trained model was found in saved_models. "
        "Run: python models/train_model.py --model both"
    )


def load_model(model_path: str | Path | None = None) -> tuple[tf.keras.Model, Path]:
    path = find_trained_model(model_path)
    model = tf.keras.models.load_model(path)
    return model, path


def predict_faces(
    model: tf.keras.Model,
    faces: Iterable[np.ndarray],
) -> list[float]:
    batch = np.asarray(list(faces), dtype=np.float32)
    if batch.size == 0:
        return []
    predictions = model.predict(batch, verbose=0).reshape(-1)
    return [float(value) for value in predictions]


def aggregate_frame_predictions(fake_scores: Iterable[float]) -> dict:
    scores = np.asarray(list(fake_scores), dtype=np.float32)
    if scores.size == 0:
        raise ValueError("No face predictions are available.")

    mean_fake_probability = float(scores.mean())
    mean_real_probability = 1.0 - mean_fake_probability
    threshold = 0.5
    overall = "FAKE" if mean_fake_probability >= threshold else "REAL"
    return {
        "overall": overall,
        "fake_probability": mean_fake_probability,
        "real_probability": mean_real_probability,
        "threshold": threshold,
        "frame_predictions": [float(score) for score in scores],
        "suspicious_frames": int(np.sum(scores >= threshold)),
    }
