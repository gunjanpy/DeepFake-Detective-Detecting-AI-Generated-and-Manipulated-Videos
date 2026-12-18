from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def resize_and_normalize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty image.")
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def load_image(path: str | Path, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return resize_and_normalize(image, size)


def preprocess_images(
    images: Iterable[np.ndarray], size: tuple[int, int]
) -> np.ndarray:
    processed = [resize_and_normalize(image, size) for image in images]
    if not processed:
        return np.empty((0, size[1], size[0], 3), dtype=np.float32)
    return np.stack(processed)
