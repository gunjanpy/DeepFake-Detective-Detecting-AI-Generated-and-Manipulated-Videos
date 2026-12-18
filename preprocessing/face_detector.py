from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


class FaceDetector:
    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.exists():
            raise RuntimeError("OpenCV Haar Cascade data is unavailable.")
        self.detector = cv2.CascadeClassifier(str(cascade_path))
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def detect_faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        if image is None or image.size == 0:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(32, 32),
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def crop_faces(
        self,
        image: np.ndarray,
        margin: float = 0.15,
    ) -> list[np.ndarray]:
        height, width = image.shape[:2]
        crops = []
        for x, y, w, h in self.detect_faces(image):
            x_margin = int(w * margin)
            y_margin = int(h * margin)
            x1 = max(0, x - x_margin)
            y1 = max(0, y - y_margin)
            x2 = min(width, x + w + x_margin)
            y2 = min(height, y + h + y_margin)
            crop = image[y1:y2, x1:x2]
            if crop.size:
                crops.append(crop)
        return crops

    def draw_faces(
        self,
        image: np.ndarray,
        boxes: Iterable[tuple[int, int, int, int]],
    ) -> np.ndarray:
        annotated = image.copy()
        for x, y, w, h in boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 255), 2)
        return annotated
