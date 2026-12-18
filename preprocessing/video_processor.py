from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from config import FACE_MARGIN, FRAME_INTERVAL, MAX_FRAMES
from preprocessing.face_detector import FaceDetector
from preprocessing.frame_extractor import extract_frames, validate_video
from preprocessing.image_preprocessor import resize_and_normalize


class ProcessedVideo(NamedTuple):
    faces: list[np.ndarray]
    frame_images: list[np.ndarray]
    face_boxes: list[list[tuple[int, int, int, int]]]
    metadata: dict


def process_video(
    video_path: str | Path,
    image_size: tuple[int, int] = (128, 128),
    frame_interval: int = FRAME_INTERVAL,
    max_frames: int = MAX_FRAMES,
) -> ProcessedVideo:
    validate_video(video_path)
    detector = FaceDetector()
    raw_frames, metadata = extract_frames(video_path, frame_interval, max_frames)
    face_images = []
    frame_images = []
    face_boxes = []

    for frame in raw_frames:
        boxes = detector.detect_faces(frame)
        face_boxes.append(boxes)
        frame_images.append(frame)
        for crop in detector.crop_faces(frame, margin=FACE_MARGIN):
            face_images.append(resize_and_normalize(crop, image_size))

    return ProcessedVideo(
        faces=face_images,
        frame_images=frame_images,
        face_boxes=face_boxes,
        metadata=metadata,
    )
