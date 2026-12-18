from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def validate_video(path: str | Path) -> Path:
    video_path = Path(path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{video_path.suffix}'. "
            f"Use: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
        )
    return video_path


def extract_frames(
    video_path: str | Path,
    frame_interval: int = 30,
    max_frames: int = 30,
) -> tuple[list[np.ndarray], dict]:
    video_path = validate_video(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open the video: {video_path}")

    metadata = {
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }

    frames = []
    frame_index = 0
    while len(frames) < max_frames:
        success, frame = capture.read()
        if not success:
            break
        if frame_index % frame_interval == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_index += 1
    capture.release()
    return frames, metadata
