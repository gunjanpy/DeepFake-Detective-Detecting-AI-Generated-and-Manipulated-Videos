import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from config import DATASET_DIR, OUTPUTS_DIR
from evaluation.metrics import calculate_metrics
from evaluation.visualizations import (
    save_confusion_matrix,
    save_roc_curve,
)
from models.model_utils import create_data_generators
from models.predict import find_trained_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained DeepFake Detective model.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    from tensorflow.keras.models import load_model

    model_path = find_trained_model(args.model)
    model = load_model(model_path)
    _, _, test = create_data_generators(
        args.dataset,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
    )
    y_score = model.predict(test, verbose=0).reshape(-1)
    y_true = test.classes
    metrics = calculate_metrics(y_true, y_score)

    output_dir = args.output / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = model_path.stem
    save_confusion_matrix(metrics.confusion_matrix, output_dir, model_name)
    save_roc_curve(y_true, y_score, output_dir, model_name)

    metrics_path = output_dir / f"{model_name}_metrics.json"
    metrics_path.write_text(json.dumps(asdict(metrics), indent=2))
    print(json.dumps(asdict(metrics), indent=2))
    print(f"Saved evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
