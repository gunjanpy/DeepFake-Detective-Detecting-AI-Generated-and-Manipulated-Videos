import argparse
import json
from pathlib import Path

from config import (
    BATCH_SIZE,
    EPOCHS,
    IMAGE_SIZE,
    SAVED_MODELS_DIR,
)
from models.cnn_model import build_custom_cnn, build_mobilenet_v2
from models.model_utils import create_data_generators, default_callbacks


def parse_args():
    parser = argparse.ArgumentParser(description="Train DeepFake Detective models.")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parents[1] / "dataset")
    parser.add_argument("--model", choices=("custom", "mobilenet", "both"), default="mobilenet")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE[0])
    parser.add_argument("--fine-tune", action="store_true")
    return parser.parse_args()


def train_one(name: str, model, train, validation, epochs: int, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{name}.keras"
    history = model.fit(
        train,
        validation_data=validation,
        epochs=epochs,
        callbacks=default_callbacks(model_path),
    )
    history_path = output_dir / f"{name}_history.json"
    history_path.write_text(json.dumps(history.history, indent=2))
    model.save(model_path)
    return model_path


def main():
    args = parse_args()
    train, validation, test = create_data_generators(
        args.dataset,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
    )
    del test
    input_shape = (args.image_size, args.image_size, 3)

    if args.model in ("custom", "both"):
        train_one(
            "custom_cnn",
            build_custom_cnn(input_shape),
            train,
            validation,
            args.epochs,
            SAVED_MODELS_DIR,
        )
        train.reset()

    if args.model in ("mobilenet", "both"):
        train_one(
            "mobilenet_v2",
            build_mobilenet_v2(input_shape, fine_tune=args.fine_tune),
            train,
            validation,
            args.epochs,
            SAVED_MODELS_DIR,
        )


if __name__ == "__main__":
    main()
