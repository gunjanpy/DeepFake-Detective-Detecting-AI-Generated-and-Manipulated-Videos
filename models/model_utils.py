from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import BATCH_SIZE, DATASET_DIR, IMAGE_SIZE


def validate_dataset_directory(dataset_dir: str | Path = DATASET_DIR) -> dict:
    dataset_dir = Path(dataset_dir)
    required_splits = ("train", "validation", "test")
    required_classes = ("real", "fake")
    counts = {}

    for split in required_splits:
        split_dir = dataset_dir / split
        counts[split] = {}
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Missing dataset split '{split}'. Expected: {split_dir}"
            )
        for class_name in required_classes:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing class directory '{class_name}' in split '{split}': {class_dir}"
                )
            image_count = sum(
                1
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
                }
            )
            counts[split][class_name] = image_count
    return counts


def create_data_generators(
    dataset_dir: str | Path = DATASET_DIR,
    image_size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
):
    counts = validate_dataset_directory(dataset_dir)
    dataset_dir = Path(dataset_dir)
    train_augmented = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.10,
        horizontal_flip=True,
        brightness_range=(0.85, 1.15),
    )
    validation_normalized = ImageDataGenerator(rescale=1.0 / 255.0)

    train = train_augmented.flow_from_directory(
        dataset_dir / "train",
        target_size=image_size,
        batch_size=batch_size,
        class_mode="binary",
        shuffle=True,
    )
    validation = validation_normalized.flow_from_directory(
        dataset_dir / "validation",
        target_size=image_size,
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False,
    )
    test = validation_normalized.flow_from_directory(
        dataset_dir / "test",
        target_size=image_size,
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False,
    )
    if train.samples == 0 or validation.samples == 0 or test.samples == 0:
        raise ValueError(
            "One or more dataset splits contain no images. "
            f"Dataset counts: {counts}"
        )
    return train, validation, test


def default_callbacks(saved_model_path: str | Path) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(saved_model_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
        tf.keras.callbacks.CSVLogger(str(Path(saved_model_path).with_suffix(".csv"))),
    ]
