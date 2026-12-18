from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EXTRACTED_FRAMES_DIR = OUTPUTS_DIR / "extracted_frames"
REPORTS_DIR = OUTPUTS_DIR / "reports"

IMAGE_SIZE = (128, 128)
INPUT_SHAPE = (*IMAGE_SIZE, 3)
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
FRAME_INTERVAL = 30
MAX_FRAMES = 30
FACE_MARGIN = 0.15

CLASS_NAMES = ("REAL", "FAKE")
REAL_CLASS_INDEX = 0
FAKE_CLASS_INDEX = 1

for directory in (
    SAVED_MODELS_DIR,
    EXTRACTED_FRAMES_DIR,
    REPORTS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
