"""Central configuration. Everything can be overridden with environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("LABELASSIST_DATA", "data")).resolve()
IMAGES_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "labelassist.db"
WEIGHTS_DIR = DATA_DIR / "weights"


os.environ.setdefault("HF_HOME", str(WEIGHTS_DIR / "hf"))
os.environ.setdefault("TORCH_HOME", str(WEIGHTS_DIR / "torch"))


FAKE_MODELS = os.environ.get("LABELASSIST_FAKE_MODELS") == "1"


SAM_MODEL_ID = os.environ.get("LABELASSIST_SAM_ID", "facebook/sam-vit-base")


OPEN_VOCAB_ID = os.environ.get("LABELASSIST_OPEN_VOCAB_ID", "IDEA-Research/grounding-dino-tiny")


FINETUNED_DETECTOR_PATH = Path(
    os.environ.get("LABELASSIST_FINETUNED", str(WEIGHTS_DIR / "detector_finetuned.pt"))
)

DEVICE = os.environ.get("LABELASSIST_DEVICE", "auto")  # auto | cpu | cuda


MAX_DETECTIONS = int(os.environ.get("LABELASSIST_MAX_DETECTIONS", "300"))


AGNOSTIC_CLASS = os.environ.get("LABELASSIST_AGNOSTIC_CLASS") or None

FRONTEND_DIR = Path(
    os.environ.get("LABELASSIST_FRONTEND", Path(__file__).resolve().parents[2] / "frontend")
)

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
