"""Pre-download all pretrained weights into data/weights (run once, needs internet).

    python scripts/download_weights.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import config  # noqa: E402  (sets HF_HOME / TORCH_HOME)

config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading SAM:", config.SAM_MODEL_ID)
from transformers import SamModel, SamProcessor  # noqa: E402

SamProcessor.from_pretrained(config.SAM_MODEL_ID)
SamModel.from_pretrained(config.SAM_MODEL_ID)

print("Downloading open-vocabulary detector:", config.OPEN_VOCAB_ID)
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: E402

AutoProcessor.from_pretrained(config.OPEN_VOCAB_ID)
AutoModelForZeroShotObjectDetection.from_pretrained(config.OPEN_VOCAB_ID)

print("Downloading Faster R-CNN (COCO, start point for the optional custom model)")
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2  # noqa: E402

fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
print("Done. Weights are in", config.WEIGHTS_DIR)
