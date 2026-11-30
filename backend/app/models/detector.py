"""Object detector used for automatic pre-labeling.

Default: torchvision Faster R-CNN (ResNet-50-FPN v2) pretrained on COCO (80 classes).
If data/weights/detector_finetuned.pt exists (made by scripts/finetune_detector.py from your own
corrected annotations) it is used instead - this is the 'assistance improves over time' loop.

References:
  Ren et al., "Faster R-CNN", NeurIPS 2015.
  Li et al., "Benchmarking Detection Transfer Learning with Vision Transformers", 2021 (v2 recipe).
"""
import threading
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor


class TorchvisionDetector:
    def __init__(self, device: str, finetuned_path: Path | None = None, use_finetuned: bool = True, max_detections: int | None = None):
        from .. import config

        self.device = device
        max_det = max_detections or config.MAX_DETECTIONS
        self._lock = threading.Lock()
        if use_finetuned and finetuned_path is not None and Path(finetuned_path).exists():
            ckpt = torch.load(finetuned_path, map_location="cpu")
            self.categories = ckpt["categories"]  # index 0 is '__background__'
            model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_score_thresh=0.05, box_detections_per_img=max_det)
            in_f = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_f, len(self.categories))
            model.load_state_dict(ckpt["state_dict"])
            self.name = "finetuned"
        else:
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05, box_detections_per_img=max_det)
            self.categories = list(weights.meta["categories"])
            self.name = "coco-pretrained"
        self.model = model.to(device).eval()

    @torch.no_grad()
    def predict(self, image_path, score_thresh: float = 0.5):
        """Returns [{'label': str, 'score': float, 'bbox': [x, y, w, h]}] in pixels."""
        image = Image.open(image_path).convert("RGB")
        with self._lock:
            out = self.model([to_tensor(image).to(self.device)])[0]
        dets = []
        for (x0, y0, x1, y1), lab, sc in zip(out["boxes"].cpu().tolist(), out["labels"].cpu().tolist(), out["scores"].cpu().tolist()):
            if sc >= score_thresh:
                dets.append({"label": self.categories[lab], "score": float(sc), "bbox": [x0, y0, x1 - x0, y1 - y0]})
        return dets
