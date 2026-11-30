"""Interactive segmentation: Segment Anything (SAM) via Hugging Face Transformers.

Why SAM: promptable, class-agnostic, so ONE model turns a few clicks into an object mask for any
object in any dataset. The heavy ViT image encoder runs once per image; the light mask decoder
runs on every click (fast enough for interactive use), so we cache the image embedding.

Reference: Kirillov et al., "Segment Anything", ICCV 2023.
"""
import threading
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image


class SamSegmenter:
    def __init__(self, model_id: str, device: str, cache_size: int = 8):
        from transformers import SamModel, SamProcessor  # imported lazily

        self.device = device
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id).to(device).eval()
        self._cache: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    @torch.no_grad()
    def predict(self, image_id, image_path, points, labels, box=None) -> np.ndarray:
        """points: [[x, y], ...] in pixels, labels: 1 = foreground click, 0 = background click.
        box: optional [x0, y0, x1, y1]. Returns a boolean mask (H, W)."""
        image = Image.open(image_path).convert("RGB")
        with self._lock:
            emb = self._cache.get(image_id)
            if emb is None:
                inputs = self.processor(image, return_tensors="pt").to(self.device)
                emb = self.model.get_image_embeddings(inputs["pixel_values"])
                self._cache[image_id] = emb
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(image_id)

            kwargs = {}
            if points:
                kwargs["input_points"] = [[[float(x), float(y)] for x, y in points]]
                kwargs["input_labels"] = [[int(l) for l in labels]]
            if box is not None:
                kwargs["input_boxes"] = [[[float(v) for v in box]]]
            inputs = self.processor(image, return_tensors="pt", **kwargs).to(self.device)
            inputs.pop("pixel_values", None)
            inputs["image_embeddings"] = emb
            # With a single click the prompt is ambiguous: let SAM return 3 masks and keep the best.
            multi = len(points) <= 1 and box is None
            out = self.model(**inputs, multimask_output=multi)
            masks = self.processor.image_processor.post_process_masks(
                out.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )[0]  # (point_batch, n_masks, H, W)
            best = int(out.iou_scores.cpu()[0, 0].argmax())
            return masks[0, best].numpy().astype(bool)
