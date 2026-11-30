"""Stub models: instant, deterministic, no downloads. Used by tests (LABELASSIST_FAKE_MODELS=1)."""
import numpy as np
from PIL import Image


class FakeSegmenter:
    def predict(self, image_id, image_path, points, labels, box=None):
        w, h = Image.open(image_path).size
        yy, xx = np.ogrid[:h, :w]
        pos = [p for p, l in zip(points, labels) if l == 1]
        cx, cy = pos[0] if pos else (w / 2, h / 2)
        r = 0.15 * min(w, h)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        for (x, y), l in zip(points, labels):
            if l == 0:
                mask &= (xx - x) ** 2 + (yy - y) ** 2 > (0.3 * r) ** 2
        return mask


class FakeDetector:
    categories = ["person", "dog"]

    def predict(self, image_path, score_thresh=0.5):
        w, h = Image.open(image_path).size
        dets = [
            {"label": "person", "score": 0.9, "bbox": [0.1 * w, 0.1 * h, 0.4 * w, 0.5 * h]},
            {"label": "dog", "score": 0.3, "bbox": [0.5 * w, 0.5 * h, 0.3 * w, 0.3 * h]},
        ]
        return [d for d in dets if d["score"] >= score_thresh]


class FakeOpenVocab:
    """Returns one box for the first label and a low-score box for the second (if any)."""

    def predict(self, image_path, labels, score_thresh=0.3):
        if not labels:
            return []
        w, h = Image.open(image_path).size
        dets = [{"label": labels[0], "score": 0.8, "bbox": [0.2 * w, 0.2 * h, 0.3 * w, 0.3 * h]}]
        if len(labels) > 1:
            dets.append({"label": labels[1], "score": 0.2, "bbox": [0.6 * w, 0.6 * h, 0.2 * w, 0.2 * h]})
        return [d for d in dets if d["score"] >= score_thresh]
