"""Open-vocabulary detector: finds objects described by the user's OWN label names, in any image domain.

Model: Grounding DINO (Swin-T, "grounding-dino-tiny") via Hugging Face Transformers, run locally.
The project's label names are joined into one text prompt ("cat . traffic light . price tag .");
the model scores every predicted box against every token of that prompt, so a label it has never been
trained on as a fixed class can still be found. Nothing about the classes is hard-coded.

Post-processing is done here instead of with the library helper (whose signature changed between
Transformers versions): token scores are pooled per label, every box gets the best label, low scores are
dropped and duplicate boxes are removed with per-label NMS.

Reference: Liu, S. et al. (2024). Grounding DINO: Marrying DINO with Grounded Pre-Training for
Open-Set Object Detection. ECCV 2024. Weights: IDEA-Research/grounding-dino-tiny (Apache-2.0).
"""
import threading

import torch
from PIL import Image
from torchvision.ops import batched_nms

MAX_PROMPT_TOKENS = 200  # the text encoder accepts 256 tokens; longer label lists are split into chunks


def build_prompt(labels, tokenizer):
    """-> (prompt, spans) where spans[i] is the list of token positions that belong to labels[i]."""
    parts, char_spans, pos = [], [], 0
    for lab in labels:
        text = " ".join(lab.lower().replace("_", " ").replace("-", " ").split())
        parts.append(text)
        char_spans.append((pos, pos + len(text)))
        pos += len(text) + 3  # " . "
    prompt = " . ".join(parts) + " ."
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    spans = [[] for _ in labels]
    for t, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a:  # special tokens
            continue
        for i, (s, e) in enumerate(char_spans):
            if a >= s and b <= e:
                spans[i].append(t)
                break
    return prompt, spans, len(enc["input_ids"])


def chunk_labels(labels, tokenizer, max_tokens=MAX_PROMPT_TOKENS):
    """Split a long label list so every prompt stays below the text encoder's limit."""
    chunks, cur = [], []
    for lab in labels:
        if cur and build_prompt(cur + [lab], tokenizer)[2] > max_tokens:
            chunks.append(cur)
            cur = []
        cur.append(lab)
    if cur:
        chunks.append(cur)
    return chunks


def decode(logits, boxes_cxcywh, spans, labels, width, height, score_thresh, iou=0.5, max_dets=300):
    """Raw model output for ONE image -> [{'label', 'score', 'bbox': [x, y, w, h]}] in pixels.

    logits: (queries, text_len) raw token logits; boxes_cxcywh: (queries, 4) normalised.
    """
    probs = logits.sigmoid()
    per_label = []
    for sp in spans:
        if sp:
            per_label.append(probs[:, sp].max(dim=1).values)  # best-matching token of the label
        else:
            per_label.append(torch.zeros(probs.shape[0], dtype=probs.dtype))
    scores_all = torch.stack(per_label, dim=1)  # (queries, n_labels)
    scores, lab_idx = scores_all.max(dim=1)
    keep = scores >= score_thresh
    if not keep.any():
        return []
    scores, lab_idx, b = scores[keep], lab_idx[keep], boxes_cxcywh[keep]
    cx, cy, w, h = b.unbind(-1)
    xyxy = torch.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], dim=-1)
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, width)
    xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, height)
    order = batched_nms(xyxy.float(), scores.float(), lab_idx, iou)[:max_dets]
    out = []
    for i in order.tolist():
        x0, y0, x1, y1 = xyxy[i].tolist()
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        out.append({"label": labels[lab_idx[i]], "score": float(scores[i]), "bbox": [x0, y0, x1 - x0, y1 - y0]})
    return out


class OpenVocabDetector:
    def __init__(self, model_id: str, device: str, max_detections: int = 300):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.max_detections = max_detections
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.name = model_id.split("/")[-1]
        self._lock = threading.Lock()

    @torch.no_grad()
    def predict(self, image_path, labels, score_thresh: float = 0.3):
        if not labels:
            return []
        image = Image.open(image_path).convert("RGB")
        W, H = image.size
        dets = []
        for chunk in chunk_labels(labels, self.processor.tokenizer):
            prompt, spans, _ = build_prompt(chunk, self.processor.tokenizer)
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            with self._lock:
                out = self.model(**inputs)
            dets += decode(out.logits[0].float().cpu(), out.pred_boxes[0].float().cpu(), spans, chunk, W, H,
                           score_thresh, max_dets=self.max_detections)
        dets.sort(key=lambda d: -d["score"])
        return dets[: self.max_detections]
