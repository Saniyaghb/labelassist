"""Interactive-segmentation quality with simulated clicks (standard protocol from RITM).

For every GT instance the simulated user
  click 1: positive click at the point deepest inside the object,
  click k: positive click in the largest missed region, or negative click in the largest wrongly
           covered region (whichever is bigger), placed at its deepest point.
We record IoU after each click -> mIoU@k and NoC@85 / NoC@90 (clicks needed to reach 85/90 % IoU;
failures count as the maximum number of clicks).

    python eval/sam_clicks.py --coco data/eval/coco_subset/annotations.json \
        --images data/eval/coco_subset/images --max-instances 300 --clicks 5

Writes eval/results/sam_clicks.json and overlay PNGs of the worst cases (eval/results/failures/)
for the 'failure cases' section of the report.

Reference: Sofiiuk et al., "Reviving Iterative Training with Mask Guidance for Interactive
Segmentation", ICIP 2022.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

import common
from app import config, models
from pycocotools.coco import COCO


def deepest_point(region: np.ndarray):
    """(x, y) of the pixel farthest from the region boundary."""
    padded = np.pad(region.astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return float(x), float(y)


def next_click(gt, pred):
    if not pred.any():
        return deepest_point(gt), 1
    fn, fp = gt & ~pred, pred & ~gt
    if fn.sum() >= fp.sum():
        return deepest_point(fn), 1
    return deepest_point(fp), 0


def _mean(v):
    return float(np.mean(v)) if v else None  # None (not NaN) keeps the JSON valid


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--max-instances", type=int, default=300)
    ap.add_argument("--min-area", type=int, default=400, help="skip tiny instances (px^2)")
    ap.add_argument("--clicks", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-worst", type=int, default=8)
    a = ap.parse_args()

    gt = COCO(a.coco)
    anns = [x for x in gt.loadAnns(gt.getAnnIds()) if not x.get("iscrowd", 0) and x["area"] >= a.min_area]
    random.Random(a.seed).shuffle(anns)
    anns = anns[: a.max_instances]
    seg = models.get_segmenter()

    rows = []
    for n, ann in enumerate(anns, 1):
        info = gt.imgs[ann["image_id"]]
        path = Path(a.images) / Path(info["file_name"]).name
        mask_gt = gt.annToMask(ann).astype(bool)
        pred = np.zeros_like(mask_gt)
        pts, labs, ious = [], [], []
        for _ in range(a.clicks):
            (x, y), lab = next_click(mask_gt, pred)
            pts.append([x, y]); labs.append(lab)
            pred = seg.predict(ann["image_id"], path, pts, labs)
            ious.append(iou(mask_gt, pred))
        size = "small" if ann["area"] < 32**2 else "medium" if ann["area"] < 96**2 else "large"
        rows.append({"ann_id": ann["id"], "image": info["file_name"], "area": ann["area"], "size": size, "ious": ious, "points": pts, "labels": labs})
        if n % 25 == 0:
            print(f"{n}/{len(anns)}")

    K = a.clicks
    arr = np.array([r["ious"] for r in rows])

    def noc(thr):
        return float(np.mean([next((k + 1 for k, v in enumerate(r) if v >= thr), K) for r in arr]))

    summary = {
        "n_instances": len(rows),
        "mIoU_at_k": {str(k + 1): float(arr[:, k].mean()) for k in range(K)},
        "NoC85": noc(0.85), "NoC90": noc(0.90),
        "fail_rate_85": float(np.mean(arr.max(1) < 0.85)),
        "by_size_mIoU_at_1": {s: (_mean([r["ious"][0] for r in rows if r["size"] == s])) for s in ("small", "medium", "large")},
        "by_size_mIoU_at_5": {s: (_mean([r["ious"][-1] for r in rows if r["size"] == s])) for s in ("small", "medium", "large")},
    }
    json.dump({"summary": summary, "instances": rows, "model": config.SAM_MODEL_ID}, open(common.RESULTS / "sam_clicks.json", "w"))
    print(json.dumps(summary, indent=2))

    # overlays of the worst final results
    fail_dir = common.RESULTS / "failures"
    fail_dir.mkdir(exist_ok=True)
    for r in sorted(rows, key=lambda r: r["ious"][-1])[: a.save_worst]:
        ann = gt.anns[r["ann_id"]]
        path = Path(a.images) / Path(r["image"]).name
        img = cv2.imread(str(path))
        mask_gt = gt.annToMask(ann).astype(np.uint8)
        pred = seg.predict(ann["image_id"], path, r["points"], r["labels"]).astype(np.uint8)
        for m, col in ((mask_gt, (0, 255, 0)), (pred, (0, 0, 255))):
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, col, 2)
        for (x, y), lab in zip(r["points"], r["labels"]):
            cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0) if lab else (0, 0, 255), -1)
            cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), 1)
        cv2.imwrite(str(fail_dir / f"iou{r['ious'][-1]:.2f}_ann{r['ann_id']}.png"), img)
    print("failure overlays (green = GT, red = prediction) in", fail_dir)


if __name__ == "__main__":
    main()
