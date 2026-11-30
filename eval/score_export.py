"""Label quality of what you produced with the tool (assisted must not be sloppier than manual).

Compares an exported COCO annotations.json (from LabelAssist) with the ground truth by image name:
box precision / recall / F1 at IoU 0.5 and mean IoU of matched boxes.

    python eval/score_export.py --export labelassist_coco/annotations.json --gt data/eval/coco_subset/annotations.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from effort_proxy import box_iou


def key(file_name):
    return re.sub(r"^[0-9a-f]{8}_", "", Path(file_name).name).rsplit(".", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--gt", required=True)
    a = ap.parse_args()
    ex, gt = json.load(open(a.export)), json.load(open(a.gt))
    ex_cat = {c["id"]: c["name"].lower() for c in ex["categories"]}
    gt_cat = {c["id"]: c["name"].lower() for c in gt["categories"]}
    gt_img = {key(i["file_name"]): i["id"] for i in gt["images"]}
    ex_img = {i["id"]: key(i["file_name"]) for i in ex["images"]}
    g_by, e_by = defaultdict(list), defaultdict(list)
    for x in gt["annotations"]:
        if not x.get("iscrowd", 0):
            g_by[x["image_id"]].append((gt_cat[x["category_id"]], x["bbox"]))
    for x in ex["annotations"]:
        if ex_img[x["image_id"]] in gt_img:
            e_by[gt_img[ex_img[x["image_id"]]]].append((ex_cat[x["category_id"]], x["bbox"]))
    tp = fp = fn = 0
    ious = []
    for iid in {gt_img[k] for k in ex_img.values() if k in gt_img}:
        g, used = g_by[iid], set()
        for cat, b in e_by[iid]:
            best, bj = 0, None
            for j, (gc, gb) in enumerate(g):
                if j not in used and gc == cat:
                    v = box_iou(b, gb)
                    if v > best:
                        best, bj = v, j
            if bj is not None and best >= 0.5:
                used.add(bj); tp += 1; ious.append(best)
            else:
                fp += 1
        fn += len(g) - len(used)
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    print(json.dumps({"precision": p, "recall": r, "F1": 2 * p * r / max(1e-9, p + r), "mean_IoU_matched": float(np.mean(ious)) if ious else None, "tp": tp, "fp": fp, "fn": fn}, indent=2))


if __name__ == "__main__":
    main()
