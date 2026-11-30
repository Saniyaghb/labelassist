"""Effort saved - simulated annotator (cheap, reproducible, complements the real user study).

Counts user ACTIONS (same definition as the app: click / drag / button / key command).

BOXES   manual    : per object 2 actions (drag the box, pick the class)
        assisted  : 1 (press pre-label) + 1 (accept all)
                    + per missed object 2 (draw + class)
                    + per false positive 1 (delete)
                    + per true positive with IoU < --fix-iou : 1 (drag a handle)
                    + per box with the WRONG label but IoU >= 0.5 : 2 (select it, press the label key 1-9 -
                      the app relabels the selected box); without --relabel it counts as delete + redraw (3)
        Predictions at the chosen score threshold are matched greedily to GT (IoU >= 0.5, same class first,
        then any class for the relabel case).

MASKS   manual    : number of polygon vertices needed to trace the object (GT contour simplified with
                    approxPolyDP, epsilon = 1 % of the perimeter) + 1 (close) + 1 (class)
        assisted  : NoC@85 clicks (from sam_clicks.json) + 1 (commit)

    python eval/detector_map.py ...        # creates results/detector_pretrained.json
    python eval/sam_clicks.py ...          # creates results/sam_clicks.json
    python eval/effort_proxy.py --coco data/eval/coco_subset/annotations.json

The cost model is an ASSUMPTION - state it in the report and back it with the real timing study.
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np

import common
from pycocotools.coco import COCO


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def _greedy(g, d, used_g, used_d, same_class):
    """Match predictions (sorted by score) to unmatched GT boxes with IoU >= 0.5. Returns [(pred, iou)]."""
    out = []
    for pi, p in enumerate(d):
        if pi in used_d:
            continue
        best, bj = 0, None
        for j, x in enumerate(g):
            if j in used_g or (same_class and x["category_id"] != p["category_id"]):
                continue
            v = box_iou(p["bbox"], x["bbox"])
            if v > best:
                best, bj = v, j
        if bj is not None and best >= 0.5:
            used_g.add(bj); used_d.add(pi); out.append((p, best))
    return out


def image_cost(g, d, fix_iou, relabel=True):
    """Simulated assisted actions for one image -> (actions, boxes needing a handle drag, relabels)."""
    used_g, used_d = set(), set()
    tp = _greedy(g, d, used_g, used_d, same_class=True)
    wrong = _greedy(g, d, used_g, used_d, same_class=False) if relabel else []
    fix = sum(v < fix_iou for _, v in tp + wrong)
    fn = len(g) - len(used_g)
    fp = len(d) - len(used_d)
    return 2 + 2 * fn + fp + 2 * len(wrong) + fix, fix, len(wrong)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="GT for the BOX part (e.g. the SKU-110K test subset)")
    ap.add_argument("--sam-coco", help="GT with masks for the MASK part (default: --coco); must be the file used by sam_clicks.py")
    ap.add_argument("--detections", default=str(common.RESULTS / "detector_pretrained.json"))
    ap.add_argument("--sam", default=str(common.RESULTS / "sam_clicks.json"))
    ap.add_argument("--fix-iou", type=float, default=0.75)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.7, 0.9],
                    help="detector score thresholds to simulate (open-vocabulary scores are lower than Faster R-CNN's)")
    ap.add_argument("--tag", help="suffix for the result file, e.g. the dataset name")
    ap.add_argument("--no-relabel", dest="relabel", action="store_false",
                    help="count a wrong-label box as delete + redraw instead of select + label key")
    a = ap.parse_args()

    gt = COCO(a.coco)
    out = {}

    # ---- boxes
    try:
        preds = json.load(open(a.detections))["predictions"]
    except FileNotFoundError:
        preds = None
        print("no detector results found - skipping the box part")
    if preds is not None:
        by_img = defaultdict(list)
        for p in preds:
            by_img[p["image_id"]].append(p)
        img_ids = gt.getImgIds()
        manual = sum(2 * len([x for x in gt.loadAnns(gt.getAnnIds(imgIds=[i])) if not x.get("iscrowd", 0)]) for i in img_ids) / len(img_ids)
        table = {}
        for thr in a.thresholds:
            total, relabels = 0, 0
            for iid in img_ids:
                g = [x for x in gt.loadAnns(gt.getAnnIds(imgIds=[iid])) if not x.get("iscrowd", 0)]
                d = sorted([p for p in by_img[iid] if p["score"] >= thr], key=lambda p: -p["score"])
                cost, tp_fix, relabel = image_cost(g, d, a.fix_iou, a.relabel)
                total += cost
                relabels += relabel
            table[str(thr)] = {"assisted_actions_per_image": total / len(img_ids), "saved_pct": 100 * (1 - total / len(img_ids) / manual),
                               "relabels_per_image": relabels / len(img_ids)}
        out["boxes"] = {"manual_actions_per_image": manual, "assisted_by_score_threshold": table}

    # ---- masks
    try:
        sam = json.load(open(a.sam))
    except FileNotFoundError:
        sam = None
        print("no sam_clicks.json found - skipping the mask part")
    if sam is not None:
        gt_m = COCO(a.sam_coco) if a.sam_coco else gt
        K = len(sam["instances"][0]["ious"])
        man, asst = [], []
        for r in sam["instances"]:
            ann = gt_m.anns[r["ann_id"]]
            m = gt_m.annToMask(ann).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cs, key=cv2.contourArea)
            v = len(cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True))
            man.append(v + 2)
            noc = next((k + 1 for k, x in enumerate(r["ious"]) if x >= 0.85), K)
            asst.append(noc + 1)
        out["masks"] = {"manual_actions_per_object": float(np.mean(man)), "assisted_actions_per_object": float(np.mean(asst)),
                        "saved_pct": float(100 * (1 - np.mean(asst) / np.mean(man)))}

    json.dump(out, open(common.RESULTS / (f"effort_proxy_{a.tag}.json" if a.tag else "effort_proxy.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
