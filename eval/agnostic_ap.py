"""Class-agnostic AP: does the detector FIND the objects, ignoring whether it picked the right label?

Separates the two kinds of error of the open-vocabulary detector: "missed / badly placed box" vs
"right box, wrong label" (which the user fixes in the app with 2 actions: select the box, press the label key).
Reuses the predictions saved by detector_map.py, so no model run is needed.

    python eval/agnostic_ap.py --coco data/eval/aquarium/annotations.json \
        --detections eval/results/detector_open_vocab_aquarium.json
"""
import argparse
import copy
import json

import common  # noqa: F401  (sets sys.path)
from detector_map import evaluate
from pycocotools.coco import COCO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--max-dets", type=int, default=300)
    a = ap.parse_args()

    data = json.load(open(a.coco))
    agn = copy.deepcopy(data)
    agn["categories"] = [{"id": 1, "name": "object"}]
    for x in agn["annotations"]:
        x["category_id"] = 1
    gt = COCO()
    gt.dataset = agn
    gt.createIndex()
    det = json.load(open(a.detections))
    preds = [{**p, "category_id": 1} for p in det["predictions"]]
    img_ids = sorted(gt.getImgIds())
    summary, _ = evaluate(gt, preds, img_ids, a.max_dets)
    out = {"dataset": det.get("dataset"), "with_labels": det["summary"], "class_agnostic": summary}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
