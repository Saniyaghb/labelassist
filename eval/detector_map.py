"""Detector quality: COCO mAP of the pre-labeler.

Open-vocabulary detector (the app's default) on ANY dataset - the GT category names are used as the prompt,
exactly like a user's labels in the app (zero-shot: the model was never trained on these datasets):
    python eval/detector_map.py --coco data/eval/coco_street/annotations.json --images data/eval/coco_street/images \
        --model open_vocab --tag coco_street
    # optional plain-language descriptions for cryptic label names (same as the app's "describe it for the AI")
    python eval/detector_map.py ... --model open_vocab --prompts eval/prompts_bccd.json --tag bccd_prompts

Retail (SKU-110K, single class "product"):
    # baseline: COCO-pretrained detector, every detection counted as "product"
    python eval/detector_map.py --coco data/eval/sku_test/annotations.json --images data/eval/sku_test/images \
        --model pretrained --agnostic
    # after fine-tuning (scripts/finetune_detector.py on data/eval/sku_train)
    python eval/detector_map.py --coco data/eval/sku_test/annotations.json --images data/eval/sku_test/images \
        --model finetuned

Prints AP / AP50 / AP75 / APs / APm / APl and AP50 per class; writes eval/results/detector_<model>.json
(the predictions are stored too, eval/effort_proxy.py reuses them).

maxDets is raised to --max-dets (default 300) because shelf images contain far more than 100 objects.
"""
import argparse
import json
from pathlib import Path

import common
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate(gt: COCO, results: list, img_ids: list, max_dets: int = 300):
    """COCO bbox evaluation with a custom maxDets. Returns (summary, per-class AP50)."""
    ev = COCOeval(gt, gt.loadRes(results), "bbox")
    ev.params.imgIds = img_ids
    ev.params.maxDets = [1, 10, max_dets]
    ev.evaluate()
    ev.accumulate()
    P = ev.eval["precision"]  # [IoU thr, recall, class, area, maxDets]; IoU thr 0 = .50, 5 = .75

    def ap(thr=None, area=0, cls=None):
        p = P[:, :, :, area, 2] if thr is None else P[thr, :, :, area, 2]
        if cls is not None:
            p = p[..., cls] if thr is not None else p[:, :, cls]
        p = p[p > -1]
        return float(p.mean()) if p.size else None

    summary = {"AP": ap(), "AP50": ap(0), "AP75": ap(5), "APs": ap(None, 1), "APm": ap(None, 2), "APl": ap(None, 3)}
    per_class = {gt.cats[cid]["name"]: ap(0, 0, k) for k, cid in enumerate(ev.params.catIds)}
    return summary, per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", choices=["pretrained", "finetuned", "open_vocab"], default="pretrained")
    ap.add_argument("--prompts", help="open_vocab: JSON file {label name: description for the AI}")
    ap.add_argument("--tag", help="suffix for the result file, e.g. the dataset name")
    ap.add_argument("--score-thresh", type=float, default=0.05, help="keep detections above this score (low = full PR curve)")
    ap.add_argument("--agnostic", action="store_true", help="count every detection as the (single) GT class")
    ap.add_argument("--only-listed", help="text file of image file_names to evaluate (e.g. held-out split)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-dets", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from app import config
    from app.models.detector import TorchvisionDetector

    device = a.device if torch.cuda.is_available() else "cpu"
    gt = COCO(a.coco)
    name_to_cat = {c["name"].lower(): c["id"] for c in gt.loadCats(gt.getCatIds())}
    if a.model == "open_vocab":
        from app.models.open_vocab import OpenVocabDetector

        ov = OpenVocabDetector(config.OPEN_VOCAB_ID, device, a.max_dets)
        prompts = json.load(open(a.prompts)) if a.prompts else {}
        names = [c["name"] for c in gt.loadCats(gt.getCatIds())]
        texts = [prompts.get(n, n) for n in names]
        text_to_name = dict(zip(texts, names))
        print("prompt labels:", texts)

        class _Wrap:  # same interface as TorchvisionDetector.predict
            def predict(self, path, score_thresh):
                dets = ov.predict(path, texts, score_thresh)
                for d in dets:
                    d["label"] = text_to_name[d["label"]]
                return dets

        det = _Wrap()
    else:
        det = TorchvisionDetector(device, config.FINETUNED_DETECTOR_PATH, use_finetuned=(a.model == "finetuned"), max_detections=a.max_dets)
    if a.agnostic and len(name_to_cat) != 1:
        raise SystemExit("--agnostic needs a ground truth with exactly one class")
    only_cat = next(iter(name_to_cat.values())) if a.agnostic else None

    img_ids = sorted(gt.getImgIds())
    if a.only_listed:
        listed = {Path(l.strip()).name for l in open(a.only_listed) if l.strip()}
        img_ids = [i for i in img_ids if Path(gt.imgs[i]["file_name"]).name in listed]
    if a.limit:
        img_ids = img_ids[: a.limit]

    results = []
    for n, iid in enumerate(img_ids, 1):
        path = Path(a.images) / Path(gt.imgs[iid]["file_name"]).name
        for d in det.predict(path, score_thresh=a.score_thresh):
            cid = only_cat if a.agnostic else name_to_cat.get(d["label"].lower())
            if cid is not None:
                results.append({"image_id": iid, "category_id": cid, "bbox": d["bbox"], "score": d["score"]})
        if n % 50 == 0:
            print(f"{n}/{len(img_ids)} images")
    if not results:
        raise SystemExit("detector produced no predictions for the GT classes (use --agnostic for a single-class GT?)")

    summary, per_class = evaluate(gt, results, img_ids, a.max_dets)
    out = {"model": a.model, "dataset": a.tag or Path(a.coco).parent.name, "agnostic": a.agnostic, "n_images": len(img_ids),
           "summary": summary, "AP50_per_class": per_class, "predictions": results}
    path = common.RESULTS / (f"detector_{a.model}_{a.tag}.json" if a.tag else f"detector_{a.model}.json")
    json.dump(out, open(path, "w"))
    print(json.dumps({k: out[k] for k in ("model", "dataset", "agnostic", "n_images", "summary", "AP50_per_class")}, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
