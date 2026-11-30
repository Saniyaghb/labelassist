"""Build the small evaluation dataset (ground truth) from COCO val2017.

Download once (needs internet; ~1 GB):
    http://images.cocodataset.org/zips/val2017.zip
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip   (use instances_val2017.json)

    python eval/prepare_coco_subset.py --ann instances_val2017.json --images val2017 \
        --classes person dog cat --n 300 --study-n 100 --out data/eval/coco_subset

Writes:
    <out>/annotations.json   GT for the subset (only the chosen classes)   -> used by the eval scripts
    <out>/images/            the subset images
    <out>/study_images/      the first --study-n images WITHOUT labels -> upload these to LabelAssist
                             for the user study / the exported dataset you hand in
"""
import argparse
import json
import random
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--study-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/eval/coco_subset")
    a = ap.parse_args()

    coco = json.load(open(a.ann))
    cats = [c for c in coco["categories"] if c["name"] in set(a.classes)]
    missing = set(a.classes) - {c["name"] for c in cats}
    if missing:
        raise SystemExit(f"unknown COCO classes: {missing}")
    cat_ids = {c["id"] for c in cats}
    anns = [x for x in coco["annotations"] if x["category_id"] in cat_ids]
    with_ann = sorted({x["image_id"] for x in anns if not x.get("iscrowd", 0)})
    random.Random(a.seed).shuffle(with_ann)
    keep = set(with_ann[: a.n])
    images = [im for im in coco["images"] if im["id"] in keep]
    images.sort(key=lambda im: im["id"])

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "study_images").mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(images):
        shutil.copy(Path(a.images) / im["file_name"], out / "images" / im["file_name"])
        if i < a.study_n:
            shutil.copy(Path(a.images) / im["file_name"], out / "study_images" / im["file_name"])
    for im in images:
        im["file_name"] = im["file_name"]  # relative to <out>/images
    subset = {
        "images": images,
        "categories": cats,
        "annotations": [x for x in anns if x["image_id"] in keep],
    }
    json.dump(subset, open(out / "annotations.json", "w"))
    print(f"{len(images)} images, {len(subset['annotations'])} annotations, classes={a.classes} -> {out}")


if __name__ == "__main__":
    main()
