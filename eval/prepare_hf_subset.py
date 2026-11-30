"""Build a small COCO-format test set from a detection dataset on the Hugging Face Hub.

Used to show that the AI assistance GENERALISES: the open-vocabulary detector is evaluated zero-shot on
image domains it was not built for (underwater, microscopy, documents, ...), with the dataset's own label
names as the prompt - exactly what a user would type into the app.

The Roboflow-100 benchmark (Ciaglia et al., 2022) is mirrored on the Hub as "Francesco/<name>", e.g.
    Francesco/aquarium-qlnqy           underwater animals (fish, jellyfish, penguin, shark, ...)
    Francesco/bccd-ouzjz               blood-cell microscopy (RBC, WBC, Platelets)
    Francesco/signatures-xc8up         signatures on scanned documents
If a name does not load, pick another one from https://huggingface.co/Francesco (any detection dataset
with an `objects` column of COCO boxes works).

    pip install datasets
    python eval/prepare_hf_subset.py --hf-id Francesco/aquarium-qlnqy --split test --n 100 --study-n 30 \
        --out data/eval/aquarium

Writes <out>/annotations.json (COCO), <out>/images/, and <out>/study_images/ (first --study-n, no labels).
Categories without a single box (Roboflow exports often contain an empty super-category) are dropped.
"""
import argparse
import json
import random
from pathlib import Path


def _unwrap(f):
    """Strip Sequence / List wrappers (their shape differs between `datasets` versions)."""
    while hasattr(f, "feature") or isinstance(f, list):
        f = f[0] if isinstance(f, list) else f.feature
    return f


def category_names(features) -> list[str]:
    return list(_unwrap(_unwrap(features["objects"])["category"]).names)


def objects_as_list(obj) -> list[dict]:
    """HF stores a sequence of dicts as a dict of lists; accept both shapes."""
    if isinstance(obj, dict):
        keys = list(obj)
        return [dict(zip(keys, vals)) for vals in zip(*(obj[k] for k in keys))]
    return list(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--study-n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(a.hf_id, split=a.split)
    names = category_names(ds.features)
    idx = list(range(len(ds)))
    random.Random(a.seed).shuffle(idx)

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if a.study_n:
        (out / "study_images").mkdir(exist_ok=True)

    images, anns, used = [], [], set()
    for i in idx:
        if len(images) == a.n:
            break
        row = ds[i]
        objs = [o for o in objects_as_list(row["objects"]) if o["bbox"][2] >= 1 and o["bbox"][3] >= 1]
        if not objs:
            continue
        iid = len(images) + 1
        fname = f"{iid:05d}.jpg"
        img = row["image"].convert("RGB")
        img.save(out / "images" / fname, quality=95)
        if iid <= a.study_n:
            img.save(out / "study_images" / fname, quality=95)
        images.append({"id": iid, "file_name": fname, "width": img.width, "height": img.height})
        for o in objs:
            x, y, w, h = [float(v) for v in o["bbox"]]
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": int(o["category"]) + 1,
                         "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0, "segmentation": []})
            used.add(int(o["category"]))
    cats = [{"id": k + 1, "name": names[k]} for k in sorted(used)]
    json.dump({"images": images, "categories": cats, "annotations": anns}, open(out / "annotations.json", "w"))
    print(f"{len(images)} images, {len(anns)} boxes, classes={[c['name'] for c in cats]} -> {out}")


if __name__ == "__main__":
    main()
