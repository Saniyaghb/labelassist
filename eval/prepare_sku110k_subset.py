"""Build a COCO-format subset of SKU-110K (single class: "product").

Download SKU-110K once (about 13.6 GB, academic / non-commercial licence, see
https://github.com/eg4000/SKU110K_CVPR19 ) and unpack it so that you have
    <root>/images/*.jpg
    <root>/annotations/annotations_train.csv | annotations_val.csv | annotations_test.csv
(the CSVs have NO header; columns: image, x1, y1, x2, y2, class, image_width, image_height).

The original images contain ~147 products each. Labeling that many by hand is unrealistic for a user
study, so we keep only images with a moderate number of products (--min-boxes / --max-boxes).

Typical use (two disjoint subsets -> no leakage between fine-tuning and evaluation):
    # fine-tuning data (official TRAIN split)
    python eval/prepare_sku110k_subset.py --root SKU110K_fixed --split train --n 300 --out data/eval/sku_train
    # evaluation data + study images (official TEST split)
    python eval/prepare_sku110k_subset.py --root SKU110K_fixed --split test  --n 200 --study-n 60 --out data/eval/sku_test

Output  <out>/annotations.json   COCO json (one category: product), file_name = "images/<name>"
        <out>/images/            the selected images
        <out>/study_images/      first --study-n images, no labels (upload them to LabelAssist)
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

COLS = ["image", "x1", "y1", "x2", "y2", "class", "image_width", "image_height"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-boxes", type=int, default=10)
    ap.add_argument("--max-boxes", type=int, default=40)
    ap.add_argument("--study-n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=1,
                    help="cut every image into GRID x GRID tiles and use tiles as samples (SKU-110K images hold ~147 "
                         "products, so whole images are too dense for a manual study; --grid 3 gives ~15 per tile)")
    ap.add_argument("--min-visible", type=float, default=0.5,
                    help="with --grid: keep a box cut by a tile border only if at least this share of it is inside")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    root = Path(a.root)
    csv_path = root / "annotations" / f"annotations_{a.split}.csv"
    df = pd.read_csv(csv_path, header=None, names=COLS)
    # candidate samples: (image, tile row, tile col, tile rect, boxes inside the tile)
    cands = []
    for name, g in df.groupby("image"):
        W, H = int(g.iloc[0]["image_width"]), int(g.iloc[0]["image_height"])
        bx = g[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        for r in range(a.grid):
            for c in range(a.grid):
                tx1, ty1 = c * W // a.grid, r * H // a.grid
                tx2, ty2 = (c + 1) * W // a.grid, (r + 1) * H // a.grid
                boxes = []
                for x1, y1, x2, y2 in bx:
                    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)
                    area = (x2 - x1) * (y2 - y1)
                    if area < 1:
                        continue
                    cx1, cy1, cx2, cy2 = max(x1, tx1), max(y1, ty1), min(x2, tx2), min(y2, ty2)
                    if cx2 - cx1 < 1 or cy2 - cy1 < 1:
                        continue
                    if (cx2 - cx1) * (cy2 - cy1) < a.min_visible * area:
                        continue
                    boxes.append((cx1 - tx1, cy1 - ty1, cx2 - tx1, cy2 - ty1))
                if a.min_boxes <= len(boxes) <= a.max_boxes:
                    cands.append((name, r, c, (tx1, ty1, tx2, ty2), boxes))
    if len(cands) < a.n:
        unit = "tiles" if a.grid > 1 else "images"
        raise SystemExit(f"only {len(cands)} {unit} have {a.min_boxes}-{a.max_boxes} boxes in the {a.split} split; "
                         f"lower --n, widen the range or try --grid 3")
    rng = random.Random(a.seed)
    rng.shuffle(cands)
    # at most one tile per source image -> more variety, no near-duplicates
    chosen, seen = [], set()
    for cand in cands:
        if cand[0] in seen:
            continue
        chosen.append(cand)
        seen.add(cand[0])
        if len(chosen) == a.n:
            break
    if len(chosen) < a.n:
        raise SystemExit(f"only {len(chosen)} different source images qualify; lower --n")
    chosen.sort(key=lambda t: (t[0], t[1], t[2]))

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if a.study_n:
        (out / "study_images").mkdir(exist_ok=True)

    images, anns = [], []
    aid = 1
    for iid, (name, r, c, rect, boxes) in enumerate(chosen, 1):
        src = root / "images" / name
        if not src.exists():
            raise SystemExit(f"missing image file {src}")
        if a.grid == 1:
            fname = name
            shutil.copy(src, out / "images" / fname)
        else:
            fname = f"{Path(name).stem}_r{r}c{c}.jpg"
            with Image.open(src) as im:
                im.convert("RGB").crop(rect).save(out / "images" / fname, quality=95)
        if iid <= a.study_n:
            shutil.copy(out / "images" / fname, out / "study_images" / fname)
        W, H = rect[2] - rect[0], rect[3] - rect[1]
        images.append({"id": iid, "file_name": f"images/{fname}", "width": W, "height": H,
                       "source": name, "tile": [r, c]})
        for x1, y1, x2, y2 in boxes:
            anns.append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0, "segmentation": []})
            aid += 1
    json.dump({"images": images, "categories": [{"id": 1, "name": "product"}], "annotations": anns}, open(out / "annotations.json", "w"))
    print(f"{len(images)} images, {len(anns)} boxes ({len(anns) / len(images):.1f} per image) -> {out}")


if __name__ == "__main__":
    main()
