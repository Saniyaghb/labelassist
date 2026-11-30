"""Dataset export: COCO JSON and YOLO txt, zipped together with the images."""
import csv
import io
import json
import sqlite3
import zipfile

from . import config
from .db import ann_to_dict
from .models.utils import polygon_area


def _load(db: sqlite3.Connection, project_id: int, include_proposed: bool):
    """Everything of ONE project; only reviewed ('accepted') annotations unless include_proposed."""
    classes = [dict(r) for r in db.execute("SELECT id, name FROM classes WHERE project_id = ? ORDER BY id", (project_id,))]
    images = [dict(r) for r in db.execute("SELECT * FROM images WHERE project_id = ? ORDER BY id", (project_id,))]
    status = "" if include_proposed else "AND a.status = 'accepted'"
    anns = [ann_to_dict(r) for r in db.execute(
        f"SELECT a.* FROM annotations a JOIN images i ON i.id = a.image_id WHERE i.project_id = ? {status} ORDER BY a.id",
        (project_id,),
    )]
    return classes, images, anns


def build_coco(db: sqlite3.Connection, project_id: int, include_proposed: bool = False) -> dict:
    classes, images, anns = _load(db, project_id, include_proposed)
    return {
        "info": {"description": "Exported from LabelAssist"},
        "images": [
            {"id": im["id"], "file_name": f"images/{im['filename']}", "width": im["width"], "height": im["height"]}
            for im in images
        ],
        "categories": [{"id": c["id"], "name": c["name"]} for c in classes],
        "annotations": [
            {
                "id": a["id"],
                "image_id": a["image_id"],
                "category_id": a["class_id"],
                "bbox": [round(v, 2) for v in a["bbox"]],
                "area": round(polygon_area(a["polygon"]) if a["polygon"] else a["bbox"][2] * a["bbox"][3], 2),
                "iscrowd": 0,
                # box-only annotations have an empty segmentation list
                "segmentation": [[round(v, 2) for p in a["polygon"] for v in p]] if a["polygon"] else [],
                "attributes": {"source": a["source"], "edited": bool(a["edited"])},
            }
            for a in anns
        ],
    }


def build_yolo(db: sqlite3.Connection, project_id: int, include_proposed: bool = False):
    classes, images, anns = _load(db, project_id, include_proposed)
    idx = {c["id"]: i for i, c in enumerate(classes)}
    by_img: dict[int, list[str]] = {im["id"]: [] for im in images}
    sizes = {im["id"]: (im["width"], im["height"]) for im in images}
    for a in anns:
        W, H = sizes[a["image_id"]]
        x, y, w, h = a["bbox"]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        by_img[a["image_id"]].append(
            f"{idx[a['class_id']]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
        )
    return classes, images, by_img


def make_zip(db: sqlite3.Connection, project_id: int, fmt: str, include_proposed: bool = False) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        root = f"labelassist_{fmt}"
        if fmt == "coco":
            images = [dict(r) for r in db.execute("SELECT filename FROM images WHERE project_id = ?", (project_id,))]
            z.writestr(f"{root}/annotations.json", json.dumps(build_coco(db, project_id, include_proposed), indent=2))
        elif fmt == "yolo":
            classes, images, by_img = build_yolo(db, project_id, include_proposed)
            z.writestr(f"{root}/classes.txt", "\n".join(c["name"] for c in classes) + "\n")
            names = "\n".join(f"  {i}: {c['name']}" for i, c in enumerate(classes))
            z.writestr(f"{root}/data.yaml", f"path: .\ntrain: images\nval: images\nnames:\n{names}\n")
            for im in images:
                stem = im["filename"].rsplit(".", 1)[0]
                z.writestr(f"{root}/labels/{stem}.txt", "\n".join(by_img[im["id"]]) + ("\n" if by_img[im["id"]] else ""))
        else:
            raise ValueError("format must be 'coco' or 'yolo'")
        for im in images:
            z.write(config.IMAGES_DIR / im["filename"], f"{root}/images/{im['filename']}")
    return buf.getvalue()


def worklog_csv(db: sqlite3.Connection, project_id: int | None = None) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    cols = ["id", "image_id", "annotator", "mode", "seconds", "n_actions", "n_annotations", "created_at"]
    w.writerow(cols + ["project_id"])
    q = f"""SELECT {', '.join('w.' + c for c in cols)}, i.project_id FROM worklog w LEFT JOIN images i ON i.id = w.image_id
            WHERE (? IS NULL OR i.project_id = ?) ORDER BY w.id"""
    for r in db.execute(q, (project_id, project_id)):
        w.writerow(list(r))
    return out.getvalue()
