"""LabelAssist API.

A general-purpose annotation tool: every PROJECT has its own images and its own user-defined label set
(nothing is hard-coded), and the AI assistance works for any image type and any label name.

Endpoints (all under /api):
  GET    /health
  GET    /projects   POST /projects   DELETE /projects/{id}
  POST   /images?project_id=          upload one or many images (multipart)
  GET    /images?project_id=          list with annotation counts
  GET    /images/{id}/file            the image
  DELETE /images/{id}
  GET    /classes?project_id=   POST /classes   PUT /classes/{id}   DELETE /classes/{id}
  GET    /images/{id}/annotations     POST /images/{id}/annotations
  PUT    /annotations/{id}            DELETE /annotations/{id}
  POST   /images/{id}/segment         AI: clicks -> mask polygon (SAM)      [not saved]
  POST   /images/{id}/prelabel        AI: detector proposals for the project's labels [saved as 'proposed']
  POST   /images/{id}/accept_all      accept every proposal of an image
  POST   /worklog   GET /worklog.csv  timing / effort log for the evaluation
  GET    /stats                       acceptance statistics of AI proposals
  GET    /export?project_id=&format=coco|yolo   zip with annotations + images
"""
import io
import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import config, export, models
from .db import ann_to_dict, get_db, init_db
from .models.utils import mask_to_polygon, polygon_bbox


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    threading.Thread(target=models.warmup, daemon=True).start()
    yield


app = FastAPI(title="LabelAssist", lifespan=lifespan)
DB = Depends(get_db)


# ---------------------------------------------------------------- schemas
class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ClassIn(BaseModel):
    project_id: int
    name: str = Field(min_length=1, max_length=64)
    prompt: str | None = Field(default=None, max_length=200)  # optional description used by the AI instead of the name


class ClassUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    prompt: str | None = Field(default=None, max_length=200)


class AnnotationIn(BaseModel):
    class_id: int
    bbox: list[float] = Field(min_length=4, max_length=4)
    polygon: list[list[float]] | None = None
    source: Literal["manual", "sam", "detector"] = "manual"
    score: float | None = None
    status: Literal["accepted", "proposed"] = "accepted"


class AnnotationUpdate(BaseModel):
    class_id: int | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    polygon: list[list[float]] | None = None
    status: Literal["accepted", "proposed"] | None = None


class Point(BaseModel):
    x: float
    y: float
    label: Literal[0, 1] = 1  # 1 = foreground click, 0 = background click


class SegmentIn(BaseModel):
    points: list[Point] = []
    box: list[float] | None = Field(default=None, min_length=4, max_length=4)


class PrelabelIn(BaseModel):
    # open_vocab: Grounding DINO prompted with the project's label names (works for any labels, no training)
    # custom:     Faster R-CNN trained on labels exported from this tool (scripts/finetune_detector.py)
    detector: Literal["open_vocab", "custom"] = "open_vocab"
    score_thresh: float = Field(default=0.3, ge=0.0, le=1.0)
    create_missing: bool = False  # custom detector only: create classes for its labels that do not exist yet


class WorklogIn(BaseModel):
    image_id: int
    annotator: str = Field(min_length=1, max_length=64)
    mode: Literal["manual", "assisted"]
    seconds: float = Field(ge=0)
    n_actions: int = Field(ge=0)
    n_annotations: int = Field(ge=0)


# ---------------------------------------------------------------- helpers
def _image_or_404(db: sqlite3.Connection, image_id: int) -> sqlite3.Row:
    row = db.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "image not found")
    return row


def _project_or_404(db: sqlite3.Connection, project_id: int) -> sqlite3.Row:
    row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "project not found")
    return row


def _image_path(row) -> Path:
    return config.IMAGES_DIR / row["filename"]


def _check_class(db, image_id: int, class_id: int) -> None:
    """A label can only be used on images of its own project."""
    ok = db.execute(
        "SELECT 1 FROM classes c JOIN images i ON i.project_id = c.project_id WHERE c.id = ? AND i.id = ?",
        (class_id, image_id),
    ).fetchone()
    if ok is None:
        raise HTTPException(422, "unknown class_id for this image's project")


def _insert_ann(db, image_id: int, a: AnnotationIn) -> dict:
    _check_class(db, image_id, a.class_id)
    cur = db.execute(
        "INSERT INTO annotations (image_id, class_id, bbox, polygon, source, score, status) VALUES (?,?,?,?,?,?,?)",
        (image_id, a.class_id, json.dumps(a.bbox), json.dumps(a.polygon) if a.polygon else None, a.source, a.score, a.status),
    )
    return ann_to_dict(db.execute("SELECT * FROM annotations WHERE id = ?", (cur.lastrowid,)).fetchone())


# ---------------------------------------------------------------- basics
@app.get("/api/health")
def health():
    return {"ok": True, "models": models.status()}


# ---------------------------------------------------------------- projects
@app.get("/api/projects")
def list_projects(db: sqlite3.Connection = DB):
    rows = db.execute(
        """SELECT p.*,
                  (SELECT COUNT(*) FROM images i WHERE i.project_id = p.id) AS n_images,
                  (SELECT COUNT(*) FROM classes c WHERE c.project_id = p.id) AS n_classes
           FROM projects p ORDER BY p.id"""
    )
    return [dict(r) for r in rows]


@app.post("/api/projects", status_code=201)
def create_project(body: ProjectIn, db: sqlite3.Connection = DB):
    try:
        cur = db.execute("INSERT INTO projects (name) VALUES (?)", (body.name.strip(),))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "project already exists")
    return {"id": cur.lastrowid, "name": body.name.strip()}


@app.delete("/api/projects/{project_id}", status_code=204)
def delete_project(project_id: int, db: sqlite3.Connection = DB):
    _project_or_404(db, project_id)
    files = [r["filename"] for r in db.execute("SELECT filename FROM images WHERE project_id = ?", (project_id,))]
    db.execute("DELETE FROM projects WHERE id = ?", (project_id,))  # cascades to images, classes, annotations
    for f in files:
        (config.IMAGES_DIR / f).unlink(missing_ok=True)
    return Response(status_code=204)


# ---------------------------------------------------------------- images
@app.post("/api/images")
async def upload_images(project_id: int = Query(...), files: list[UploadFile] = File(...), db: sqlite3.Connection = DB):
    _project_or_404(db, project_id)
    created, errors = [], []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in config.ALLOWED_EXT:
            errors.append({"file": f.filename, "error": "unsupported extension"})
            continue
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(await f.read())))
            fmt_jpeg = ext in {".jpg", ".jpeg"}
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(f.filename).stem)[:60]
            stored = f"{uuid.uuid4().hex[:8]}_{safe}{'.jpg' if fmt_jpeg else '.png'}"
            if fmt_jpeg:
                img.convert("RGB").save(config.IMAGES_DIR / stored, quality=95)
            else:
                img.save(config.IMAGES_DIR / stored)
        except Exception:
            errors.append({"file": f.filename, "error": "not a readable image"})
            continue
        cur = db.execute(
            "INSERT INTO images (project_id, filename, original_name, width, height) VALUES (?,?,?,?,?)",
            (project_id, stored, f.filename, img.width, img.height),
        )
        created.append({"id": cur.lastrowid, "filename": stored, "width": img.width, "height": img.height})
    return {"created": created, "errors": errors}


@app.get("/api/images")
def list_images(project_id: int = Query(...), db: sqlite3.Connection = DB):
    rows = db.execute(
        """SELECT i.*,
                  COALESCE(SUM(a.status = 'accepted'), 0) AS n_accepted,
                  COALESCE(SUM(a.status = 'proposed'), 0) AS n_proposed
           FROM images i LEFT JOIN annotations a ON a.image_id = i.id
           WHERE i.project_id = ?
           GROUP BY i.id ORDER BY i.id""",
        (project_id,),
    )
    return [dict(r) for r in rows]


@app.get("/api/images/{image_id}/file")
def image_file(image_id: int, db: sqlite3.Connection = DB):
    return FileResponse(_image_path(_image_or_404(db, image_id)))


@app.delete("/api/images/{image_id}", status_code=204)
def delete_image(image_id: int, db: sqlite3.Connection = DB):
    row = _image_or_404(db, image_id)
    db.execute("DELETE FROM images WHERE id = ?", (image_id,))
    _image_path(row).unlink(missing_ok=True)
    return Response(status_code=204)


# ---------------------------------------------------------------- classes
@app.get("/api/classes")
def list_classes(project_id: int = Query(...), db: sqlite3.Connection = DB):
    return [dict(r) for r in db.execute("SELECT * FROM classes WHERE project_id = ? ORDER BY id", (project_id,))]


@app.post("/api/classes", status_code=201)
def create_class(body: ClassIn, db: sqlite3.Connection = DB):
    _project_or_404(db, body.project_id)
    name = body.name.strip()
    prompt = (body.prompt or "").strip() or None
    try:
        cur = db.execute("INSERT INTO classes (project_id, name, prompt) VALUES (?, ?, ?)", (body.project_id, name, prompt))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "class already exists in this project")
    return {"id": cur.lastrowid, "project_id": body.project_id, "name": name, "prompt": prompt}


@app.put("/api/classes/{class_id}")
def update_class(class_id: int, body: ClassUpdate, db: sqlite3.Connection = DB):
    row = db.execute("SELECT * FROM classes WHERE id = ?", (class_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "class not found")
    sent = body.model_fields_set
    name = body.name.strip() if "name" in sent and body.name else row["name"]
    prompt = ((body.prompt or "").strip() or None) if "prompt" in sent else row["prompt"]
    try:
        db.execute("UPDATE classes SET name = ?, prompt = ? WHERE id = ?", (name, prompt, class_id))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "class already exists in this project")
    return dict(db.execute("SELECT * FROM classes WHERE id = ?", (class_id,)).fetchone())


@app.delete("/api/classes/{class_id}", status_code=204)
def delete_class(class_id: int, db: sqlite3.Connection = DB):
    db.execute("DELETE FROM classes WHERE id = ?", (class_id,))
    return Response(status_code=204)


# ---------------------------------------------------------------- annotations
@app.get("/api/images/{image_id}/annotations")
def list_annotations(image_id: int, db: sqlite3.Connection = DB):
    _image_or_404(db, image_id)
    return [ann_to_dict(r) for r in db.execute("SELECT * FROM annotations WHERE image_id = ? ORDER BY id", (image_id,))]


@app.post("/api/images/{image_id}/annotations", status_code=201)
def create_annotation(image_id: int, body: AnnotationIn, db: sqlite3.Connection = DB):
    _image_or_404(db, image_id)
    return _insert_ann(db, image_id, body)


@app.put("/api/annotations/{ann_id}")
def update_annotation(ann_id: int, body: AnnotationUpdate, db: sqlite3.Connection = DB):
    row = db.execute("SELECT * FROM annotations WHERE id = ?", (ann_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "annotation not found")
    sent = body.model_fields_set
    sets, args = ["updated_at = datetime('now')"], []
    if "class_id" in sent and body.class_id is not None:
        _check_class(db, row["image_id"], body.class_id)
        sets.append("class_id = ?"); args.append(body.class_id)
    geometry_changed = "bbox" in sent or "polygon" in sent
    if "bbox" in sent and body.bbox is not None:
        sets.append("bbox = ?"); args.append(json.dumps(body.bbox))
    if "polygon" in sent:
        sets.append("polygon = ?"); args.append(json.dumps(body.polygon) if body.polygon else None)
    if geometry_changed:
        sets.append("edited = 1")
    if "status" in sent and body.status is not None:
        sets.append("status = ?"); args.append(body.status)
    elif geometry_changed and row["status"] == "proposed":
        sets.append("status = 'accepted'")  # touching a proposal means the human reviewed it
    db.execute(f"UPDATE annotations SET {', '.join(sets)} WHERE id = ?", (*args, ann_id))
    return ann_to_dict(db.execute("SELECT * FROM annotations WHERE id = ?", (ann_id,)).fetchone())


@app.delete("/api/annotations/{ann_id}", status_code=204)
def delete_annotation(ann_id: int, db: sqlite3.Connection = DB):
    db.execute("DELETE FROM annotations WHERE id = ?", (ann_id,))
    return Response(status_code=204)


@app.post("/api/images/{image_id}/accept_all")
def accept_all(image_id: int, db: sqlite3.Connection = DB):
    _image_or_404(db, image_id)
    cur = db.execute("UPDATE annotations SET status = 'accepted', updated_at = datetime('now') WHERE image_id = ? AND status = 'proposed'", (image_id,))
    return {"accepted": cur.rowcount}


# ---------------------------------------------------------------- AI assistance
@app.post("/api/images/{image_id}/segment")
def segment(image_id: int, body: SegmentIn, db: sqlite3.Connection = DB):
    """Clicks (and/or a box) -> polygon from SAM. Nothing is saved; the client commits it."""
    row = _image_or_404(db, image_id)
    if not body.points and body.box is None:
        raise HTTPException(422, "need at least one point or a box")
    W, H = row["width"], row["height"]
    pts = [[min(max(p.x, 0), W - 1), min(max(p.y, 0), H - 1)] for p in body.points]
    labels = [p.label for p in body.points]
    t0 = time.perf_counter()
    try:
        mask = models.get_segmenter().predict(image_id, _image_path(row), pts, labels, body.box)
    except Exception as e:
        raise HTTPException(503, f"segmentation model unavailable: {e}")
    poly = mask_to_polygon(mask)
    if poly is None:
        raise HTTPException(422, "model returned an empty mask - try another click")
    return {"polygon": poly, "bbox": polygon_bbox(poly), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/api/images/{image_id}/prelabel")
def prelabel(image_id: int, body: PrelabelIn, db: sqlite3.Connection = DB):
    """Run a detector and store its boxes as status='proposed' (replacing older proposals of this image)."""
    row = _image_or_404(db, image_id)
    classes = [dict(r) for r in db.execute("SELECT id, name, prompt FROM classes WHERE project_id = ? ORDER BY id", (row["project_id"],))]
    by_name = {c["name"].lower(): c["id"] for c in classes}
    t0 = time.perf_counter()
    try:
        if body.detector == "open_vocab":
            if not classes:
                raise HTTPException(422, "add at least one label to this project first - the AI looks for your label names")
            # the model sees the optional description if there is one, otherwise the label name
            texts = [c["prompt"] or c["name"] for c in classes]
            dets = models.get_open_vocab().predict(_image_path(row), texts, body.score_thresh)
            text_to_name = {t: c["name"] for t, c in zip(texts, classes)}
            for d in dets:
                d["label"] = text_to_name[d["label"]]
        else:
            if not models.custom_detector_available():
                raise HTTPException(422, "no custom model yet - train one with scripts/finetune_detector.py")
            dets = models.get_detector().predict(_image_path(row), body.score_thresh)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"detector unavailable: {e}")
    latency = round((time.perf_counter() - t0) * 1000, 1)
    db.execute("DELETE FROM annotations WHERE image_id = ? AND source = 'detector' AND status = 'proposed'", (image_id,))
    skipped: dict[str, int] = {}
    created = []
    for d in dets:
        label = d["label"]
        if body.detector == "custom" and config.AGNOSTIC_CLASS:
            label = config.AGNOSTIC_CLASS  # optional: treat every detection as one class
        cid = by_name.get(label.lower())
        if cid is None and body.create_missing and body.detector == "custom":
            cid = db.execute("INSERT INTO classes (project_id, name) VALUES (?, ?)", (row["project_id"], label)).lastrowid
            by_name[label.lower()] = cid
        if cid is None:
            skipped[label] = skipped.get(label, 0) + 1
            continue
        created.append(_insert_ann(db, image_id, AnnotationIn(class_id=cid, bbox=d["bbox"], source="detector", score=d["score"], status="proposed")))
    return {"created": created, "skipped_labels": skipped, "latency_ms": latency, "detector": body.detector}


# ---------------------------------------------------------------- evaluation support
@app.post("/api/worklog", status_code=201)
def add_worklog(body: WorklogIn, db: sqlite3.Connection = DB):
    _image_or_404(db, body.image_id)
    db.execute(
        "INSERT INTO worklog (image_id, annotator, mode, seconds, n_actions, n_annotations) VALUES (?,?,?,?,?,?)",
        (body.image_id, body.annotator, body.mode, body.seconds, body.n_actions, body.n_annotations),
    )
    return {"ok": True}


@app.get("/api/worklog.csv")
def worklog_csv(project_id: int | None = None, db: sqlite3.Connection = DB):
    return Response(export.worklog_csv(db, project_id), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=worklog.csv"})


@app.get("/api/stats")
def stats(project_id: int | None = None, db: sqlite3.Connection = DB):
    """How much of the AI output survived human review (used in the report)."""
    rows = db.execute(
        """SELECT a.source, a.status, a.edited, COUNT(*) AS n FROM annotations a JOIN images i ON i.id = a.image_id
           WHERE (? IS NULL OR i.project_id = ?) GROUP BY a.source, a.status, a.edited""",
        (project_id, project_id),
    )
    return [dict(r) for r in rows]


@app.get("/api/export")
def export_zip(project_id: int = Query(...), format: Literal["coco", "yolo"] = "coco", include_proposed: bool = False, db: sqlite3.Connection = DB):
    project = _project_or_404(db, project_id)
    data = export.make_zip(db, project_id, format, include_proposed)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", project["name"]).strip("_") or f"project{project_id}"
    return Response(data, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename={slug}_{format}.zip"})


# Static frontend last, so it never shadows /api routes.
if config.FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
