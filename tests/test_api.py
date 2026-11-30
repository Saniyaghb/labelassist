"""API tests with stub models (no GPU, no downloads):  pytest -q"""
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image

os.environ["LABELASSIST_FAKE_MODELS"] = "1"
os.environ["LABELASSIST_DATA"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def png_bytes(w=200, h=100):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (120, 130, 140)).save(b, "PNG")
    return b.getvalue()


def new_project(client, name):
    r = client.post("/api/projects", json={"name": name})
    assert r.status_code == 201
    return r.json()["id"]


def upload(client, pid, name="a.png"):
    r = client.post(f"/api/images?project_id={pid}", files=[("files", (name, png_bytes(), "image/png"))])
    return r.json()["created"][0]["id"]


def test_default_project_exists(client):
    projects = client.get("/api/projects").json()
    assert len(projects) >= 1 and projects[0]["name"]


def test_full_workflow(client):
    assert client.get("/api/health").json()["ok"]
    pid = new_project(client, "street scenes")
    assert client.post("/api/projects", json={"name": "street scenes"}).status_code == 409

    r = client.post(f"/api/images?project_id={pid}", files=[("files", ("a.png", png_bytes(), "image/png")), ("files", ("bad.txt", b"x", "text/plain"))])
    body = r.json()
    assert len(body["created"]) == 1 and len(body["errors"]) == 1
    iid = body["created"][0]["id"]
    assert client.get(f"/api/images/{iid}/file").status_code == 200
    assert client.post("/api/images?project_id=9999", files=[("files", ("a.png", png_bytes(), "image/png"))]).status_code == 404

    # open-vocabulary pre-label needs at least one user-defined label
    assert client.post(f"/api/images/{iid}/prelabel", json={}).status_code == 422

    cid = client.post("/api/classes", json={"project_id": pid, "name": "traffic light"}).json()["id"]
    cid2 = client.post("/api/classes", json={"project_id": pid, "name": "bicycle"}).json()["id"]
    assert client.post("/api/classes", json={"project_id": pid, "name": "traffic light"}).status_code == 409

    # manual box
    a = client.post(f"/api/images/{iid}/annotations", json={"class_id": cid, "bbox": [10, 10, 50, 40]}).json()
    assert a["source"] == "manual" and a["status"] == "accepted" and a["polygon"] is None

    # SAM-style segmentation (stub): returns polygon + bbox, saves nothing
    seg = client.post(f"/api/images/{iid}/segment", json={"points": [{"x": 100, "y": 50, "label": 1}]}).json()
    assert len(seg["polygon"]) >= 3 and len(seg["bbox"]) == 4
    assert len(client.get(f"/api/images/{iid}/annotations").json()) == 1
    assert client.post(f"/api/images/{iid}/segment", json={}).status_code == 422

    # commit it
    s = client.post(f"/api/images/{iid}/annotations", json={"class_id": cid2, "bbox": seg["bbox"], "polygon": seg["polygon"], "source": "sam"}).json()
    assert s["polygon"]

    # open-vocabulary proposals use the project's OWN label names (stub: first label, score 0.8)
    p = client.post(f"/api/images/{iid}/prelabel", json={"score_thresh": 0.5}).json()
    assert len(p["created"]) == 1 and p["created"][0]["class_id"] == cid and p["detector"] == "open_vocab"
    prop = p["created"][0]
    assert prop["status"] == "proposed"
    assert len(client.post(f"/api/images/{iid}/prelabel", json={"score_thresh": 0.1}).json()["created"]) == 2
    prop = client.post(f"/api/images/{iid}/prelabel", json={"score_thresh": 0.5}).json()["created"][0]

    # proposals are not exported until accepted
    def coco():
        z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/export?project_id={pid}&format=coco").content))
        return z, json.loads(z.read("labelassist_coco/annotations.json"))

    z, c = coco()
    assert len(c["annotations"]) == 2
    assert {x["name"] for x in c["categories"]} == {"traffic light", "bicycle"}
    assert any(n.startswith("labelassist_coco/images/") for n in z.namelist())

    # editing a proposal accepts it and marks it edited
    u = client.put(f"/api/annotations/{prop['id']}", json={"bbox": [1, 2, 30, 30]}).json()
    assert u["status"] == "accepted" and u["edited"] == 1
    assert len(coco()[1]["annotations"]) == 3

    # re-running prelabel replaces only unreviewed proposals; accept_all works
    client.post(f"/api/images/{iid}/prelabel", json={"score_thresh": 0.5})
    assert client.post(f"/api/images/{iid}/accept_all").json()["accepted"] == 1

    # YOLO export
    zy = zipfile.ZipFile(io.BytesIO(client.get(f"/api/export?project_id={pid}&format=yolo").content))
    names = zy.namelist()
    assert "labelassist_yolo/data.yaml" in names and any(n.endswith(".txt") and "/labels/" in n for n in names)
    label = next(n for n in names if "/labels/" in n)
    for line in zy.read(label).decode().strip().splitlines():
        cls, *vals = line.split()
        assert int(cls) in (0, 1) and all(0 <= float(v) <= 1 for v in vals)

    # worklog + stats
    assert client.post("/api/worklog", json={"image_id": iid, "annotator": "me", "mode": "assisted", "seconds": 12.5, "n_actions": 4, "n_annotations": 3}).status_code == 201
    csv_text = client.get(f"/api/worklog.csv?project_id={pid}").text
    assert "assisted" in csv_text and csv_text.startswith("id,image_id")
    assert any(r["source"] == "detector" for r in client.get(f"/api/stats?project_id={pid}").json())

    # delete cascade
    assert client.delete(f"/api/images/{iid}").status_code == 204
    assert client.get(f"/api/images?project_id={pid}").json() == []


def test_projects_are_isolated(client):
    p1, p2 = new_project(client, "medical"), new_project(client, "documents")
    c1 = client.post("/api/classes", json={"project_id": p1, "name": "nodule"}).json()["id"]
    client.post("/api/classes", json={"project_id": p2, "name": "nodule"})  # same name allowed in another project
    i2 = upload(client, p2)
    # a label of project 1 cannot be used on an image of project 2
    assert client.post(f"/api/images/{i2}/annotations", json={"class_id": c1, "bbox": [1, 1, 5, 5]}).status_code == 422
    assert [c["name"] for c in client.get(f"/api/classes?project_id={p1}").json()] == ["nodule"]
    assert client.get(f"/api/images?project_id={p1}").json() == []
    zc = zipfile.ZipFile(io.BytesIO(client.get(f"/api/export?project_id={p1}&format=coco").content))
    assert json.loads(zc.read("labelassist_coco/annotations.json"))["images"] == []
    # deleting a project removes its images and labels
    assert client.delete(f"/api/projects/{p2}").status_code == 204
    assert client.get(f"/api/images/{i2}/file").status_code == 404
    assert client.get(f"/api/classes?project_id={p2}").json() == []


def test_label_description_is_sent_to_the_ai(client):
    pid = new_project(client, "blood cells")
    cid = client.post("/api/classes", json={"project_id": pid, "name": "RBC", "prompt": "red blood cell"}).json()["id"]
    iid = upload(client, pid)
    r = client.post(f"/api/images/{iid}/prelabel", json={"score_thresh": 0.5}).json()
    assert r["created"][0]["class_id"] == cid  # stub detector answers with the prompt text, mapped back to the label
    u = client.put(f"/api/classes/{cid}", json={"prompt": ""}).json()
    assert u["prompt"] is None and u["name"] == "RBC"


def test_custom_detector_with_agnostic_class(client, monkeypatch):
    from app import config

    monkeypatch.setattr(config, "AGNOSTIC_CLASS", "product")
    pid = new_project(client, "shelves")
    iid = upload(client, pid, "s.png")
    r = client.post(f"/api/images/{iid}/prelabel", json={"detector": "custom", "score_thresh": 0.2, "create_missing": True}).json()
    assert len(r["created"]) == 2 and r["skipped_labels"] == {}
    assert {c["name"] for c in client.get(f"/api/classes?project_id={pid}").json()} == {"product"}


def test_migration_from_single_project_db(tmp_path, monkeypatch):
    """A database from the first version (no projects) is upgraded without losing annotations."""
    import sqlite3

    from app import config, db

    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE images (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL UNIQUE, original_name TEXT NOT NULL,
            width INTEGER NOT NULL, height INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE classes (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE);
        CREATE TABLE annotations (id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE, bbox TEXT NOT NULL, polygon TEXT,
            source TEXT NOT NULL DEFAULT 'manual', score REAL, status TEXT NOT NULL DEFAULT 'accepted',
            edited INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')));
        INSERT INTO images (filename, original_name, width, height) VALUES ('x.jpg', 'x.jpg', 10, 10);
        INSERT INTO classes (name) VALUES ('product');
        INSERT INTO annotations (image_id, class_id, bbox) VALUES (1, 1, '[0,0,1,1]');
    """)
    c.commit(); c.close()
    monkeypatch.setattr(config, "DB_PATH", path)
    db.init_db()
    c = db.connect()
    assert c.execute("SELECT name FROM projects WHERE id = 1").fetchone()[0] == "Default project"
    assert c.execute("SELECT project_id FROM images").fetchone()[0] == 1
    assert c.execute("SELECT project_id, name FROM classes").fetchone()[:] == (1, "product")
    assert c.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1
    c.execute("INSERT INTO projects (name) VALUES ('other')")
    c.execute("INSERT INTO classes (project_id, name) VALUES (2, 'product')")  # unique per project now
    c.close()
