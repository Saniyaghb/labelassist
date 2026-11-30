"""Tiny SQLite layer (no ORM, easy to read in the report)."""
import json
import sqlite3
from typing import Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL UNIQUE,      -- stored name inside data/images
    original_name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS classes (    -- the user's label set; one per project, nothing hard-coded
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    prompt TEXT,                        -- optional description for the AI, e.g. name "RBC" -> "red blood cell"
    UNIQUE (project_id, name)
);
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    bbox TEXT NOT NULL,                 -- JSON [x, y, w, h] in pixels
    polygon TEXT,                       -- JSON [[x, y], ...] or NULL (box-only)
    source TEXT NOT NULL DEFAULT 'manual',    -- manual | sam | detector
    score REAL,                         -- model confidence (detector only)
    status TEXT NOT NULL DEFAULT 'accepted',  -- accepted | proposed
    edited INTEGER NOT NULL DEFAULT 0,  -- 1 if a human changed the geometry after creation
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_ann_image ON annotations(image_id);
CREATE TABLE IF NOT EXISTS worklog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL,
    annotator TEXT NOT NULL,
    mode TEXT NOT NULL,                 -- manual | assisted
    seconds REAL NOT NULL,
    n_actions INTEGER NOT NULL,
    n_annotations INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


INDEXES = """
CREATE INDEX IF NOT EXISTS idx_img_project ON images(project_id);
CREATE INDEX IF NOT EXISTS idx_cls_project ON classes(project_id);
"""


def _columns(c: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})")}


def _migrate(c: sqlite3.Connection) -> None:
    """Upgrade a database from the first version (no projects, one global label set).

    Old images and classes are moved into a project called "Default project". SQLite cannot change a
    UNIQUE constraint in place, so the classes table is rebuilt (foreign keys are off during the copy so
    that annotations are kept).
    """
    if "project_id" in _columns(c, "images") and "project_id" in _columns(c, "classes"):
        if "prompt" not in _columns(c, "classes"):
            c.execute("ALTER TABLE classes ADD COLUMN prompt TEXT")
        return
    c.execute("INSERT OR IGNORE INTO projects (id, name) VALUES (1, 'Default project')")
    if "project_id" not in _columns(c, "images"):
        c.execute("ALTER TABLE images ADD COLUMN project_id INTEGER NOT NULL DEFAULT 1 REFERENCES projects(id) ON DELETE CASCADE")
    if "project_id" not in _columns(c, "classes"):
        c.executescript("""
            CREATE TABLE classes_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                prompt TEXT,
                UNIQUE (project_id, name)
            );
            INSERT INTO classes_new (id, project_id, name) SELECT id, 1, name FROM classes;
            DROP TABLE classes;
            ALTER TABLE classes_new RENAME TO classes;
        """)


def init_db() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(config.DB_PATH)
    try:
        c.execute("PRAGMA foreign_keys = OFF")  # needed while _migrate rebuilds a table
        c.executescript(SCHEMA)
        _migrate(c)
        c.executescript(INDEXES)
        if c.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0:
            c.execute("INSERT INTO projects (name) VALUES ('My first project')")
        c.commit()
    finally:
        c.close()


def connect() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def get_db() -> Iterator[sqlite3.Connection]:
    """FastAPI dependency: one connection per request."""
    c = connect()
    try:
        yield c
        c.commit()
    finally:
        c.close()


def ann_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["bbox"] = json.loads(d["bbox"])
    d["polygon"] = json.loads(d["polygon"]) if d["polygon"] else None
    return d
