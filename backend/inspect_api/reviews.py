"""Persist detected defects and their source assets in SQLite."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

MAX_CURSOR = 2**63 - 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    request_id TEXT PRIMARY KEY,
    preset TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    image BLOB NOT NULL,
    image_type TEXT NOT NULL,
    mask BLOB,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS defects (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    request_id TEXT NOT NULL REFERENCES inspections(request_id),
    detection TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'confirmed', 'rejected')),
    note TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT
);
"""

SELECT_DEFECT = """
SELECT d.*, i.preset, i.width, i.height, i.created_at, i.mask IS NOT NULL AS has_mask
FROM defects d JOIN inspections i ON i.request_id = d.request_id
"""


def _defect_record(row: sqlite3.Row) -> dict:
    request_id = row["request_id"]
    size = {"width": row["width"], "height": row["height"]}
    base = f"/api/v1/results/{request_id}"
    return {
        "id": row["id"],
        "request_id": request_id,
        "detection": json.loads(row["detection"]),
        "image": {"url": f"{base}/image", **size},
        "crack_mask": {"url": f"{base}/crack-mask.png", **size} if row["has_mask"] else None,
        "preset": row["preset"],
        "created_at": row["created_at"],
        "status": row["status"],
        "note": row["note"],
        "reviewed_at": row["reviewed_at"],
    }


class ReviewStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)

    def save(self, inspection: dict, assets: dict) -> list[str]:
        request_id = inspection["request_id"]
        detections = inspection["detections"]
        defect_ids = [f"{request_id}-{detection['id']}" for detection in detections]
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO inspections
                   (request_id, preset, width, height, image, image_type, mask, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (request_id, inspection["preset"], inspection["image"]["width"],
                 inspection["image"]["height"], assets["image"], assets["image_type"],
                 assets["mask"], datetime.now(UTC).isoformat()),
            )
            connection.executemany(
                "INSERT INTO defects (id, request_id, detection) VALUES (?, ?, ?)",
                ((defect_id, request_id, json.dumps(detection))
                 for defect_id, detection in zip(defect_ids, detections, strict=True)),
            )
        return defect_ids

    def get_media(self, request_id: str, *, mask: bool = False) -> tuple[bytes, str] | None:
        select = "SELECT mask, 'image/png'" if mask else "SELECT image, image_type"
        with self._connect() as connection:
            row = connection.execute(
                select + " FROM inspections WHERE request_id = ?", (request_id,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return row[0], row[1]

    def list_defects(self, limit: int, before: int | None) -> dict:
        last_sequence = MAX_CURSOR if before is None else before - 1
        with self._connect() as connection:
            rows = connection.execute(
                SELECT_DEFECT + " WHERE d.sequence <= ? ORDER BY d.sequence DESC LIMIT ?",
                (last_sequence, limit + 1),
            ).fetchall()
        return {
            "defects": [_defect_record(row) for row in rows[:limit]],
            "next_cursor": rows[limit - 1]["sequence"] if len(rows) > limit else None,
        }

    def get_defect(self, defect_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(SELECT_DEFECT + " WHERE d.id = ?", (defect_id,)).fetchone()
        return _defect_record(row) if row is not None else None

    def update_review(self, defect_id: str, status: str, note: str | None) -> dict | None:
        reviewed_at = None if status == "pending" else datetime.now(UTC).isoformat()
        with self._connect() as connection:
            connection.execute(
                """UPDATE defects SET status = ?, note = COALESCE(?, note), reviewed_at = ?
                   WHERE id = ? AND (status <> ? OR note <> COALESCE(?, note))""",
                (status, note, reviewed_at, defect_id, status, note),
            )
            row = connection.execute(SELECT_DEFECT + " WHERE d.id = ?", (defect_id,)).fetchone()
        return _defect_record(row) if row is not None else None
