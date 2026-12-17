"""SQLite history of leaf scans (with automatic upgrade of older history files)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    image_path TEXT,
    crop TEXT NOT NULL,
    disease TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL,
    infected_area_pct REAL,
    classical_label TEXT,
    summary TEXT
);
"""

# Columns added later. Existing databases are upgraded in connect().
EXTRA_COLUMNS = {
    "risk": "TEXT",
    "lesion_count": "INTEGER",
    "plant_name": "TEXT",
    "notes": "TEXT",
}


def _upgrade(conn: sqlite3.Connection) -> None:
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(scans)")}
    for name, kind in EXTRA_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE scans ADD COLUMN {name} {kind}")
    conn.commit()


def connect(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    conn.commit()
    _upgrade(conn)
    return conn


@contextmanager
def session(db_path: Path):
    """Open a connection and always close it (sqlite's own 'with' does not close)."""
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def add_scan(
    conn: sqlite3.Connection,
    *,
    image_path: str | None,
    crop: str,
    disease: str,
    label: str,
    confidence: float | None,
    infected_area_pct: float | None,
    classical_label: str,
    summary: str,
    risk: str | None = None,
    lesion_count: int | None = None,
    plant_name: str | None = None,
    notes: str | None = None,
) -> int:
    created = datetime.now().strftime("%Y-%m-%d %H:%M")
    cur = conn.execute(
        """
        INSERT INTO scans (
            created_at, image_path, crop, disease, label, confidence,
            infected_area_pct, classical_label, summary,
            risk, lesion_count, plant_name, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            created,
            image_path,
            crop,
            disease,
            label,
            confidence,
            infected_area_pct,
            classical_label,
            summary,
            risk,
            lesion_count,
            plant_name,
            notes,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_scans(conn: sqlite3.Connection, limit: int = 100) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)))


def list_plant_scans(conn: sqlite3.Connection, plant_name: str) -> list[sqlite3.Row]:
    """Oldest first, for the per-plant progress chart."""
    return list(
        conn.execute("SELECT * FROM scans WHERE plant_name = ? ORDER BY id ASC", (plant_name,))
    )


def plant_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT DISTINCT plant_name FROM scans WHERE plant_name IS NOT NULL AND plant_name != '' ORDER BY plant_name"
    )
    return [row["plant_name"] for row in rows]


def delete_scan(conn: sqlite3.Connection, scan_id: int) -> None:
    conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
    conn.commit()
