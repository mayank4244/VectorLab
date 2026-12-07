from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .settings import settings


def connect() -> sqlite3.Connection:
    path = Path(settings.sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def initialize(db: sqlite3.Connection) -> None:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS documents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      title TEXT NOT NULL,
      source TEXT NOT NULL DEFAULT 'User supplied',
      created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS chunks (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
      ordinal INTEGER NOT NULL,
      text TEXT NOT NULL,
      embedding TEXT NOT NULL
    );
    """)
    db.commit()


def all_chunks(db: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = db.execute("""SELECT c.id, c.document_id, c.ordinal, c.text, c.embedding,
      d.title, d.source FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY c.id""").fetchall()
    return [{**dict(row), "embedding": json.loads(row["embedding"])} for row in rows]


def list_documents(db: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = db.execute("""SELECT d.id, d.title, d.source, d.created_at, COUNT(c.id) AS chunks
      FROM documents d LEFT JOIN chunks c ON c.document_id=d.id
      GROUP BY d.id ORDER BY d.id DESC""").fetchall()
    return [dict(row) for row in rows]
