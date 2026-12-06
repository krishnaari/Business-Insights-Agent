"""Cloud database access. SQLite locally; the same DDL runs on a PostgreSQL-compatible cloud database."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import DB_PATH, SQL_DIR


def connect(path: Path | str = DB_PATH, create: bool = False) -> sqlite3.Connection:
    if not create and not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; run `bia init` first")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    if create:
        for f in sorted(SQL_DIR.glob("0*.sql")):
            con.executescript(f.read_text())
    return con


def query(con: sqlite3.Connection, sql: str, params: tuple | dict = ()) -> list[dict]:
    return [dict(r) for r in con.execute(sql, params).fetchall()]
