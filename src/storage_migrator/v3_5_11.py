"""Store manual reading order independently from the native text layers."""

from contextlib import closing
from pathlib import Path
import sqlite3


def convert(root: Path) -> None:
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("ALTER TABLE pages ADD COLUMN reading_order_json TEXT")
