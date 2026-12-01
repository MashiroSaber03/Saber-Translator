"""Add the upscale job kind and page asset role."""

from contextlib import closing
from pathlib import Path
import sqlite3

from .contracts import contract_sql


def convert(root: Path) -> None:
    statements = contract_sql("3.5.9").split(";")
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for table in ("jobs", "page_assets"):
            indexes = [row[0] for row in db.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL",
                (table,),
            )]
            prefix = f"CREATE TABLE {table}"
            ddl = next(statement for statement in statements if statement.lstrip().startswith(f"{prefix} ("))
            db.execute(ddl.replace(prefix, f"{prefix}_new", 1))
            db.execute(f"INSERT INTO {table}_new SELECT * FROM {table}")
            db.execute(f"DROP TABLE {table}")
            db.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
            for sql in indexes:
                db.execute(sql)
