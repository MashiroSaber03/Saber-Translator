"""Keep adopted continuation episodes when another episode is started."""

from contextlib import closing
from pathlib import Path
import sqlite3

from .contracts import contract_sql


def convert(root: Path) -> None:
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        table = "continuation_projects"
        indexes = [row[0] for row in db.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL",
            (table,),
        )]
        ddl = next(statement for statement in contract_sql("3.5.12").split(";")
                   if statement.lstrip().startswith(f"CREATE TABLE {table} ("))
        db.execute(ddl.replace(f"CREATE TABLE {table}", f"CREATE TABLE {table}_new", 1))
        fields = "id, owner_user_id, book_id, source_run_id, revision, payload_json, created_at, updated_at"
        db.execute(f"INSERT INTO {table}_new ({fields}) SELECT {fields} FROM {table}")
        db.execute(f"DROP TABLE {table}")
        db.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
        for sql in indexes:
            db.execute(sql)
        db.execute("ALTER TABLE continuation_image_versions ADD COLUMN dialogue_layout_json TEXT")
