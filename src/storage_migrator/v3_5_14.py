"""Store page feedback independently of the editable document."""

from contextlib import closing
from pathlib import Path
import sqlite3

from .contracts import contract_sql


def convert(root: Path) -> None:
    ddl = next(statement for statement in contract_sql("3.5.14").split(";")
               if statement.lstrip().startswith("CREATE TABLE page_review_feedback ("))
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(ddl)
