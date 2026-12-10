"""Keep production references and review findings for continuation images."""

from contextlib import closing
from pathlib import Path
import sqlite3


def convert(root: Path) -> None:
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("ALTER TABLE continuation_image_versions ADD COLUMN generation_json TEXT")
        db.execute("ALTER TABLE continuation_image_versions ADD COLUMN review_json TEXT")
        db.execute("ALTER TABLE continuation_project_reference_assets ADD COLUMN is_style BOOLEAN DEFAULT '1' NOT NULL")
        db.execute("ALTER TABLE continuation_project_reference_assets ADD COLUMN scene_references_json TEXT")
