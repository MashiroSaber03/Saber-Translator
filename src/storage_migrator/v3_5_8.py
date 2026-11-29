"""Store each model's connection parameters on the card and seed supplier defaults."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from src.backend_v2.serialization import canonical_json
from src.backend_v2.settings import online_models


def convert(root: Path) -> None:
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("SELECT owner_user_id,payload_json FROM app_settings WHERE domain=?",
                          (online_models.DOMAIN,)).fetchall()
        for owner, payload in rows:
            previous = json.loads(payload)
            if "connections" not in previous:
                online_models.validate_catalog(previous)
                continue
            connections = {row["id"]: row for row in previous["connections"]}
            defaults = {row["provider"]: row for row in connections.values()}
            models = []
            for row in previous["models"]:
                connection = connections[row.pop("connectionId")]
                models.append({**row, "connection": connection})
            catalog = online_models.validate_catalog({"providerDefaults": defaults, "models": models})
            db.execute("UPDATE app_settings SET payload_json=?,revision=revision+1 WHERE owner_user_id=? AND domain=?",
                       (canonical_json(catalog), owner, online_models.DOMAIN))
