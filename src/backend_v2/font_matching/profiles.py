"""Per-owner, content-addressed font evidence. No network calls on catalog reads."""

from __future__ import annotations

import base64
from functools import lru_cache
import json
from pathlib import Path
import time

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.font_matching.config import VALEN_IDS, valen_protocol, valen_supports_shared_state
from src.backend_v2.font_matching.decisions import DecisionError, native_score, protocol_version
from src.backend_v2.font_matching.images import UnsupportedSample, cache_key, font_key, png, reference_views, specimens
from src.backend_v2.font_matching.rubrics import ATTRIBUTE_QUESTIONS, DETAIL_QUESTIONS, PROFILE_VERSION
from src.backend_v2.font_matching.valen_runtime import ValenDecisions
from src.backend_v2.timestamps import iso_utc, utcnow
from src.shared.model_catalog import MODELS_BY_ID
from src.storage_migrator.control import atomic_json, reject_links
from src.storage_migrator.paths import filesystem_path

STAGES = (ATTRIBUTE_QUESTIONS, DETAIL_QUESTIONS) * 2
# Without a concrete provider revision, don't treat alias responses as timeless.
_ALIAS_MAX_AGE = 7 * 86400


def model_key(config: dict) -> str:
    provider, model = config["provider"], config["model"]
    if provider == "valen":
        protocol = (valen_protocol(model), MODELS_BY_ID[VALEN_IDS[model]].revision)
    else:
        protocol = (protocol_version(provider), config["baseUrl"])
    return cache_key(provider, model, protocol, PROFILE_VERSION)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {"data": data, "checksum": cache_key(path.parent.name, path.name, data)})


def _read(path: Path) -> dict:
    reject_links(path)
    try:
        record = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}
    if isinstance(record, dict) and record.get("checksum") == cache_key(
        path.parent.name, path.name, record.get("data")
    ):
        return record["data"]
    return {}


@lru_cache(maxsize=768)
def _validated_entry(path: Path, provider: str, _stat: tuple) -> dict:
    record = _read(path)
    try:
        for index, stage in enumerate(record.get("answers", [])):
            if index >= len(STAGES) or stage.keys() != {q.name for q in STAGES[index]}:
                return {}
            for question in STAGES[index]:
                native_score(stage[question.name], question, provider, cached=True)
    except DecisionError:
        return {}
    return record


class FontArchive:
    """Only the worker publishes stages, inside its existing attempt fence."""

    def __init__(self, data_root: Path, config: dict):
        self.config = config
        root = filesystem_path(data_root / "font-profiles")
        user = root / cache_key(effective_owner_id())
        self.samples = user / "samples"
        self.key = model_key(config)
        self.directory = user / self.key
        for path in (root, user, self.samples, self.directory):
            reject_links(path)
        self.manifest = self.directory / "model.json"
        self.version = _read(self.manifest)
        if self.version.get("expiresAt", float("inf")) <= time.time():
            self.version = {}

    def clear(self):
        # Never remove shared measurements, other users' files or another model.
        for path in self.directory.glob("*.json"):
            reject_links(path)
            path.unlink(missing_ok=True)
        self.version = {}

    def begin(self, generation: str):
        self.version = {"generation": generation}
        _write(self.manifest, self.version)

    def identify(self, actual: str, adapter: tuple):
        self.version.update(actual=actual, adapter=cache_key(adapter))
        if actual in {"gpt-6-luna", "jev-latest", "gemini-decision-1"}:
            self.version["expiresAt"] = time.time() + _ALIAS_MAX_AGE
        _write(self.manifest, self.version)

    def entry(self, key: str) -> dict:
        if not self.version:
            return {}
        path = self.directory / f"{key}.json"
        try:
            stat = path.stat()
        except FileNotFoundError:
            return {}
        record = _validated_entry(path, self.config["provider"], (stat.st_ino, stat.st_size, stat.st_mtime_ns))
        if record.get("generation") != self.version["generation"]:
            return {}
        return record

    def publish(self, key: str, answers: list, *, failed: str = "", unsupported: str = ""):
        record = dict(
            generation=self.version["generation"],
            updatedAt=iso_utc(utcnow()),
            answers=answers,
            failed=failed,
            unsupported=unsupported,
        )
        _write(self.directory / f"{key}.json", record)

    def specimens(self, key: str, path: Path, *, images: bool, publish, check=None) -> dict:
        """Load only numerics for retrieval. Decode pixels for the shortlist alone."""
        target = self.samples / (f"{key}.views.json" if images else f"{key}.json")
        stored = _read(target)
        if stored:
            return stored
        from src.backend_v2.font_matching import strokes

        try:
            samples = specimens(path)
            if font_key(path) != key:
                raise DecisionError("字库在建立档案时发生变化，请更新档案")
        except OSError as exc:
            raise UnsupportedSample("无法读取字体文件") from exc
        a, b, _, d = samples
        optics, tapers = strokes.bands(samples, check)
        measured = dict(optics=optics, tapers=tapers, ladders=[strokes.pen_ladder(x, check) for x in (a, b)])
        views = [png(a), strokes.detail_card(a), reference_views(b)[0], strokes.detail_card(b), png(d)]
        encoded = {"images": [base64.b64encode(view).decode("ascii") for view in views]}

        def store():
            _write(self.samples / f"{key}.json", measured)
            _write(self.samples / f"{key}.views.json", encoded)

        publish(store)
        return encoded if images else measured


class Catalog:
    """One snapshot of the visible library and the active model's validated coverage."""

    def __init__(self, archive: FontArchive, fonts: list, paths: dict[str, Path], *, check=None):
        self.archive = archive
        self.names = {f["id"]: f["displayName"] for f in fonts}
        self.paths = paths
        self.keys = {}
        self.ready = {}
        self.failed = {}
        self.unsupported = {}
        self.pending = []
        self.remaining = {}
        timestamps = {}
        for i, fid in enumerate(self.names):
            if check and i % 8 == 0:
                check()
            try:
                key = font_key(paths[fid])
            except (OSError, KeyError):
                self.unsupported[fid] = "字体文件已移除或无读取权限"
                continue
            self.keys[fid] = key
            item = archive.entry(key)
            if item:
                timestamps[fid] = item["updatedAt"]
            answers = item.get("answers", [])
            if item.get("unsupported"):
                self.unsupported[fid] = item["unsupported"]
            elif len(answers) == len(STAGES):
                self.ready[fid] = answers
            else:
                if item.get("failed"):
                    self.failed[fid] = item["failed"]
                else:
                    self.pending.append(fid)
                remaining = STAGES[len(answers) :]
                single_question = (
                    archive.config["provider"] == "valen"
                    and not valen_supports_shared_state(archive.config["model"])
                )
                self.remaining[key] = sum(map(len, remaining)) if single_question else len(remaining)
        self.updated_at = max(timestamps.values(), default=None)
        self.token = cache_key(archive.config, archive.key, self.keys)
        self.revision = cache_key(self.token, archive.version, timestamps)

    def status(self) -> dict:
        return {
            "catalogToken": self.token,
            "revision": self.revision,
            "total": len(self.names),
            "ready": len(self.ready),
            "pending": len(self.pending),
            "failed": len(self.failed),
            "unsupported": len(self.unsupported),
            "updatedAt": self.updated_at,
            "estimatedRequests": sum(self.remaining.values()),
            "retryRequests": sum(self.remaining[key] for key in {self.keys[fid] for fid in self.failed}),
            "issues": [
                {"name": self.names[fid], "message": message}
                for fid, message in (self.failed | self.unsupported).items()
            ],
        }

    def targets(self, action: str) -> dict[str, str]:
        if action == "retry":
            ids = self.failed
        elif action == "rebuild":
            ids = self.keys
        else:
            ids = [*self.pending, *self.failed]
        return self.distinct(ids)

    def distinct(self, ids) -> dict[str, str]:
        # Copies of the same face share one profile and one spot in the shortlist.
        unique = {}
        for fid in ids:
            unique.setdefault(self.keys[fid], fid)
        return {fid: key for key, fid in unique.items()}
