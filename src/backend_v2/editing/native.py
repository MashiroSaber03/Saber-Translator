"""Small, filesystem-only adapter to the pinned PhotoCraft Rust engine.

Page scripts can only request the registered page commands. Saber resolves
the project's assets, fonts and filesystem paths before invoking Rust.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, wait
from contextlib import contextmanager
from dataclasses import dataclass
from copy import deepcopy
from functools import cache
import json
import base64
import hashlib
import logging
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event, Thread
from time import perf_counter
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageOps
from sqlalchemy import insert, select, update

from src.backend_v2.local_runtime import owned_process
from src.backend_v2.rendering.fonts import (
    automatic_font_limits, character_font_style, editor_font_files, resolve_font_path,
)
from src.backend_v2.serialization import canonical_json
from src.backend_v2.storage.assets import AssetStorageService, is_image_translation_pointer
from src.backend_v2.storage.schema import assets, bubbles, page_assets, pages
from src.backend_v2.timestamps import utcnow
from src.core.config_models import BubbleState, validate_bubble_payload
from src.shared.path_helpers import resource_path


LOGGER = logging.getLogger("saber.editing")
SLOW_EDIT_SECONDS = 2
PREVIEW_CHECK_SECONDS = 0.75
PREVIEW_WORKERS = 2
KERNEL_TIMEOUT = 120
# A stalled OS launch can outlive its preview. Keep its slot until the child
# has actually been reaped. Waiting revisions stay with the render executor.
_PREVIEW_SLOTS = BoundedSemaphore(PREVIEW_WORKERS)


@contextmanager
def time_edit(stage: str, page_id: str, revision: int | None = None):
    started = perf_counter()
    details = {}
    try:
        yield details
    finally:
        elapsed = perf_counter() - started
        if elapsed >= SLOW_EDIT_SECONDS:
            LOGGER.warning("编辑耗时 page=%s rev=%s %s=%.0fms %s", page_id, revision, stage,
                           elapsed * 1000, " ".join(f"{key}={value}" for key, value in details.items()))


@cache
def _windows_locale() -> str | None:
    # The same HKCU value as PhotoCraft, without spawning reg.exe on every edit.
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\International") as key:
            return winreg.QueryValueEx(key, "LocaleName")[0]
    except OSError:
        return None


def _editor_env() -> dict[str, str]:
    env = {**os.environ, "PHOTOCRAFT_NO_SYSTEM_FONTS": "1"}
    if os.name == "nt" and not env.get("PHOTOCRAFT_LOCALE", "").strip():
        locale = _windows_locale()
        if locale:
            env["PHOTOCRAFT_LOCALE"] = locale
    return env


class RenderSuperseded(Exception):
    """A newer committed revision owns this preview."""


def _start_preview(run: Callable[[], dict], check: Callable[[], None]) -> Future[dict]:
    result: Future[dict] = Future()

    def execute() -> None:
        try:
            result.set_result(run())
        except BaseException as exc:
            result.set_exception(exc)
        finally:
            _PREVIEW_SLOTS.release()

    # Do not enqueue documents behind blocked launches, or make Python wait
    # for an uninterruptible CreateProcess call at interpreter shutdown.
    while not _PREVIEW_SLOTS.acquire(timeout=PREVIEW_CHECK_SECONDS):
        check()
    try:
        Thread(target=execute, name="preview-io", daemon=True).start()
    except BaseException:
        _PREVIEW_SLOTS.release()
        raise
    return result


# Native layers own these fields. Everything else (OCR, source text, repair
# preferences, detection geometry) remains database business data.
NATIVE_BUBBLE_FIELDS = frozenset({
    "translatedText", "coords", "position", "fontSize", "textColor", "textDirection",
    "rotationAngle", "inlineAlign", "blockAlign", "lineSpacing", "strokeEnabled",
    "strokeColor", "strokeWidth", "richText",
})


@dataclass
class EditingResult:
    document: bytes | None
    bubbles: list[dict]
    width: int
    height: int
    translated: bytes | None = None
    clean: bytes | None = None
    text: bytes | None = None
    user_mask: bytes | None = None
    clean_asset_id: str | None = None
    upscaled_asset_id: str | None = None
    layers: list[dict] | None = None
    commands: list[dict] | None = None

    @property
    def translated_size(self) -> tuple[int, int]:
        factor = 2 if self.upscaled_asset_id is not None else 1
        return self.width * factor, self.height * factor


class NativeEditor:
    def __init__(self, storage: AssetStorageService):
        self.storage = storage

    def _matches_clean_pixels(self, page_id: str, base_path: Path, clean_path: Path, *,
                              normalize_source: bool) -> bool:
        if not base_path.is_file():
            return False
        with Image.open(base_path) as previous, Image.open(clean_path) as updated:
            if getattr(previous, "n_frames", 1) != 1:
                return False
            ImageOps.exif_transpose(previous, in_place=True)
            clean_size = updated.size
            if previous.size != clean_size:
                return False
            clean_pixels = updated.convert("RGBA").tobytes()
            if previous.convert("RGBA").tobytes() == clean_pixels:
                return True
        if not normalize_source:
            return False
        # Imported images and the native clean PNG can be decoded by different libraries.
        reference_path = clean_path.with_name("source-background.png")
        self.invoke({"pageId": page_id, "source": str(base_path), "clean": str(reference_path), "fonts": []})
        with Image.open(reference_path) as reference:
            return reference.size == clean_size and reference.convert("RGBA").tobytes() == clean_pixels

    def font_files(self, connection, page_id=None, documents=None):
        return editor_font_files(connection, self.storage, page_id, documents)

    @staticmethod
    def _project_document(payload: bytes) -> dict:
        try:
            with ZipFile(BytesIO(payload)) as archive:
                document = json.loads(archive.read("manifest.json"))["document"]
            if not isinstance(document, dict):
                raise ValueError("document must be an object")
            return document
        except (BadZipFile, KeyError, TypeError, ValueError) as exc:
            raise ValueError("无效的精细编辑文档") from exc

    @staticmethod
    def _background(document: dict) -> dict:
        """Compare the content that survives the native text-hidden clean export."""
        document = deepcopy(document)
        metadata = document.get("metadata", {})
        metadata["text"] = [item for item in metadata.get("text", []) if item[0] != "saber.page"]
        layers = list(document.get("layers", []))
        while layers:
            layer = layers.pop()
            content = layer.get("content", {})
            if content.get("kind") == "text":
                layer["content"] = {"kind": "text"}
            else:
                layers.extend(content.get("children", []))
        return document

    @staticmethod
    def _legacy_document(document: dict) -> str | None:
        """Return the migration needed; only old text metadata needs the stored text."""
        text = dict(document.get("metadata", {}).get("text", []))
        metadata = json.loads(text.get("saber.page", "{}"))
        if any("translatedText" in entry.get("payload", {}) or "richText" in entry.get("payload", {})
               for entry in metadata.get("bubbles", {}).values()):
            return "text"
        layers = list(document.get("layers", []))
        while layers:
            layer = layers.pop()
            if layer["id"] == metadata.get("background"):
                if layer["content"]["kind"] != "raster":
                    return "background"
                break
            layers.extend(layer.get("content", {}).get("children", []))
        return None

    @staticmethod
    def page_bubbles(connection, page_id):
        return [{"bubbleId": row.id, "fontId": row.font_id, "payload": json.loads(row.payload_json)}
                for row in connection.execute(select(bubbles).where(
                    bubbles.c.page_id == page_id).order_by(bubbles.c.ordinal))]

    def read_document(self, connection, page_id):
        path = connection.execute(select(assets.c.relative_path).join(page_assets,
            page_assets.c.asset_id == assets.c.id).where(
                page_assets.c.page_id == page_id, page_assets.c.role == "editor_document")).scalar_one_or_none()
        if path is not None:
            payload = self.storage.resolve_relative_path(path).read_bytes()
            if not self._legacy_document(self._project_document(payload)):
                return payload
        # Read-only compatibility: old published images are never changed here.
        return self.prepare(connection, page_id).document

    def prepare_commit(self, connection, page_id, revision, documents, *, fields=None, **producer):
        """Prepare under a read snapshot; return the existing transaction's publisher."""
        stored = self.page_bubbles(connection, page_id)
        changes = self.changed_fields(stored, documents)
        for bubble_id, keys in (fields or {}).items():
            if bubble_id in changes:
                changes[bubble_id].update(set(keys) & (NATIVE_BUBBLE_FIELDS | {"fontId"}))
        if (not any(changes.values())
                and [item["bubbleId"] for item in stored] == [item["bubbleId"] for item in documents]):
            return lambda writer: self._publish_bubbles(writer, page_id, revision, documents)
        result = self.prepare(connection, page_id, documents=documents, fields=changes)
        return lambda writer: self.publish(writer, page_id, revision, result, **producer)

    @staticmethod
    def changed_fields(stored, documents):
        """Identify what a producer changed relative to its stored input."""
        previous = {item["bubbleId"]: item for item in stored}
        changes = {}
        for item in documents:
            bubble_id = item["bubbleId"]
            if bubble_id not in previous:
                continue
            old = previous[bubble_id]
            changes[bubble_id] = {key for key in NATIVE_BUBBLE_FIELDS
                                  if item["payload"].get(key) != old["payload"].get(key)}
            if item["fontId"] != old["fontId"]:
                changes[bubble_id].add("fontId")
        return changes

    @staticmethod
    def invoke(request: dict, *, revision: int | None = None, superseded: Callable[[], bool] | None = None) -> dict:
        executable = Path(resource_path("native/saber-editor.exe" if os.name == "nt" else "native/saber-editor"))
        if not executable.is_file():
            raise RuntimeError("缺少编辑内核，请退出后重新启动以准备内核；发行包请重新完整解压")
        cancelled = Event()
        process: subprocess.Popen | None = None

        def run() -> dict:
            nonlocal process
            with time_edit("kernel", request["pageId"], revision) as timings:
                payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
                with owned_process([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, env=_editor_env(), spawn_timings=timings) as child:
                    # Publish the handle before checking cancellation. A late launch
                    # must never receive paths into a discarded preview directory.
                    process = child
                    if cancelled.is_set():
                        raise RenderSuperseded
                    spawned = perf_counter()
                    try:
                        output = child.communicate(payload, timeout=KERNEL_TIMEOUT)[0]
                    finally:
                        timings["communicate_ms"] = round((perf_counter() - spawned) * 1000)
                received = perf_counter()
                try:
                    answer = json.loads(output)
                except (ValueError, UnicodeError) as exc:
                    raise RuntimeError("PhotoCraft 编辑内核未返回有效结果") from exc
                finally:
                    timings["decode_ms"] = round((perf_counter() - received) * 1000)
            if child.returncode or not answer.get("ok"):
                raise ValueError(answer.get("error", "PhotoCraft 编辑失败"))
            return answer["document"]

        if superseded is None:
            return run()
        deadline = perf_counter() + KERNEL_TIMEOUT

        def check() -> None:
            if superseded():
                raise RenderSuperseded
            if perf_counter() >= deadline:
                raise subprocess.TimeoutExpired([str(executable)], KERNEL_TIMEOUT)

        result = _start_preview(run, check)
        try:
            while not wait([result], timeout=PREVIEW_CHECK_SECONDS).done:
                check()
            return result.result()
        finally:
            if not result.done():
                cancelled.set()
                if process is not None:
                    process.kill()
                    wait([result])

    @staticmethod
    def fit_payloads(payloads, *, minimum=1, maximum=80, fonts=None, size_limits=None):
        """Compatibility/pipeline input; measurement stays in the native text engine."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (1, 1), "white").save(root / "source.png")
            paths = {str(payload["fontFamily"]) for payload in payloads}
            catalog = list(fonts) if fonts is not None else []
            by_path = {item["path"]: item["id"] for item in catalog}
            for path in paths - by_path.keys():
                catalog.append(dict(id=path, path=path))
                by_path[path] = path
            documents = [dict(bubbleId=str(index), fontId=by_path[str(payload["fontFamily"])],
                              payload={key: value for key, value in payload.items() if key != "fontFamily"})
                         for index, payload in enumerate(payloads)]
            result = NativeEditor.invoke(dict(pageId="fit", source=str(root / "source.png"),
                bubbles=documents, fonts=catalog,
                fitText=[item["bubbleId"] for item in documents], minFontSize=minimum, maxFontSize=maximum,
                maxFontSizes=size_limits))
            return {item["bubbleId"]: item["fontSize"] for item in result["fontFits"]}

    def fit_text(self, connection, page_id, ids, *, documents=None, fields=None):
        temporary_root = self.storage.data_root / "temp" / "editing"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=temporary_root) as directory:
            path = Path(directory) / "page.pcraft"
            document = (self.prepare(connection, page_id, documents=documents, fields=fields).document
                        if documents is not None else self.read_document(connection, page_id))
            path.write_bytes(document)
            limits = automatic_font_limits({item["bubbleId"]: item["payload"] for item in documents}) if documents is not None else None
            return self.invoke(dict(pageId=page_id, project=str(path),
                fonts=self.font_files(connection, page_id, documents), fitText=ids, maxFontSizes=limits))["fontFits"]

    @staticmethod
    def render_image(image, payloads):
        """Pure algorithm entry point for existing pipeline/plug-in callers."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            image.save(root / "source.png", format="PNG")
            font_paths = {str(payload["fontFamily"]) for payload in payloads}
            documents = []
            for index, payload in enumerate(payloads):
                value = dict(payload)
                font = value.pop("fontFamily")
                documents.append(dict(bubbleId=str(index), fontId=font, payload=value))
            NativeEditor.invoke(dict(pageId="render", source=str(root / "source.png"),
                                     bubbles=documents, fonts=[dict(id=path, path=path) for path in font_paths],
                                     png=str(root / "result.png")))
            with Image.open(root / "result.png") as output:
                return output.convert("RGB")

    def export_psd(self, connection, page_id: str) -> bytes:
        temporary_root = self.storage.data_root / "temp" / "editing"
        temporary_root.mkdir(parents=True, exist_ok=True)
        image_translation = connection.execute(
            select(assets.c.relative_path).join(page_assets, page_assets.c.asset_id == assets.c.id)
            .where(page_assets.c.page_id == page_id, is_image_translation_pointer(page_assets))
        ).scalar_one_or_none()
        with TemporaryDirectory(dir=temporary_root) as directory:
            root = Path(directory)
            request = dict(pageId=page_id, psd=str(root / "page.psd"))
            if image_translation is not None:
                request.update(source=str(self.storage.resolve_relative_path(image_translation)), fonts=[])
            else:
                (root / "document.pcraft").write_bytes(self.read_document(connection, page_id))
                request.update(project=str(root / "document.pcraft"), fonts=self.font_files(connection, page_id))
            self.invoke(request)
            return (root / "page.psd").read_bytes()

    def _legacy_typography(self, connection, item, previous, default_font, fields):
        """Materialize pre-native spacing once as ordinary paragraph data."""
        old = previous.get(item.get("sourceBubbleId", item["bubbleId"]), {}).get("payload", {})
        if old.get("richText") is not None or not old.get("translatedText"):
            return item
        item = deepcopy(item)
        payload = item["payload"]
        size = max(float(old["fontSize"]), 1)
        # The Python renderer used +3 px between columns and +5 px between rows.
        spacing = (int(size * old["lineSpacing"]) + (3 if old["textDirection"] == "vertical" else 5)) / size
        if "lineSpacing" in fields or payload["lineSpacing"] != old["lineSpacing"]:
            spacing = payload["lineSpacing"]
        rich = payload.get("richText")
        length = len(payload["translatedText"].encode("utf-8"))
        if rich is None:
            face = character_font_style(resolve_font_path(connection, self.storage, item["fontId"] or default_font))
            color = payload["textColor"]
            rich = {"runs": [{"len": length, "style": {**face, "size_pt": payload["fontSize"],
                "color": {"mode": "Rgb", "c": [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)] + [0], "alpha": 1}}}],
                "paragraphs": []}
            payload["richText"] = rich
        if not rich.get("paragraphs"):
            rich["paragraphs"] = [{"len": length, "style": {
                "align": {"start": "Left", "center": "Center", "end": "Right"}[payload["inlineAlign"]]}}]
        for paragraph in rich["paragraphs"]:
            style = paragraph["style"]
            if "lineSpacing" in fields or style.get("auto_leading", old["lineSpacing"]) == old["lineSpacing"]:
                style["auto_leading"] = spacing
        return item

    def prepare(self, connection, page_id: str, *, documents=None, uploaded: bytes | None = None,
                render: bool = False, repair: bytes | None = None, text_only: bool = False,
                mask_override: bytes | None = None, background: bytes | None = None, fields=None,
                layer_style: dict[str, object] | None = None, clean_only: bool = False,
                layer_edits: list[dict] | None = None, layer_image: bytes | None = None,
                inspect_layers: bool = False, inspect_commands: bool = False,
                layer_id: int | None = None, preview_view: dict | None = None,
                upscaled_asset_id: str | None = None, reuse_upscale: bool = True, fit_canvas: bool = False,
                superseded: Callable[[], bool] | None = None) -> EditingResult:
        page = connection.execute(select(pages).where(pages.c.id == page_id)).mappings().one()
        pointer_rows = list(connection.execute(select(page_assets.c.role, page_assets.c.asset_id,
                            page_assets.c.input_source_revision, page_assets.c.input_document_revision,
                            page_assets.c.parent_asset_id, assets.c.relative_path, assets.c.width, assets.c.height,
                            is_image_translation_pointer(page_assets).label("image_translation"))
                    .join(assets, assets.c.id == page_assets.c.asset_id)
                    .where(page_assets.c.page_id == page_id)))
        pointers = {row.role: self.storage.resolve_relative_path(row.relative_path) for row in pointer_rows}
        records = {row.role: row for row in pointer_rows}
        inspect = inspect_layers or inspect_commands
        if (inspect or layer_edits is not None) and any(row.image_translation for row in pointer_rows):
            raise ValueError("生图翻译成品是整张图片，不能作为可编辑图层操作")
        current = pointers["editor_document"].read_bytes() if "editor_document" in pointers else None
        current_document = self._project_document(current) if current is not None else None
        legacy = self._legacy_document(current_document) if current_document is not None else None
        clean = records.get("clean")
        clean_is_current = (current_document is not None and not legacy and clean is not None
                            and clean.input_source_revision == page["source_revision"]
                            and clean.input_document_revision == page["document_revision"]
                            and pointers["clean"].is_file())
        preview = layer_edits is not None and render
        writing = not (preview or inspect) and (
            documents is not None or uploaded is not None or repair is not None or layer_edits is not None
            or mask_override is not None or background is not None or layer_style is not None
            or current is None or legacy is not None
        )
        needs_stored = current is None or (documents is None and (
            legacy == "text" or writing or not (render or text_only or inspect)
        ))
        stored = self.page_bubbles(connection, page_id) if needs_stored else []
        if documents is None and uploaded is None and (current is None or legacy == "text"):
            documents = stored
        if current is None and documents is not None:
            previous = {item["bubbleId"]: item for item in stored}
            documents = [self._legacy_typography(connection, item, previous, page["default_font_id"],
                         (fields or {}).get(item["bubbleId"], ())) for item in documents]
        business = {item["bubbleId"]: item["payload"] for item in (documents if documents is not None else stored)}
        temporary_root = self.storage.data_root / "temp" / "editing"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=temporary_root) as directory:
            root = Path(directory)
            with time_edit("fonts", page_id, page["document_revision"]):
                request = {"pageId": page_id, "fonts": self.font_files(connection, page_id, documents),
                           "defaultFontId": page["default_font_id"]}
            if writing:
                request["output"] = str(root / "document.pcraft")
            if layer_style is not None:
                request["layerStyle"] = layer_style
            if inspect:
                request["inspectCommands" if inspect_commands else "inspectLayers"] = True
                request["layerId"] = layer_id
            if preview_view:
                request["preview"] = preview_view
            if layer_edits is not None:
                from src.backend_v2.editing.layer_edits import layer_commands

                source = records["source"]
                request["commands"] = layer_commands(layer_edits, source.width, source.height,
                                                     root=root, image=layer_image, preview=preview)
            if uploaded is not None:
                (root / "input.pcraft").write_bytes(uploaded)
                request["project"] = str(root / "input.pcraft")
            elif "editor_document" in pointers:
                request["project"] = str(pointers["editor_document"])
            else:
                request["source"] = str(pointers["source"])
                if "clean" in pointers:
                    request["base"] = str(pointers["clean"])
            if background is not None:
                (root / "background.png").write_bytes(background)
                if "project" in request:
                    request["baseUpdate"] = str(root / "background.png")
                else:
                    request["base"] = str(root / "background.png")
            if documents is not None:
                request["bubbles"] = []
                for item in documents:
                    bubble_id = item["bubbleId"]
                    keys = fields.get(bubble_id) if fields is not None else None
                    patch = (current is not None and legacy != "text"
                             and keys is not None and not item.get("replace"))
                    selected = keys & NATIVE_BUBBLE_FIELDS if patch else NATIVE_BUBBLE_FIELDS
                    spec = dict(bubbleId=bubble_id,
                                payload={key: value for key, value in item["payload"].items() if key in selected},
                                fields=sorted(keys or ()))
                    if not patch or "fontId" in keys:
                        spec["fontId"] = item["fontId"] or page["default_font_id"]
                    if current is not None and "sourceBubbleId" in item:
                        spec["sourceBubbleId"] = item["sourceBubbleId"]
                    if fit_canvas:
                        spec["fitCanvas"] = True
                    request["bubbles"].append(spec)
            if uploaded is None and (current is None or legacy or mask_override is not None):
                request["userMask"] = str(pointers["user_mask"]) if "user_mask" in pointers else None
                if mask_override is not None:
                    (root / "user-mask.png").write_bytes(mask_override)
                    request["userMask"] = str(root / "user-mask.png")
            if repair is not None:
                (root / "repair.png").write_bytes(repair)
                request["repair"] = str(root / "repair.png")
            if render:
                request["png"] = str(root / "translated.png")
                upscaled_clean = records.get("upscaled_clean")
                if upscaled_asset_id is not None:
                    record = self.storage.get_record(upscaled_asset_id)
                    if record is None:
                        raise ValueError("超分底图资源不存在")
                    request["upscaledBase"] = str(self.storage.resolve_relative_path(record.relative_path))
                elif (reuse_upscale and clean_is_current and upscaled_clean is not None
                      and upscaled_clean.parent_asset_id == clean.asset_id
                      and uploaded is None and repair is None and background is None and layer_style is None):
                    upscaled_asset_id = upscaled_clean.asset_id
                    request["upscaledBase"] = str(pointers["upscaled_clean"])
            if clean_only or (render and not preview and upscaled_asset_id is None and (writing or not clean_is_current)):
                request["clean"] = str(root / "clean.png")
            if text_only:
                request["text"] = str(root / "text.png")
            projection = self.invoke(request, revision=page["document_revision"], superseded=superseded)
            source = records["source"]
            if inspect_commands:
                return EditingResult(None, [], source.width, source.height, commands=projection["commands"])
            if (projection["width"], projection["height"]) != (source.width, source.height):
                raise ValueError("漫画页面需要保持原图尺寸，请使用图层变换调整内容")
            if inspect_layers:
                return EditingResult(None, [], source.width, source.height, layers=projection["layers"])
            projected = []
            for bubble in projection["bubbles"]:
                defaults = BubbleState().to_dict()
                defaults.pop("fontFamily")
                origin = business.get(bubble["bubbleId"])
                if origin is None:
                    defaults["autoTextDirection"] = bubble["payload"].get("textDirection", defaults["autoTextDirection"])
                defaults.update({key: value for key, value in (origin or {}).items()
                                 if key not in NATIVE_BUBBLE_FIELDS})
                defaults.update(bubble["payload"])
                # New layers start at their projected position. On a legacy
                # layer's first native move retain the position before the edit.
                if writing and "sourceRegion" not in defaults and (
                    origin is None or origin["coords"] != defaults["coords"]
                    or origin["rotationAngle"] != defaults["rotationAngle"]
                ):
                    original = origin or defaults
                    defaults["sourceRegion"] = {
                        "assetId": source.asset_id, "coords": original["coords"], "rotationAngle": original["rotationAngle"],
                    }
                bubble["payload"] = validate_bubble_payload(defaults, render=False)
                projected.append(bubble)
            user_mask = base64.b64decode(projection["userMask"], validate=True) if projection.get("userMask") else None
            if user_mask is not None:
                from src.backend_v2.operations.masks import read_user_mask

                with read_user_mask(BytesIO(user_mask)) as mask:
                    if mask.size != (projection["width"], projection["height"]):
                        raise ValueError("手动修复范围尺寸与原图不一致")
            document = (root / "document.pcraft").read_bytes() if writing else None
            clean_path = root / "clean.png" if "clean" in request else None
            # A clean pointer is valid for the next revision only if it was valid
            # for this snapshot and the saved document still has that background.
            # Pending graphic/repair edits therefore cannot mark an older clean
            # image as current when a text edit follows them.
            clean_asset_id = None
            if clean_path is not None:
                base = clean or source
                if self._matches_clean_pixels(
                    page_id, pointers[base.role], clean_path,
                    normalize_source=base.asset_id == source.asset_id and background is None and repair is None,
                ):
                    clean_asset_id = base.asset_id
            elif clean_is_current and document is not None:
                if self._background(current_document) == self._background(self._project_document(document)):
                    clean_asset_id = clean.asset_id
            return EditingResult(document if writing else
                                 (current if not render and not text_only else None), projected,
                                 projection["width"], projection["height"],
                                 (root / "translated.png").read_bytes() if render else None,
                                 clean_path.read_bytes() if clean_path is not None else None,
                                 (root / "text.png").read_bytes() if text_only else None, user_mask,
                                 clean_asset_id, upscaled_asset_id)

    def publish(self, connection, page_id: str, revision: int, result: EditingResult,
                *, render_request_id=None, operation_id=None, job_step_id=None, checkpoint=None):
        source_revision = connection.execute(select(pages.c.source_revision).where(pages.c.id == page_id)).scalar_one()
        if result.clean_asset_id is not None and result.clean is None:
            connection.execute(update(page_assets).where(page_assets.c.page_id == page_id,
                page_assets.c.role == "clean", page_assets.c.asset_id == result.clean_asset_id,
                page_assets.c.input_source_revision == source_revision).values(input_document_revision=revision))
        if result.document is not None:
            self._publish_bubbles(connection, page_id, revision, result.bubbles)
        if result.translated is not None and result.upscaled_asset_id is None:
            connection.execute(page_assets.delete().where(
                page_assets.c.page_id == page_id, page_assets.c.role == "upscaled_clean",
            ))
        masks = {"user_mask": result.user_mask} if result.document is not None else {}
        if checkpoint is not None:
            masks["text_mask"] = checkpoint.text_mask
        for role, data in masks.items():
            pointer = (page_assets.c.page_id == page_id) & (page_assets.c.role == role)
            current = connection.scalar(select(assets.c.checksum).join(
                page_assets, assets.c.id == page_assets.c.asset_id).where(pointer))
            if (hashlib.sha256(data).hexdigest() if data is not None else None) == current:
                continue
            connection.execute(page_assets.delete().where(pointer))
            if data is not None:
                mask = self.storage.publish_bytes(data, extension="png", mime_type="image/png",
                                                  width=result.width, height=result.height, connection=connection)
                connection.execute(insert(page_assets).values(page_id=page_id, role=role, asset_id=mask.id,
                    input_source_revision=source_revision, input_document_revision=revision,
                    producer_operation_id=operation_id, producer_job_step_id=job_step_id,
                    producer_render_request_id=render_request_id))
        for role, payload, extension, mime in (
            ("translated", result.translated, "png", "image/png"),
            ("clean", result.clean, "png", "image/png"),
            ("editor_document", result.document, "pcraft", "application/x-photocraft"),
        ):
            if payload is None:
                continue
            size = result.translated_size if role == "translated" else (result.width, result.height)
            asset_id = result.clean_asset_id if role == "clean" else None
            if asset_id is None:
                asset_id = self.storage.publish_bytes(payload, extension=extension, mime_type=mime,
                    width=size[0], height=size[1], connection=connection).id
            values = dict(asset_id=asset_id, input_source_revision=source_revision,
                          input_document_revision=revision, parent_asset_id=None,
                          producer_job_step_id=job_step_id, producer_operation_id=operation_id,
                          producer_render_request_id=render_request_id)
            present = connection.execute(select(page_assets.c.asset_id).where(
                page_assets.c.page_id == page_id, page_assets.c.role == role)).scalar_one_or_none()
            if present:
                connection.execute(update(page_assets).where(page_assets.c.page_id == page_id,
                                   page_assets.c.role == role).values(**values))
            else:
                connection.execute(insert(page_assets).values(page_id=page_id, role=role, **values))

    @staticmethod
    def _publish_bubbles(connection, page_id, revision, documents):
        """Only document commits replace the cached native text projection."""
        ids = [item["bubbleId"] for item in documents]
        existing = set(connection.execute(select(bubbles.c.id).where(bubbles.c.page_id == page_id)).scalars())
        incoming = set(ids)
        if incoming != existing:
            saved_order = connection.scalar(select(pages.c.reading_order_json).where(pages.c.id == page_id))
            if saved_order is not None:
                retained = [bubble_id for bubble_id in json.loads(saved_order) if bubble_id in incoming]
                # Keep the surviving reading order and append new boxes in layer order.
                order = [*retained, *(bubble_id for bubble_id in ids if bubble_id not in existing)]
                connection.execute(update(pages).where(pages.c.id == page_id).values(
                    reading_order_json=canonical_json(order) if retained else None,
                ))
        connection.execute(bubbles.delete().where(bubbles.c.page_id == page_id, bubbles.c.id.not_in(ids)))
        # Move old ordinals aside before assigning the document's layer order.
        maximum = connection.execute(select(bubbles.c.ordinal).where(bubbles.c.page_id == page_id)
                                     .order_by(bubbles.c.ordinal.desc()).limit(1)).scalar_one_or_none() or 0
        connection.execute(update(bubbles).where(bubbles.c.page_id == page_id).values(ordinal=bubbles.c.ordinal + maximum + len(ids) + 1))
        for ordinal, item in enumerate(documents, 1):
            values = dict(ordinal=ordinal, font_id=item["fontId"], payload_json=canonical_json(item["payload"]),
                          updated_revision=revision, updated_at=utcnow())
            if item["bubbleId"] in existing:
                connection.execute(update(bubbles).where(bubbles.c.id == item["bubbleId"], bubbles.c.page_id == page_id).values(**values))
            else:
                connection.execute(insert(bubbles).values(id=item["bubbleId"], page_id=page_id, **values))
