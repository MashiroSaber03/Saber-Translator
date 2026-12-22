"""Resolve immutable v2 font records to paths accepted by the pure renderer."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from statistics import median

from PIL import Image
from sqlalchemy import or_, select
from sqlalchemy.engine import Connection

from src.backend_v2.content.page_style import (
    apply_automatic_colors,
    automatic_text_direction,
    validate_page_style,
)
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.font_files import font_paths, prepare_font_directory
from src.backend_v2.storage.defaults import DEFAULT_FONT_ID
from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.storage.schema import bubbles, fonts, pages
from src.core.bubble_geometry import rotated_box_polygon
from src.core.config_models import validate_bubble_payload


def character_font_style(path: str) -> dict[str, object]:
    style, _, _ = font_metadata(path)
    return dict(style)


def font_metadata(path: str) -> tuple[dict[str, object], tuple[str, ...], tuple[str, ...]]:
    """First-face style and features, plus the file aliases used by both renderers."""
    stat = Path(path).stat()
    return _cached_font_metadata(path, stat.st_mtime_ns, stat.st_size)


# A complete editor catalog is walked in order. Keep the lightweight metadata
# for large libraries across both the sidebar and the native page requests.
@lru_cache(maxsize=2048)
def _cached_font_metadata(path: str, modified_ns: int, size: int):
    from fontTools.ttLib import TTCollection, TTFont

    collection = path.lower().endswith('.ttc')
    with (TTCollection(path, lazy=True) if collection else TTFont(path, fontNumber=0, lazy=True)) as resource:
        faces = resource.fonts if collection else [resource]
        font = faces[0]
        names = font["name"]

        def decoded_name(record) -> str:
            try:
                return record.toUnicode()
            except UnicodeDecodeError:
                return ""

        def english_name(name_id: int) -> str | None:
            for language in (0x409, 0):
                for record in names.names:
                    if record.nameID == name_id and record.langID == language:
                        value = decoded_name(record)
                        if value:
                            return value
            return None

        style = {
            # Match the native collection's canonical family, before localized labels.
            "font_family": english_name(16) or english_name(1) or names.getDebugName(16) or names.getDebugName(1) or "",
            "font_style": names.getDebugName(17) or names.getDebugName(2) or "",
            "postscript_name": names.getDebugName(6),
            "weight": int(font["OS/2"].usWeightClass) if "OS/2" in font else 400,
            "italic": bool(font["head"].macStyle & 2) if "head" in font else False,
        }
        features = set()
        for table in ("GSUB", "GPOS"):
            feature_list = font[table].table.FeatureList if table in font else None
            if feature_list is not None:
                features.update(record.FeatureTag for record in feature_list.FeatureRecord)
        # Collections can contribute fallback faces other than the menu face.
        aliases = {decoded_name(entry) for face in faces for entry in face["name"].names
                   if entry.nameID in (1, 6, 16)}
        return style, tuple(sorted(features)), tuple(sorted(aliases - {""}))


def editor_font_files(connection: Connection, storage: AssetStorageService, page_id=None, documents=None):
    files = []
    missing = {}
    for item in resolve_font_paths(connection, storage):
        try:
            _, _, names = font_metadata(item["path"])
        except FileNotFoundError:
            # Shared font IDs survive manual removal. Only a page depending on
            # that ID needs to stop, and a font change can resolve the problem.
            missing[item["id"]] = Path(item["path"]).name
        else:
            files.append({**item, "names": names})
    if missing and page_id is not None:
        required = {connection.scalar(select(pages.c.default_font_id).where(pages.c.id == page_id))}
        if documents is None:
            required.update(connection.scalars(select(bubbles.c.font_id).where(bubbles.c.page_id == page_id)))
        else:
            required.update(item["fontId"] for item in documents)
        for font_id, name in missing.items():
            if font_id in required:
                raise LookupError(f'字体文件已移除：{name}')
    return files


def resolve_font_path(
    connection: Connection,
    storage: AssetStorageService,
    font_id: str | None,
) -> str:
    return resolve_font_paths(connection, storage, [font_id or DEFAULT_FONT_ID])[0]["path"]


def resolve_font_paths(connection: Connection, storage: AssetStorageService,
                       font_ids: list[str] | None = None) -> list[dict[str, str]]:
    """Resolve a catalog in one query and prepare the shared directory only once."""
    query = select(fonts).where(or_(fonts.c.owner_user_id.is_(None),
                                   fonts.c.owner_user_id == effective_owner_id()))
    if font_ids is not None:
        query = query.where(fonts.c.id.in_(font_ids))
    rows = list(connection.execute(query).mappings())
    if font_ids is not None and {row["id"] for row in rows} != set(font_ids):
        raise LookupError("font not found")
    prepare_font_directory(storage.data_root)
    result = []
    paths = font_paths(storage.data_root, [(row["relative_path"], row["owner_user_id"]) for row in rows],
                       require_files=font_ids is not None)
    for row, path in zip(rows, paths):
        result.append({"id": row["id"], "path": str(path)})
    return result


def _source_line_size(payload: dict) -> float | None:
    """Estimate the original type scale before box expansion, in either orientation."""
    sizes = []
    for line in payload["textlines"]:
        a, b, c, d = line["polygon"]
        # Average opposite sides so rotation and mildly skewed detections are harmless.
        size = min(math.dist(a, b) + math.dist(c, d), math.dist(a, d) + math.dist(b, c)) / 2
        if size >= 1:
            sizes.append(size)
    return median(sizes) if sizes else None


def widen_translated_columns(payloads: list[dict], open_source: Callable[[], Image.Image]) -> None:
    """Give a horizontal sentence room inside a narrow vertical balloon.

    Keep the original detection and source region. Only widen the editable
    frame once, symmetrically, into clear space on both sides of the lettering.
    """
    columns = []
    for p in payloads:
        left, top, right, bottom = p["coords"]
        if (p["textlines"] and not p["rotationAngle"]
                and p["autoTextDirection"] == "vertical" and bottom - top >= 2 * (right - left)
                and p.get("sourceRegion") and p["sourceRegion"]["coords"] == p["coords"]
                and automatic_text_direction(p) == "horizontal"):
            size = _source_line_size(p)
            if size is not None:
                columns.append((p, size))
    if not columns:
        return

    import numpy as np

    bounds = []
    for p in payloads:
        xs, ys = zip(*rotated_box_polygon(p["coords"], p["rotationAngle"]))
        bounds.append((p, min(xs), min(ys), max(xs), max(ys)))

    with open_source() as source:
        for p, size in columns:
            left, top, right, bottom = p["coords"]
            width = right - left
            margin = max(1, round(size / 4))
            limit = min((bottom - top - width) // 2, round(2 * size))
            # Divide a shared gap at its midpoint, independent of reading order.
            for other, x, y, end, base in bounds:
                if p is not other and y < bottom and base > top:
                    limit = min(limit, max(x - right, left - end) // 2)
            side = min(left, source.width - right, limit + margin)
            if side <= margin:
                continue
            with source.crop((left - side, top, right + side, bottom)) as crop:
                gray = np.asarray(crop.convert("L"))
            # Scan from the type outwards. Ignore the immediate antialiased
            # edge but leave a quarter-column clearance to the nearest border.
            bands = np.vstack((gray[:, :side][:, ::-1], gray[:, -side:]))
            paper = np.median(gray)
            blocked = (bands.min(0) < paper - 32) | (bands.max(0) > paper + 32)
            blocked[:margin // 2] = False
            room = int(np.logical_and.accumulate(~blocked).sum()) - margin
            if room >= margin:
                p["coords"] = [left - room, top, right + room, bottom]


def automatic_font_limits(payloads: Mapping[str, dict]) -> dict[str, int]:
    """Use the same limits for translation and reapplying the page style."""
    measures = {}
    for index, payload in payloads.items():
        text = payload["translatedText"].strip()
        if not text:
            continue
        line = _source_line_size(payload)
        if line is not None:
            x1, y1, x2, y2 = payload["coords"]
            capacity = math.sqrt((x2 - x1) * (y2 - y1) / len(text))
            measures[index] = (line, capacity)

    # Share an upper bound across similar lettering, without letting titles
    # dominate dialogue or a single short translation swell to fill its box.
    limits = {}
    for index, (line, _) in measures.items():
        peers = [
            j for j, (other, _) in measures.items()
            if max(line, other) <= 1.15 * min(line, other)
            and payloads[j]["textDirection"] == payloads[index]["textDirection"]
        ]
        scale = median(measures[j][0] for j in peers)
        available = median(measures[j][1] for j in peers)
        limits[index] = round(min(1.6 * scale, max(1.25 * scale, 0.85 * available)))
    return limits


def _auto_font_sizes(payloads: list[dict], *, fonts: list[dict]) -> dict[int, int]:
    from src.backend_v2.editing.native import NativeEditor

    if not any(p["translatedText"].strip() for p in payloads):
        return {}
    limits = automatic_font_limits({str(i): p for i, p in enumerate(payloads)})

    # These are search limits only. The native engine fits the actual font,
    # spacing and line breaks, using the existing maximum for unmeasured boxes.
    fits = NativeEditor.fit_payloads(payloads, fonts=fonts, size_limits=limits)
    return {int(index): size for index, size in fits.items()}


def materialize_render_payloads(
    connection: Connection,
    storage: AssetStorageService,
    page_id: str,
    *,
    initialize_auto_fields: frozenset[str] = frozenset(),
    style_defaults_override: Mapping[str, object] | None = None,
    override_font_id: bool = False,
    font_id_override: str | None = None,
) -> list[tuple[str, dict[str, object], dict[str, object]]]:
    page = connection.execute(
        select(
            pages.c.default_font_id,
            pages.c.page_style_defaults_json,
        ).where(pages.c.id == page_id)
    ).mappings().one()
    rows = list(
        connection.execute(
            select(
                bubbles.c.id,
                bubbles.c.font_id,
                bubbles.c.payload_json,
            )
            .where(bubbles.c.page_id == page_id)
            .order_by(bubbles.c.ordinal)
        ).mappings()
    )
    style_defaults = validate_page_style(
        (
            style_defaults_override
            if style_defaults_override is not None
            else json.loads(page["page_style_defaults_json"])
        ),
        partial=False,
    )
    font_ids = [
        (font_id_override if override_font_id else row["font_id"] or page["default_font_id"])
        or DEFAULT_FONT_ID
        for row in rows
    ]
    if not font_ids:
        return []
    paths_by_id = {
        item["id"]: item["path"]
        for item in resolve_font_paths(connection, storage, list(dict.fromkeys(font_ids)))
    }
    result = []
    for row, font_id in zip(rows, font_ids, strict=True):
        persisted = validate_bubble_payload(
            json.loads(row["payload_json"]),
            render=False,
        )
        if (
            "layoutDirection" in initialize_auto_fields
            and style_defaults["layoutDirection"] == "auto"
        ):
            persisted["textDirection"] = automatic_text_direction(persisted)
        apply_automatic_colors(persisted, style_defaults, initialize_auto_fields)
        persisted = validate_bubble_payload(persisted, render=False)
        render_payload = validate_bubble_payload(
            {**persisted, "fontFamily": paths_by_id[font_id]},
            render=True,
        )
        result.append((str(row["id"]), persisted, render_payload))
    if result and "fontSize" in initialize_auto_fields and style_defaults["autoFontSize"]:
        fitted = _auto_font_sizes(
            [render for _, _, render in result], fonts=editor_font_files(connection, storage),
        )
        for index, size in fitted.items():
            _, persisted, render = result[index]
            persisted["fontSize"] = render["fontSize"] = size
    return result
