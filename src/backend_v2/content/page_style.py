"""Canonical page text-style validation and new-page default resolution."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

from sqlalchemy import or_, select
from sqlalchemy.engine import Connection

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.storage.schema import app_settings, fonts
from src.shared.repair_methods import INPAINT_METHODS


PAGE_STYLE_FIELDS = frozenset(
    {
        "fontSize",
        "autoFontSize",
        "layoutDirection",
        "textColor",
        "fillColor",
        "inpaintMethod",
        "useAutoTextColor",
        "strokeEnabled",
        "strokeColor",
        "strokeWidth",
        "lineSpacing",
        "inlineAlign",
        "blockAlign",
    }
)
TEXT_STYLE_DEFAULT_FIELDS = PAGE_STYLE_FIELDS | {"fontFamily"}
# 同页传播和跨页批量应用的顺序相同。先确定描边，再选字色，最后适配字号。
BUBBLE_STYLE_FIELDS = {
    "fontFamily": "fontId",
    "layoutDirection": "textDirection",
    "strokeEnabled": "strokeEnabled",
    "strokeColor": "strokeColor",
    "strokeWidth": "strokeWidth",
    "textColor": "textColor",
    "fillColor": "fillColor",
    "lineSpacing": "lineSpacing",
    "inlineAlign": "inlineAlign",
    "blockAlign": "blockAlign",
    "fontSize": "fontSize",
}
_COLOR_FIELDS = frozenset({"textColor", "fillColor"})
_COLOR_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")


def automatic_text_direction(payload: Mapping[str, Any]) -> str:
    """Resolve word flow from the detected direction and the actual text."""
    direction = payload["autoTextDirection"]
    text = payload["translatedText"].strip()
    source = payload["originalText"].strip()
    if direction == "horizontal":
        return direction
    # A stack of short rows also has a tall bounding box. Treat explicit
    # breaks as rows when both OCR and translation agree on that shape.
    if _stacked_rows(source) and _stacked_rows(text):
        x1, y1, x2, y2 = payload["coords"]
        if y2 - y1 > x2 - x1:
            return "horizontal"
    if text == source:
        return direction
    # Retain mixed CJK passages, isolated abbreviations and punctuation.
    words = [word for word in text.split() if any(c.isalpha() for c in word)]
    if len(words) > 1 and all(c.islower() or c.isupper() for c in text if c.isalpha()):
        return "horizontal"
    return direction


def _stacked_rows(text: str) -> bool:
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    return len(rows) >= 3 and len(rows) > max(map(len, rows))


def _integer(
    value: object,
    *,
    field: str,
    minimum: int,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise ValueError(f"{field} must be an integer of at least {minimum}")
    return value


def _number(
    value: object,
    *,
    field: str,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{field} must be a finite number")
    if minimum is not None and normalized < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    if exclusive_minimum is not None and normalized <= exclusive_minimum:
        raise ValueError(f"{field} must be greater than {exclusive_minimum}")
    return normalized


def _boolean(value: object, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be boolean")
    return value


def _choice(value: object, *, field: str, choices: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{field} must be one of {', '.join(sorted(choices))}")
    return value


def _color(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _COLOR_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a #RRGGBB color")
    return value


def rgb_to_hex(value: object) -> str:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("RGB color must contain exactly three channels")
    channels: list[int] = []
    for part in value:
        if isinstance(part, bool) or not isinstance(part, int) or not 0 <= part <= 255:
            raise ValueError("RGB color channels must be integers from 0 to 255")
        channels.append(part)
    red, green, blue = channels
    return f"#{red:02X}{green:02X}{blue:02X}"


def resolve_bubble_color(payload: Mapping[str, Any], style: Mapping[str, Any], field: str) -> str | None:
    """Keep the detected colours intact, including when the outline would hide the lettering."""
    if not style["useAutoTextColor"]:
        return style[field]
    sample = payload["autoFgColor" if field == "textColor" else "autoBgColor"]
    if sample is None:
        return None
    color = rgb_to_hex(sample)
    if field == "textColor" and payload["strokeEnabled"] and payload["strokeWidth"] > 0:
        outline = bytes.fromhex(payload["strokeColor"][1:])

        # Only reject near matches in all channels. A bright, saturated title
        # can be as light as its outline and still have a distinct colour.
        def distinct(rgb):
            return max(abs(a - b) for a, b in zip(rgb, outline)) >= 64

        if not distinct(sample) and distinct(bytes.fromhex(style["textColor"][1:])):
            return style["textColor"]
    return color


def apply_automatic_colors(
    payload: dict, style: Mapping[str, Any], fields: frozenset[str] = _COLOR_FIELDS,
) -> None:
    if not style["useAutoTextColor"]:
        return
    for field in _COLOR_FIELDS & fields:
        color = resolve_bubble_color(payload, style, field)
        if color is not None:
            payload[field] = color


def validate_page_style(
    value: object,
    *,
    partial: bool,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("page text style must be an object")
    result = dict(value)
    unknown = set(result) - PAGE_STYLE_FIELDS
    if unknown:
        raise ValueError(
            "unknown page style fields: " + ", ".join(sorted(unknown))
        )
    if not partial and set(result) != PAGE_STYLE_FIELDS:
        missing = PAGE_STYLE_FIELDS - set(result)
        raise ValueError(
            "page text style is missing fields: " + ", ".join(sorted(missing))
        )
    if "fontSize" in result:
        result["fontSize"] = _integer(
            result["fontSize"],
            field="fontSize",
            minimum=1,
        )
    if "autoFontSize" in result:
        result["autoFontSize"] = _boolean(
            result["autoFontSize"],
            field="autoFontSize",
        )
    if "layoutDirection" in result:
        result["layoutDirection"] = _choice(
            result["layoutDirection"],
            field="layoutDirection",
            choices=frozenset({"auto", "vertical", "horizontal"}),
        )
    for field in ("textColor", "fillColor", "strokeColor"):
        if field in result:
            result[field] = _color(result[field], field=field)
    if "inpaintMethod" in result:
        result["inpaintMethod"] = _choice(
            result["inpaintMethod"],
            field="inpaintMethod",
            choices=INPAINT_METHODS,
        )
    for field in ("useAutoTextColor", "strokeEnabled"):
        if field in result:
            result[field] = _boolean(result[field], field=field)
    if "strokeWidth" in result:
        result["strokeWidth"] = _number(
            result["strokeWidth"],
            field="strokeWidth",
            minimum=0,
        )
    if "lineSpacing" in result:
        result["lineSpacing"] = _number(
            result["lineSpacing"],
            field="lineSpacing",
            exclusive_minimum=0,
        )
    for field in ("inlineAlign", "blockAlign"):
        if field in result:
            result[field] = _choice(
                result[field],
                field=field,
                choices=frozenset({"start", "center", "end"}),
            )
    return result


def validate_text_style_payload(
    value: object,
) -> tuple[str, dict[str, object]]:
    if not isinstance(value, Mapping):
        raise ValueError("text_style_defaults must be an object")
    payload = dict(value)
    unknown = set(payload) - TEXT_STYLE_DEFAULT_FIELDS
    if unknown:
        raise ValueError(
            "unknown text_style_defaults fields: " + ", ".join(sorted(unknown))
        )
    missing = TEXT_STYLE_DEFAULT_FIELDS - set(payload)
    if missing:
        raise ValueError(
            "text_style_defaults is missing fields: " + ", ".join(sorted(missing))
        )
    font_id = payload.pop("fontFamily")
    if not isinstance(font_id, str) or not font_id:
        raise ValueError("fontFamily must be a font ID")
    return font_id, validate_page_style(payload, partial=False)


def validate_text_style_defaults(
    connection: Connection,
    value: object,
) -> tuple[str, dict[str, object]]:
    font_id, page_style = validate_text_style_payload(value)
    if connection.execute(
        select(fonts.c.id).where(
            fonts.c.id == font_id,
            or_(
                fonts.c.owner_user_id.is_(None),
                fonts.c.owner_user_id == effective_owner_id(),
            ),
        )
    ).scalar_one_or_none() is None:
        raise ValueError("fontFamily does not reference an existing font")
    return font_id, page_style


def resolve_new_page_style(
    connection: Connection,
) -> tuple[str, dict[str, object]]:
    setting = connection.execute(
        select(
            app_settings.c.payload_json,
        ).where(
            app_settings.c.domain == "text_style_defaults",
            app_settings.c.owner_user_id == effective_owner_id(),
        )
    ).mappings().one_or_none()
    if setting is None:
        raise ValueError("text_style_defaults setting is missing")
    payload: Any = json.loads(setting["payload_json"])
    return validate_text_style_defaults(connection, payload)
