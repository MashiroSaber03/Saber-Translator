"""Character-card PNG metadata codec owned by the v2 boundary."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin

from src.shared.path_helpers import get_font_path


def read_card_png(payload: bytes) -> dict[str, Any]:
    with Image.open(BytesIO(payload)) as image:
        if not isinstance(image, PngImagePlugin.PngImageFile):
            return {}
        # SillyTavern can put text chunks after the image data. Reading .text
        # completes the PNG metadata scan, whereas .info alone only sees the header.
        metadata = image.text
    for key in ("ccv3", "chara"):
        encoded = metadata.get(key)
        if not encoded:
            continue
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError:
            raw = encoded
        try:
            decoded = json.loads(raw)
        except ValueError:
            continue
        if isinstance(decoded, dict):
            return decoded
    return {}


def write_card_png(
    bundle: Mapping[str, Any],
    *,
    base_image_path: Path | None,
) -> bytes:
    image = _base_image(bundle["v3"], base_image_path=base_image_path)
    metadata = PngImagePlugin.PngInfo()
    for chunk, version in (("chara", "v2"), ("ccv3", "v3")):
        data = json.dumps(bundle[version], ensure_ascii=False, separators=(",", ":"))
        metadata.add_text(chunk, base64.b64encode(data.encode("utf-8")).decode("ascii"))
    output = BytesIO()
    try:
        image.save(output, format="PNG", pnginfo=metadata)
    finally:
        image.close()
    return output.getvalue()


def _base_image(
    card: Mapping[str, Any],
    *,
    base_image_path: Path | None,
) -> Image.Image:
    if base_image_path is not None and base_image_path.is_file():
        try:
            with Image.open(base_image_path) as source:
                oriented = ImageOps.exif_transpose(source)
                result = oriented.convert("RGB")
                if oriented is not source:
                    oriented.close()
                return result
        except OSError:
            pass
    # Keep the name legible in Tavern's square avatar crop, even without an uploaded portrait.
    data = card["data"]
    kind = data["extensions"]["saber"].get("design", {}).get("kind")
    label = {"story": "剧情角色卡", "personality": "人格角色卡"}.get(kind, "角色卡")
    color = "#194b50" if kind == "personality" else "#283554"
    image = Image.new("RGB", (768, 1152), color)
    draw = ImageDraw.Draw(image)
    face = get_font_path(None)
    name = " ".join(data["name"].split())
    title = name if len(name) <= 16 else name[:15] + "…"
    font = ImageFont.truetype(face, 136)
    width = font.getlength(title)
    if width > 648:
        font = font.font_variant(size=int(136 * 648 / width))
    draw.text((384, 530), title, anchor="mm", font=font, fill="#ffffff")
    draw.line((340, 658, 428, 658), fill="#b6d9dd", width=4)
    draw.text((384, 732), label, anchor="mm", font=ImageFont.truetype(face, 38), fill="#d9e5f1")
    return image
