"""Safe source images and deterministic specimens from the actual menu face."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from statistics import median
import struct

from fontTools.ttLib import TTFont, TTLibError
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError, __version__ as pillow_version

TEXTS = (
    "永明日月山川大小天地人心春雨星空",
    "左右上下弓刀水火木石光竹雨女九之",
    "冬雪松林心火溪水日落春意百花盛放",
    "太好啦快看那方真的很美好像一幅画",
)
# The editor menu resolves the first face of a collection at its default axes.
FACE_INDEX = 0
SPECIMEN_LAYOUT = (
    (448, 448, 43, 249, 49, 50),
    (212, 736, 76, 151, 53, 90),
)
SAMPLE_VERSION = 2
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000


def cache_key(*parts: object) -> str:
    serialized = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def read_reference(data: bytes, *, background: str = "white") -> Image.Image:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("请选择不超过 12 MiB 的文字图片")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP", "BMP", "GIF"]) as image:
            if image.width < 2 or image.height < 2 or image.width * image.height > MAX_PIXELS:
                raise ValueError("文字选区尺寸无效，或超过 2000 万像素")
            if getattr(image, "is_animated", False):
                raise ValueError("请选择静态文字图片")
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, background)
            canvas.alpha_composite(rgba)
            return canvas.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("无法读取参考图片，请重新选取") from exc


def trim_reference(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int]]:
    width, height = image.size
    corners = [image.getpixel((x, y)) for x in (0, width - 1) for y in (0, height - 1)]
    background = tuple(int(median(values)) for values in zip(*corners))
    delta = ImageChops.difference(image, Image.new("RGB", image.size, background))
    red, green, blue = delta.split()
    contrast = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    threshold = max(1, min(20, contrast.getextrema()[1] // 4))
    bounds = contrast.point(lambda value: 255 if value >= threshold else 0).getbbox()
    if bounds is None:
        raise ValueError("参考选区中没有可比较的文字，请重新框选")
    return image.crop(bounds), background


def reference_views(image: Image.Image) -> tuple[bytes, ...]:
    image, background = trim_reference(image)
    width, height = image.size
    horizontal = width >= height
    length = width if horizontal else height
    window = max(1, (length + 1) // 2)
    offsets = (0, (length - window) // 2, length - window)
    crops = [
        image.crop((start, 0, start + window, height) if horizontal else (0, start, width, start + window))
        for start in offsets
    ]
    return tuple(
        png(ImageOps.pad(view, (size, size), method=Image.Resampling.LANCZOS, color=background))
        for view, size in zip((image, *crops), (448, 256, 256, 256))
    )


class UnsupportedSample(ValueError):
    """The font lacks required lettering or cannot be decoded."""


def font_key(path: Path) -> str:
    stat = path.stat()
    return _font_key(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=2048)
def _font_key(path: Path, _state: tuple[int, ...]) -> str:
    # Default variation coordinates are part of the file hash. Explicit axes must
    # replace "default" if the catalog ever exposes named variable instances.
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return cache_key(
        digest,
        FACE_INDEX,
        "default",
        TEXTS,
        SPECIMEN_LAYOUT,
        SAMPLE_VERSION,
        pillow_version,
        ImageFont.core.freetype2_version,
    )


def _font_file(path: Path) -> tuple[bytes, dict]:
    data = path.read_bytes()
    try:
        with TTFont(BytesIO(data), fontNumber=FACE_INDEX, lazy=True) as definition:
            cmap = definition.getBestCmap() or {}
            if definition.flavor is not None:
                definition.flavor = None
                unpacked = BytesIO()
                definition.save(unpacked)
                data = unpacked.getvalue()
    # fontTools checks the declared table length with an assertion on truncated files.
    except (TTLibError, OSError, ImportError, KeyError, ValueError, struct.error, AssertionError) as exc:
        raise UnsupportedSample("字体文件损坏或格式不支持") from exc
    return data, cmap


def _face(binary: bytes, size: int):
    try:
        return ImageFont.truetype(BytesIO(binary), size=size, index=FACE_INDEX)
    except (OSError, ValueError) as exc:
        raise UnsupportedSample("无法渲染此字款") from exc


# Typographic equivalents that Saber's renderer expands or substitutes cleanly.
# Used only in preview() when the exact codepoint is absent from a font's cmap
# while its Chinese/constituent equivalent is genuinely present in that same font.
_PREVIEW_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "\u30fb": ("\u00b7",),            # ・ -> ·
    "\u203c": ("!!", "！！"),          # ‼ -> !! / ！！
    "\u2049": ("!?", "！？"),          # ⁉ -> !? / ！？
    "\u2047": ("??", "？？"),          # ⁇ -> ?? / ？？
    "\u2048": ("?!", "？！"),          # ⁈ -> ?! / ？！
    "\u301c": ("\uff5e", "~"),        # 〜 -> ～ / ~
    "\u2015": ("\u2014", "-"),        # ― -> — / -
    "\u2500": ("\u2014", "-"),        # ─ -> — / -
    "\u2013": ("\u2014", "-"),        # – -> — / -
    "\u2012": ("\u2014", "-"),        # ‒ -> — / -
    "\u22ef": ("\u2026",),            # ⋯ -> …
    "\u2022": ("\u00b7", "\u30fb"),   # • -> · / ・
}


def _supports_char(font, cmap, char: str) -> bool:
    return cmap.get(ord(char)) not in (None, ".notdef") and bool(font.getmask(char).getbbox())


def _missing(font, cmap, text):
    return [
        char
        for char in dict.fromkeys(text)
        if not char.isspace() and not _supports_char(font, cmap, char)
    ]


def _resolve_preview_text(font, cmap, text: str) -> tuple[str, list[str]]:
    resolved: list[str] = []
    missing: list[str] = []
    seen_missing: set[str] = set()
    cache: dict[str, str | None] = {}
    for char in text:
        if char in cache:
            replacement = cache[char]
        elif char.isspace() or _supports_char(font, cmap, char):
            replacement = char
            cache[char] = replacement
        else:
            replacement = None
            for candidate in _PREVIEW_EQUIVALENTS.get(char, ()):
                if all(_supports_char(font, cmap, r) for r in candidate):
                    replacement = candidate
                    break
            cache[char] = replacement
        if replacement is not None:
            resolved.append(replacement)
        elif char not in seen_missing:
            seen_missing.add(char)
            missing.append(char)
    return "".join(resolved), missing


def specimens(path: Path) -> list[Image.Image | None]:
    data, cmap = _font_file(path)
    images = []
    for n, text in enumerate(TEXTS):
        if n < 2:
            width, height, size, x, y, step = SPECIMEN_LAYOUT[n]
        else:
            size = (68, 80)[n - 2]
            step = round(size * 1.23)
            pad = round(0.27 * size)
            width, height = 2 * step + 2 * pad, 8 * step + 2 * pad
            x, y = pad + 1.5 * step, pad + 0.5 * step
        face = _face(data, size)
        missing = _missing(face, cmap, text)
        if missing:
            if n == 2:  # C contributes only auxiliary optical measurements.
                images.append(None)
                continue
            raise UnsupportedSample(f"样张{'ABCD'[n]}缺字或字形为空（{''.join(missing[:4])}）")
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        for index, char in enumerate(text):
            column, row = divmod(index, 8)
            draw.text((x - column * step, y + row * step), char, fill="black", font=face, anchor="mm")
        images.append(image)
    return images


def preview(path: Path, text: str) -> tuple[bytes | None, str]:
    """Render locally to avoid web-font fallbacks or exposing private font files."""
    data, cmap = _font_file(path)
    font = _face(data, 52)
    text = text.strip() or "明月山川春雨星空"
    resolved, missing = _resolve_preview_text(font, cmap, text)
    if missing:
        return None, "".join(missing[:6])
    # Show the same legible excerpt while checking coverage of the entire target.
    sample = " ".join(resolved.splitlines()[0].split())[:12]
    left, top, right, bottom = font.getbbox(sample)
    if not (0 < right - left <= 2048 and 0 < bottom - top <= 512):
        raise UnsupportedSample("无法预览该文字")
    image = Image.new("RGB", (right - left + 8, bottom - top + 8), "white")
    ImageDraw.Draw(image).text((4 - left, 4 - top), sample, font=font, fill="black")
    return png(image), ""
