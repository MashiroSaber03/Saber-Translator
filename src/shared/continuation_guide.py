"""Composition image and coordinates shared by Saber CLI proofs and the drawing worker."""

from collections.abc import Mapping, Sequence
from io import BytesIO
from string import ascii_uppercase
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def pixel_box(box: Sequence[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    left = min(width - 1, round(box[0] * width / 1000))
    top = min(height - 1, round(box[1] * height / 1000))
    return (
        left, top,
        max(left + 1, round(box[2] * width / 1000)),
        max(top + 1, round(box[3] * height / 1000)),
    )


def figure_labels(panels: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    names = dict.fromkeys(figure["character"] for panel in panels for figure in panel["figures"])
    return {name: ascii_uppercase[i] if i < len(ascii_uppercase) else f"A{i + 1}" for i, name in enumerate(names)}


def guide_png(panels: Sequence[Mapping[str, Any]], size: tuple[int, int]) -> bytes:
    labels = figure_labels(panels)
    stroke = max(2, min(size) // 250)
    font = ImageFont.load_default(size=max(12, min(size) // 38))
    with Image.new("RGB", size, "white") as image:
        draw = ImageDraw.Draw(image)
        for ordinal, panel in enumerate(panels, 1):
            box = pixel_box(panel["frame"], size)
            draw.rectangle(box, outline="#202020", width=stroke)
            draw.text((box[0] + 2 * stroke, box[1] + stroke), f"P{ordinal}", fill="#202020", font=font)
        for panel in panels:
            for figure in panel["figures"]:
                left, top, right, bottom = pixel_box(figure["box"], size)
                width, height = right - left, bottom - top
                draw.polygon([
                    (left + .28 * width, top + .37 * height), (left + .72 * width, top + .37 * height),
                    (right, top + .61 * height), (right - .12 * width, bottom),
                    (left + .12 * width, bottom), (left, top + .61 * height),
                ], fill="#d94449")
                draw.ellipse((left + .24 * width, top, right - .24 * width, top + .48 * height), fill="#d94449")
                draw.text((left + width / 2, top + .68 * height), labels[figure["character"]],
                          fill="white", font=font, anchor="mm")
                if figure["facing"] in ("left", "right"):
                    xs = (.2, .1) if figure["facing"] == "left" else (.8, .9)
                    draw.polygon([(left + xs[0] * width, top + .15 * height),
                                  (left + xs[1] * width, top + .22 * height),
                                  (left + xs[0] * width, top + .29 * height)], fill="#823138")
        for ordinal, panel in enumerate(panels, 1):
            for index, line in enumerate(panel["dialogue"], 1):
                if "box" not in line:
                    continue
                left, top, right, bottom = pixel_box(line["box"], size)
                draw.ellipse((left, top, right, bottom), fill="#d6f0ff", outline="#2183bf", width=stroke)
                draw.text(((left + right) / 2, (top + bottom) / 2), f"{ordinal}.{index}",
                          fill="#19577d", font=font, anchor="mm")
        with BytesIO() as output:
            image.save(output, "PNG")
            return output.getvalue()
