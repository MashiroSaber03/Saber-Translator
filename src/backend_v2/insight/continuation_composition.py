"""Resolve and draw the same page coordinates used in a continuation storyboard."""

from collections.abc import Mapping, Sequence
from io import BytesIO
from string import ascii_uppercase
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.backend_v2.insight.continuation_artwork import artwork_box, pixel_box


DEFAULT_GUIDE_SIZE = "1024x1536"


def figures(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("人物站位必须是列表")
    result = []
    for item in value:
        if not isinstance(item, Mapping) or not {"character", "box"} <= item.keys() or item.keys() - {
            "character", "box", "facing",
        }:
            raise ValueError("人物站位需要角色名称和位置")
        character = item["character"]
        facing = item.get("facing", "front")
        if not isinstance(character, str) or not character.strip() or facing not in ("left", "right", "front", "back"):
            raise ValueError("人物名称或朝向无效")
        result.append({"character": character.strip(), "box": artwork_box(item["box"]), "facing": facing})
    return result


def _default_frames(count: int, reading_order: str) -> list[list[int]]:
    # Give small pages a full-width establishing/closing panel, and dense pages paired rows.
    rows = {
        1: (1,), 2: (1, 1), 3: (1, 2), 4: (1, 2, 1), 5: (1, 2, 2),
    }.get(count, (2,) * (count // 2) + ((1,) if count % 2 else ()))
    margin, gap = 35, 18
    height = (1000 - 2 * margin + gap) / len(rows)
    frames = []
    for row, columns in enumerate(rows):
        width = (1000 - 2 * margin + gap) / columns
        reading_columns = range(columns - 1, -1, -1) if reading_order == "rtl" else range(columns)
        for column in reading_columns:
            frames.append([
                round(margin + column * width), round(margin + row * height),
                round(margin + (column + 1) * width - gap), round(margin + (row + 1) * height - gap),
            ])
    return frames


def composition_panels(
    panels: Sequence[Mapping[str, Any]], *, reading_order: str, characters: Sequence[str],
) -> list[dict[str, Any]]:
    """Supply a starting composition for older, text-only storyboards."""
    result = []
    for panel, default_frame in zip(panels, _default_frames(len(panels), reading_order), strict=True):
        frame = panel.get("frame", default_frame)
        if "figures" in panel:
            people = panel["figures"]
        else:
            speakers = {line["speaker"] for line in panel["dialogue"]}
            cast = list(dict.fromkeys(
                name for name in characters if name and (name in speakers or name in panel["action"])
            ))
            left, top, right, bottom = frame
            width, height = right - left, bottom - top
            people = []
            for index, name in enumerate(cast):
                slot = len(cast) - index - 1 if reading_order == "rtl" else index
                start = left + (slot + .12) * width / len(cast)
                end = left + (slot + .88) * width / len(cast)
                people.append({"character": name, "box": [
                    round(start), round(top + .36 * height), max(round(start) + 1, round(end)),
                    max(round(top + .36 * height) + 1, round(bottom - .06 * height)),
                ], "facing": "front"})
        result.append({**panel, "frame": frame, "figures": people})
    return result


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
