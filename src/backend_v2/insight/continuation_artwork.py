"""Coordinates shared by the continuation plan, lettering and local redraw."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def artwork_box(value: object) -> list[int]:
    if (
        not isinstance(value, list) or len(value) != 4
        or any(type(edge) is not int or not 0 <= edge <= 1000 for edge in value)
        or not (value[0] < value[2] and value[1] < value[3])
    ):
        raise ValueError("选区必须是画面内有效的矩形")
    return value


def pixel_box(box: Sequence[int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    left = min(width - 1, round(box[0] * width / 1000))
    top = min(height - 1, round(box[1] * height / 1000))
    return (
        left, top,
        max(left + 1, round(box[2] * width / 1000)),
        max(top + 1, round(box[3] * height / 1000)),
    )


def lettering_lines(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("对白位置必须是数组")
    result = []
    for line in value:
        if not isinstance(line, Mapping):
            raise ValueError("对白位置无效")
        text = line.get("text")
        direction = line.get("direction", "vertical")
        if not isinstance(text, str) or not text.strip() or direction not in ("horizontal", "vertical"):
            raise ValueError("对白需要文字和有效的排字方向")
        result.append({"text": text.strip(), "box": artwork_box(line.get("box")), "direction": direction})
    return result


def fit_lettering_to_artwork(source: Path, lines: Sequence[Mapping[str, Any]]) -> list[tuple[int, int, int, int]]:
    """Fit planned text to nearby closed, blank speech balloons in the adopted art."""
    if not lines:
        return []
    import cv2
    import networkx as nx
    import numpy as np

    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        original = image.size
        image.thumbnail((1000, 1000))
        rgb = np.asarray(image)
    width, height = image.size
    positions = [pixel_box(line["box"], original) for line in lines]
    white = rgb.min(axis=2) >= 242
    _, labels, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=4)

    # White gutters determine where balloons can move vertically within a panel.
    white_rows = np.flatnonzero(white.mean(axis=1) >= .94)
    gutters = [int(run.mean()) for run in np.split(white_rows, np.flatnonzero(np.diff(white_rows) != 1) + 1)
               if run.size >= 3 and run[0] > 3 and run[-1] < height - 4]

    balloons = {}
    for label, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
        if not (min(x, y) >= 2 and x + bw < width - 1 and y + bh < height - 1
                and min(bw, bh) >= 12):
            continue
        cx, cy = centers[label]
        if area < .62 * bw * bh:
            # A thin tail can extend the bounding box far past the blank body.
            component = labels[y:y + bh, x:x + bw] == label
            columns = component.sum(axis=0)
            rows = component.sum(axis=1)
            left, right = np.flatnonzero(2 * columns >= columns.max())[[0, -1]]
            top, bottom = np.flatnonzero(2 * rows >= rows.max())[[0, -1]]
            body = component[top:bottom + 1, left:right + 1]
            if body.mean() < .62:
                continue
            bh, bw = body.shape
            cx, cy = x + (left + right) / 2, y + (top + bottom) / 2
        if not (min(bw, bh) >= 12 and .002 * width * height <= bw * bh <= .14 * width * height):
            continue
        for fraction in (.68, .56, .45):
            rx, ry = bw * fraction / 2, bh * fraction / 2
            x0, y0, x1, y1 = box = (round(cx - rx), round(cy - ry), round(cx + rx), round(cy + ry))
            if (labels[y0:y1, x0:x1] == label).mean() >= .97:
                balloons[label] = (box, cx, cy, bw, bh)
                break

    matches = nx.Graph()
    balloon_offset = len(lines)
    for index, line in enumerate(lines):
        left, top, right, bottom = pixel_box(line["box"], (width, height))
        w, h = right - left, bottom - top
        expected_panel = bisect_right(gutters, (top + bottom) / 2)
        for label, (_, cx, cy, bw, bh) in balloons.items():
            area = stats[label, cv2.CC_STAT_AREA]
            dx = abs(cx - (left + right) / 2) / max(w, bw)
            dy = abs(cy - (top + bottom) / 2) / max(h, bh)
            overlap = np.count_nonzero(labels[top:bottom, left:right] == label) / min(area, w * h)
            same_panel = bisect_right(gutters, cy) == expected_panel
            nearby = dx + dy <= .65 or (dx <= 2.2 and dy <= .32)
            aligned_in_panel = bool(gutters) and dx <= .9
            if overlap < .04 and not (same_panel and (nearby or aligned_in_panel)):
                continue
            weight = round(1000 * (overlap - .55 * (dx ** 2 + dy ** 2)))
            matches.add_edge(index, balloon_offset + label, weight=weight)

    # Match the whole page so a locally attractive choice cannot take the only balloon of another line.
    for first, second in nx.max_weight_matching(matches, maxcardinality=True):
        index, node = sorted((first, second))
        box, *_ = balloons[node - balloon_offset]
        positions[index] = tuple(round(edge * out / small) for edge, out, small in
                                 zip(box, original * 2, (width, height) * 2, strict=True))
    return positions


def redraw_input(source: Path, box: Sequence[int], crop_path: Path) -> tuple[int, int, int, int]:
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        left, top, right, bottom = pixel_box(box, image.size)
        margin = max(8, round(max(right - left, bottom - top) * .20))
        context = (max(0, left - margin), max(0, top - margin),
                   min(image.width, right + margin), min(image.height, bottom + margin))
        image.crop(context).save(crop_path, "PNG")
        return context


def paste_redraw(source: Path, box: Sequence[int], context: tuple[int, int, int, int], edited: bytes) -> bytes:
    import numpy as np

    with Image.open(source) as raw, Image.open(BytesIO(edited)) as redraw:
        base = ImageOps.exif_transpose(raw).convert("RGBA")
        size = (context[2] - context[0], context[3] - context[1])
        rendered = ImageOps.exif_transpose(redraw).convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        left, top, right, bottom = pixel_box(box, base.size)
        patch = rendered.crop((left - context[0], top - context[1], right - context[0], bottom - context[1]))
        feather = min(12, min(patch.size) // 20)
        mask = None
        if feather:
            x, y = (np.minimum(np.arange(length), np.arange(length)[::-1]) for length in patch.size)
            distance = np.minimum.outer(y, x)
            mask = Image.fromarray(np.minimum(distance * 255 // feather, 255).astype(np.uint8))
        base.paste(patch, (left, top), mask)
        with BytesIO() as result:
            base.save(result, "PNG")
            return result.getvalue()
