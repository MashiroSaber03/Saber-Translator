"""Coordinates shared by the continuation plan, lettering and local redraw."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

from PIL import Image, ImageOps

from src.shared.continuation_guide import pixel_box


def artwork_box(value: object) -> list[int]:
    if (
        not isinstance(value, list) or len(value) != 4
        or any(type(edge) is not int or not 0 <= edge <= 1000 for edge in value)
        or not (value[0] < value[2] and value[1] < value[3])
    ):
        raise ValueError("选区必须是画面内有效的矩形")
    return value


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


def dialogue_box_order(boxes: Sequence[Sequence[float]], *, right_to_left: bool) -> list[int]:
    rows: list[list[int]] = []
    for index in sorted(range(len(boxes)), key=lambda i: boxes[i][1]):
        if not rows or boxes[index][1] >= min(boxes[other][3] for other in rows[-1]):
            rows.append([])
        rows[-1].append(index)
    return [index for row in rows for index in sorted(
        row, key=lambda i: boxes[i][0] + boxes[i][2], reverse=right_to_left,
    )]


def _gutter_centers(white_fraction: Any) -> list[int]:
    import numpy as np

    edges = np.flatnonzero(white_fraction >= .94)
    return [int(run.mean()) for run in np.split(edges, np.flatnonzero(np.diff(edges) != 1) + 1)
            if run.size >= 3 and run[0] > 3 and run[-1] < len(white_fraction) - 4]


def enclosing_panel_box(source: Path, region: Sequence[int]) -> list[int] | None:
    """Find the drawn panel bounded by gutters around a previously attempted edit."""
    import numpy as np

    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image.thumbnail((1000, 1000))
        white = np.asarray(image).min(axis=2) >= 242
    width, height = image.size
    x, y, right, bottom = pixel_box(region, image.size)
    rows = [0, *_gutter_centers(white.mean(axis=1)), height]
    row = bisect_right(rows, (y + bottom) / 2)
    y0, y1 = rows[row - 1:row + 1]
    columns = [0, *_gutter_centers(white[y0:y1].mean(axis=0)), width]
    column = bisect_right(columns, (x + right) / 2)
    x0, x1 = columns[column - 1:column + 1]
    if (x0, y0, x1, y1) == (0, 0, width, height) or not (x0 <= x < right <= x1 and y0 <= y < bottom <= y1):
        return None
    return [round(1000 * edge / length) for edge, length in zip((x0, y0, x1, y1), image.size * 2, strict=True)]


def _balloons_in_reading_order(white, gutters, balloons, *, right_to_left):
    limits = [0, *gutters, white.shape[0]]
    ordered = []
    for top, bottom in zip(limits[:-1], limits[1:], strict=True):
        columns = _gutter_centers(white[top:bottom].mean(axis=0))
        panels = {}
        for label, (_, cx, cy, bw, bh) in balloons.items():
            if top <= cy < bottom:
                panels.setdefault(bisect_right(columns, cx), []).append(
                    (label, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)),
                )
        for panel in sorted(panels, reverse=right_to_left):
            labels, boxes = zip(*panels[panel], strict=True)
            ordered.extend(labels[index] for index in dialogue_box_order(boxes, right_to_left=right_to_left))
    return ordered


def fit_lettering_to_artwork(
    source: Path, lines: Sequence[Mapping[str, Any]], *, reading_order: str = "rtl",
) -> list[tuple[int, int, int, int] | None]:
    """Return a position inside a drawn balloon, or None when the line cannot be placed."""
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
    white = rgb.min(axis=2) >= 242
    _, labels, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=4)

    gutters = _gutter_centers(white.mean(axis=1))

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
    fallbacks: dict[int, set[int]] = {}
    fits: dict[int, set[int]] = {}
    balloon_offset = len(lines)
    for index, line in enumerate(lines):
        left, top, right, bottom = pixel_box(line["box"], (width, height))
        w, h = right - left, bottom - top
        expected_panel = bisect_right(gutters, (top + bottom) / 2)
        for label, (box, cx, cy, bw, bh) in balloons.items():
            # Compare the usable interior, not the white region including its tail.
            # A small highlight inside the planned box is not a place for a line.
            if not (w / 3 <= box[2] - box[0] <= 2 * w and h / 3 <= box[3] - box[1] <= 2 * h):
                continue
            fits.setdefault(label, set()).add(index)
            area = stats[label, cv2.CC_STAT_AREA]
            dx = abs(cx - (left + right) / 2) / max(w, bw)
            dy = abs(cy - (top + bottom) / 2) / max(h, bh)
            overlap = 2 * np.count_nonzero(labels[top:bottom, left:right] == label) / (area + w * h)
            same_panel = bisect_right(gutters, cy) == expected_panel
            nearby = dx + dy <= .65 or (dx <= 2.2 and dy <= .32)
            aligned_in_panel = bool(gutters) and dx <= .9
            if overlap < .04 and not (same_panel and (nearby or aligned_in_panel)):
                similar_size = .5 <= bw / w <= 2 and .5 <= bh / h <= 2
                if gutters and same_panel and similar_size and dx + dy <= 1.6:
                    fallbacks.setdefault(index, set()).add(balloon_offset + label)
                continue
            weight = round(1000 * (overlap - .55 * (dx ** 2 + dy ** 2)))
            matches.add_edge(index, balloon_offset + label, weight=weight, anchored=overlap >= .4)

    # Match the whole page so a locally attractive choice cannot take the only balloon of another line.
    assigned = dict(sorted(pair) for pair in nx.max_weight_matching(matches, maxcardinality=True))
    # A shifted balloon can fill a gap when neither its text nor the balloon has another candidate.
    used = set(assigned.values())
    remaining = {index: nodes - used for index, nodes in fallbacks.items() if index not in assigned}
    claims = Counter(node for nodes in remaining.values() for node in nodes)
    for index, nodes in remaining.items():
        if len(nodes) == 1 and claims[node := next(iter(nodes))] == 1:
            assigned[index] = node

    # Recover a reflow only when reading order is supported by the drawing
    # and does not contradict a strong positional match.
    if 0 < len(assigned) < len(lines) == len(fits):
        ordered = _balloons_in_reading_order(
            white, gutters, {label: balloons[label] for label in fits}, right_to_left=reading_order == "rtl",
        )
        proposed = {index: label + balloon_offset for index, label in enumerate(ordered)}
        if (all(index in fits[label] for index, label in enumerate(ordered))
                and any(proposed[i] == node for i, node in assigned.items())
                and all(proposed[i] == node for i, node in assigned.items()
                        if matches.get_edge_data(i, node, {}).get("anchored"))):
            assigned = proposed

    positions: list[tuple[int, int, int, int] | None] = [None] * len(lines)
    for index, node in assigned.items():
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


def omit_panel_from_reference(source: Path, box: Sequence[int], reference: Path) -> tuple[int, int, int, int]:
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        bounds = pixel_box(box, image.size)
        image.paste("white", bounds)
        image.save(reference, "PNG")
        return bounds


def fit_page_image(upload: BinaryIO, previous: Path | None, box: Sequence[int] | None = None) -> BinaryIO | None:
    """Fit a complete page to the existing canvas, returning None for a different aspect ratio."""
    try:
        with Image.open(upload, formats=("PNG", "WEBP", "JPEG")) as raw:
            if getattr(raw, "is_animated", False):
                raise ValueError("画稿需要静态图片")
            image = ImageOps.exif_transpose(raw) if raw.getexif().get(274, 1) != 1 else raw
            if previous:
                with Image.open(previous) as source:
                    width, height = source.size
                    # Allow one pixel of rounding, never stretch a different composition to fit.
                    if abs(image.width * height - image.height * width) > max(width, height):
                        return None
                    if box:
                        return BytesIO(_paste_patch(source, box, (0, 0, width, height), image))
                if image.size != (width, height):
                    image = image.resize((width, height), Image.Resampling.LANCZOS)
            if image is raw:
                upload.seek(0)
                return upload
            result = BytesIO()
            image.convert("RGBA").save(result, "PNG")
            result.seek(0)
            return result
    except OSError as exc:
        raise ValueError("请上传有效的 PNG、JPEG 或 WebP 画稿") from exc


def paste_redraw(source: Path, box: Sequence[int], context: tuple[int, int, int, int], edited: bytes) -> bytes:
    with Image.open(source) as raw, Image.open(BytesIO(edited)) as redraw:
        return _paste_patch(ImageOps.exif_transpose(raw), box, context, ImageOps.exif_transpose(redraw))


def _paste_patch(base, box, context, redraw) -> bytes:
    import numpy as np

    base = base.convert("RGBA")
    size = (context[2] - context[0], context[3] - context[1])
    rendered = redraw.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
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
