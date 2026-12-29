"""Source and editable bubble geometry."""

from __future__ import annotations

import math
from collections.abc import Sequence

from PIL import Image


def direction_from_coords(coords: Sequence[int]) -> str:
    return "vertical" if coords[3] - coords[1] > coords[2] - coords[0] else "horizontal"


def bubble_fields(style, coords, direction, *, polygon, angle, textlines, source_asset_id=None):
    """Initial editable fields shared by detected boxes and manual additions."""
    text_direction = (
        direction
        if style["layoutDirection"] == "auto"
        else style["layoutDirection"]
    )
    payload = {
        "originalText": "",
        "translatedText": "",
        "textboxText": "",
        "coords": coords,
        "polygon": polygon,
        "fontSize": style["fontSize"],
        "textDirection": text_direction,
        "autoTextDirection": direction,
        "textColor": style["textColor"],
        "fillColor": style["fillColor"],
        "rotationAngle": angle,
        "position": {"x": 0, "y": 0},
        "strokeEnabled": style["strokeEnabled"],
        "strokeColor": style["strokeColor"],
        "strokeWidth": style["strokeWidth"],
        "lineSpacing": style["lineSpacing"],
        "inlineAlign": style["inlineAlign"],
        "blockAlign": style["blockAlign"],
        "inpaintMethod": style["inpaintMethod"],
        "autoFgColor": None,
        "autoBgColor": None,
        "colorConfidence": 0,
        "textlines": textlines,
        "ocrResult": None,
    }
    if source_asset_id:
        payload["sourceRegion"] = {"assetId": source_asset_id, "coords": coords, "rotationAngle": angle}
    return payload


def source_bubbles(bubbles, source_id: str, *, manually_annotated: bool) -> list[dict]:
    """Automatic typesetting may widen a frame. Read and erase the original
    region on that page, but always honour user-edited boxes.
    """
    inputs = [dict(bubble) for bubble in bubbles]
    if not manually_annotated:
        for bubble in inputs:
            region = bubble.get("sourceRegion")
            if region and region["assetId"] == source_id:
                bubble["coords"] = region["coords"]
                bubble["rotationAngle"] = region["rotationAngle"]
    return inputs


def rotated_box_polygon(
    coords: Sequence[int],
    rotation_angle: int | float,
) -> list[list[int]]:
    """Return the four corners of ``coords`` rotated around its center."""

    x1, y1, x2, y2 = coords
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    half_width = (x2 - x1) / 2.0
    half_height = (y2 - y1) / 2.0
    radians = math.radians(float(rotation_angle))
    cosine = math.cos(radians)
    sine = math.sin(radians)

    return [
        [
            int(round(center_x + dx * cosine - dy * sine)),
            int(round(center_y + dx * sine + dy * cosine)),
        ]
        for dx, dy in (
            (-half_width, -half_height),
            (half_width, -half_height),
            (half_width, half_height),
            (-half_width, half_height),
        )
    ]


def crop_bubble(image: Image.Image, coords: Sequence[int], angle: float = 0) -> Image.Image:
    """Sample the editable box in reading orientation without rotating the page."""
    if not angle:
        return image.crop(tuple(coords))
    x1, y1, x2, y2 = coords
    tl, tr, br, bl = rotated_box_polygon(coords, angle)
    return image.transform(
        (x2 - x1, y2 - y1), Image.Transform.QUAD, (*tl, *bl, *br, *tr),
        Image.Resampling.BICUBIC, fillcolor="white",
    )


def crop_ocr_bubble(image: Image.Image, boxes, index: int, angles, lines) -> Image.Image:
    """Hide neighbouring detected lines inside an RGB crop, never the current lines."""
    x, y, right, bottom = boxes[index]
    angle = angles[index] if angles is not None else 0
    crop = crop_bubble(image, boxes[index], angle)
    if not lines or not lines[index]:
        return crop
    # Axis-aligned editor coordinates cannot rule out an intersection once
    # either box has rotated. The actual line polygons below decide coverage.
    neighbours = [
        line for j, (l, t, r, b) in enumerate(boxes)
        if j != index and (angle or (angles is not None and angles[j])
                           or (l < right and r > x and t < bottom and b > y))
        for line in lines[j]
    ]
    if not neighbours:
        return crop

    import cv2
    import numpy as np

    transform = cv2.getRotationMatrix2D(((x + right) / 2, (y + bottom) / 2), angle, 1.0)
    transform[:, 2] -= (x, y)

    def polygon(line):
        corners = cv2.transform(np.float32([line["polygon"]]), transform)[0]
        return np.rint(corners).astype(np.int32)

    other = np.zeros((crop.height, crop.width), np.uint8)
    for line in neighbours:
        cv2.fillConvexPoly(other, polygon(line), 1)
    if not other.any():
        return crop
    keep = np.zeros_like(other)
    own = [polygon(line) for line in lines[index]]
    for points in own:
        cv2.fillConvexPoly(keep, points, 1)
    size = np.median([min(cv2.minAreaRect(points)[1]) for points in own])
    if keep.any() and np.count_nonzero(other > keep) >= size**2 / 2:
        radius = max(1, round(size / 8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        rgb = np.array(crop)
        rgb[cv2.dilate(other, kernel) > keep] = np.median(rgb[keep > 0], axis=0)
        crop.close()
        return Image.fromarray(rgb)
    return crop
