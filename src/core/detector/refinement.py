"""
SaberYOLO 二阶段分框与漏检纠正
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon, box

from src.core.bubble_geometry import rotated_box_polygon
from src.shared import constants
from .base import as_bgr
from .data_types import DetectionResult, TextBlock, TextLine
from .geometry import merge_gap
from .postprocess import split_around_inset
from .registry import DETECTOR_SABER_YOLO, detect
from .smart_sort import sort_blocks_by_reading_order
from .textline_merge import build_text_block_from_lines


def _normalize_overlap_threshold(value) -> float:
    if value is None:
        return constants.SABER_YOLO_REFINE_OVERLAP_THRESHOLD
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0 <= float(value) <= 1
    ):
        raise ValueError("SaberYOLO 重叠阈值必须是 0 到 1 之间的数字")
    return float(value)


def _decorative_strokes(line: TextLine, image: np.ndarray) -> bool:
    """排除放射状强调线，以及贯穿长框、没有独立文字的单根线条。"""
    x, y, right, bottom = line.xyxy
    margin = round(line.font_size / 2)
    left, top = max(0, x - margin), max(0, y - margin)
    gray = cv2.cvtColor(image[top:bottom + margin, left:right + margin], cv2.COLOR_BGR2GRAY)
    inside = cv2.fillConvexPoly(np.zeros_like(gray), line.pts - [left, top], 1) > 0
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
    if ink[inside].mean() > 0.5:
        ink = 1 - ink
    if 0.25 < line.aspect_ratio < 4:
        # 只取框内独立的条形轮廓。点、复杂字形和方向一致的数字或标点保留。
        angles = []
        for contour in cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) == 0 or cv2.pointPolygonTest(line.pts, (left + cx, top + cy), False) < 0:
                continue
            if max(w, h) < 1.5 * min(w, h) or cv2.contourArea(contour) < 0.75 * w * h:
                return False
            angles.append(angle + 90 if h > w else angle)
        return len(angles) >= 3 and np.ptp(np.unwrap(angles, period=180)) > 15

    # 在带边距的原图上求连通域，只统计框内的笔迹。裁断边缘会把连续花边切成一排假字。
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    area = np.bincount(labels[inside], minlength=count)
    area[0] = 0
    main = area.argmax()
    # 背景穿过文字时也会有大连通域。只把几乎所有笔迹都连成一体的行视作线条。
    if area[main] <= 0.9 * area.sum():
        return False
    u, v, w, h = stats[main, :4]
    if right - x > bottom - y:
        return left + u <= x - margin / 2 and left + u + w >= right + margin / 2
    return top + v <= y - margin / 2 and top + v + h >= bottom + margin / 2


def _is_line_texture(line: TextLine, image: np.ndarray, confirmed: Sequence[Polygon]) -> bool:
    """只检查低置信度、没有另一检测器支持的行。"""
    if line.confidence >= 0.9 or line.font_size < 3:
        return False
    if line.confidence >= 0.75 and 0.2 < line.aspect_ratio < 5:
        return False
    center = line.polygon.centroid
    if any(ref.covers(center) for ref in confirmed):
        return False
    if line.confidence < 0.75 and _decorative_strokes(line, image):
        return True
    if 0.2 < line.aspect_ratio < 5:
        return False
    x, y, right, bottom = line.xyxy
    dx, dy = cv2.spatialGradient(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY))
    # 只统计文本行四边形内的笔画，倾斜时外接矩形常包含相邻图案。
    inside = np.zeros(dx.shape, np.uint8)
    cv2.fillConvexPoly(inside, line.pts - line.xyxy[:2], 1)
    dx, dy = dx[inside > 0], dy[inside > 0]
    # 梯度方向加倍后，平行线的两侧同向；再加倍则横竖网格也同向。
    # 用梯度能量加权，避免浅色底纹和压缩噪声主导判断。
    parallel = (dx + 1j * dy) ** 2
    energy = np.abs(parallel)
    grid = parallel ** 2 / np.maximum(energy, 1)
    return max(abs(parallel.sum()), abs(grid.sum())) > energy.sum() * (2 / 3)


def _split_shared_line(line: TextLine, block: TextBlock, refs: Sequence[Polygon], parts,
                       mask: np.ndarray | None):
    """按行的长轴分配跨栏文字。辅助框指示归属，原图笔迹决定切口。"""
    axis = int(line.is_vertical)
    minimum = min(line.area / 8, line.font_size ** 2)
    spans = sorted((*part.bounds[axis::2], i) for i, part in enumerate(parts) if part.area >= minimum)
    if not spans or max(part.area for part in parts) >= 0.85 * line.area:
        return []

    bounds = list(line.polygon.bounds)
    if len(spans) == 1:
        # 只有另一栏独立落在多出的半行下方才切分。上下叠放的框不能作为分栏依据。
        a, b, i = spans[0]
        bounds[axis::2] = a, b
        tail = line.polygon.difference(box(*bounds))
        if tail.geom_type == 'Polygon' and tail.area > line.area / 2:
            start, end = tail.bounds[axis::2]
            if any(start <= ref.bounds[axis] and ref.bounds[axis + 2] <= end
                   and tail.distance(ref) < line.font_size * 3 for ref in refs):
                return [(i, parts[i]), (None, tail)]
        return []

    if sum(parts[i].area for _, _, i in spans) < 0.6 * line.area:
        return []
    if mask is None:
        return [(i, parts[i]) for _, _, i in spans] if all(
            first[1] <= second[0] for first, second in zip(spans, spans[1:])
        ) else []
    x, y, right, bottom = line.xyxy
    ink = mask[max(y, 0):bottom, max(x, 0):right]
    gaps = np.flatnonzero(~(ink >= 128).any(axis=axis)) + max(0, line.xyxy[axis])
    pieces = []
    start, end = bounds[axis::2]
    for pos, (a, b, i) in enumerate(spans):
        cut = end
        if pos + 1 < len(spans):
            c, d, j = spans[pos + 1]
            if d <= b:
                return []
            # 辅助框重叠超过一个字时，两边都要有独立的行作证，避免切断一条长注释。
            if b - c > line.font_size and not all(
                any(other is not line and ref.covers(other.polygon.centroid) for other in block.lines)
                for ref in (refs[i], refs[j])
            ):
                return []
            # 不规则气泡的外接框会交叠，优先保留较小框中的字。
            cut = (b + c) / 2 if b <= c else (b if refs[i].area < refs[j].area else c)
            if gaps.size:
                gap = gaps[np.abs(gaps - cut).argmin()]
                if start < gap < d and abs(gap - cut) < line.font_size:
                    cut = gap
        limits = list(parts[i].bounds)
        limits[axis::2] = start, cut
        part = line.polygon.intersection(box(*limits))
        if part.area < minimum:
            return []
        pieces.append((i, part))
        start = cut
    return pieces


def _regular_paragraph(block: TextBlock) -> bool:
    """至少两个等距行间隔和共同的对齐线，避免辅助框将短行切成独立气泡。"""
    if len(block.lines) < 3:
        return False
    axis = int(block.vertical)
    sizes = [line.font_size for line in block.lines]
    size = np.median(sizes)
    centers = np.array([line.center for line in block.lines])
    pitch = np.diff(np.sort(centers[:, 1 - axis]))
    if np.ptp(sizes) > size / 2 or not 0.75 * size <= pitch.mean() <= 1.75 * size:
        return False
    starts, ends = np.array([line.xyxy[axis::2] for line in block.lines]).T
    drift = min(np.ptp(starts), np.ptp(ends), np.ptp(centers[:, axis]))
    return max(drift, np.ptp(pitch)) <= size / 4


def _split_block_by_reference_blocks(
    block: TextBlock, references: Sequence[Polygon], overlap_threshold: float,
    mask: np.ndarray | None,
) -> Optional[List[TextBlock]]:
    if len(block.lines) < 2:
        return None
    area = block.shape
    candidates = [
        ref for ref in references
        if area.intersects(ref) and (
            area.covers(ref.centroid) or area.intersection(ref).area >= overlap_threshold * ref.area
        )
    ]
    if len(candidates) < 2:
        return None

    groups = [[] for _ in candidates]
    separate = []
    caption = []
    for line in block.lines:
        parts = [line.polygon.intersection(ref) for ref in candidates]
        pieces = _split_shared_line(line, block, candidates, parts, mask)
        if pieces:
            for i, part in pieces:
                corners = part.minimum_rotated_rectangle.exterior.coords
                segment = TextLine(np.rint(corners[:4]), confidence=line.confidence)
                if i is None:
                    separate.append([segment])
                else:
                    groups[i].append(segment)
            continue

        best = max(range(len(parts)), key=lambda i: parts[i].area)
        if not parts[best].area:
            center = Point(line.center)
            best = min(range(len(candidates)), key=lambda i: center.distance(candidates[i].centroid))
            ref = candidates[best]
            margin = 1.5 * line.font_size
            # 保留靠近框中心的行。长气泡的短尾行也可能整行紧贴框边。
            if center.distance(ref.centroid) > margin and not ref.buffer(margin).covers(line.polygon):
                if caption and merge_gap(caption[-1], line) is None:
                    return None
                caption.append(line)
                continue
        groups[best].append(line)

    if caption:
        # 跨栏旁白必须横跨两段有多行支持的对白，孤立碎片不能充当一栏。
        axis = int(block.vertical)
        start = min(line.xyxy[axis] for line in caption)
        end = max(line.xyxy[axis + 2] for line in caption)
        columns = (ref for ref, group in zip(candidates, groups) if len(group) > 1)
        if sum(start <= ref.centroid.coords[0][axis] <= end for ref in columns) < 2:
            return None
        separate.append(caption)
    groups = [group for group in groups if group]
    if len(groups) < 2:
        return None
    whole_lines = not separate and sum(map(len, groups)) == len(block.lines)
    if (caption or whole_lines) and _regular_paragraph(block):
        return None
    return [build_text_block_from_lines(group) for group in groups + separate]


def _overlapping_fragments(group: list[TextBlock], ref: TextBlock, references: Sequence[TextBlock]) -> bool:
    """Only collapse repetitions of the same line, never neighbouring columns or a separate credit."""
    if any(len(b.lines) != 1 or not ref.shape.covers(b.shape.centroid) for b in group):
        return False
    main = max(group, key=lambda b: b.area).lines[0].polygon
    if any(main.intersection(b.lines[0].polygon).area <= b.lines[0].area / 2 for b in group):
        return False
    return not any(other is not ref and other.shape.covers(b.shape.centroid) for other in references for b in group)


def _recover_missing_blocks(
    blocks: list[TextBlock], references: Sequence[TextBlock], mask: np.ndarray,
    raw_lines: Sequence[TextLine],
) -> None:
    """Recover an omitted block only when the primary text mask corroborates it."""
    for ref in references:
        if len(ref.lines) != 1 or ref.lines[0].confidence < 0.7:
            continue
        shape = ref.shape
        hits = [(i, shape.intersection(b.shape).area) for i, b in enumerate(blocks) if shape.intersects(b.shape)]
        matches = [(i, a) for i, a in hits if a > min(shape.area, blocks[i].shape.area) * 0.1]
        if len(matches) > 1 and not _overlapping_fragments([blocks[i] for i, _ in matches], ref, references):
            continue
        if len(matches) == 1:
            index, area = matches[0]
            if area < 0.75 * blocks[index].shape.area or area >= 0.85 * shape.area:
                continue

        x, y, right, bottom = map(int, shape.bounds)
        x, y = max(0, x), max(0, y)
        roi = mask[y:bottom + 1, x:right + 1]
        if not roi.size:
            continue
        ink = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(ink, np.int32(ref.polygon) - [x, y], 1)
        ink[roi < 128] = 0
        total = cv2.countNonZero(ink)
        if total < 0.06 * shape.area:
            continue
        if len(matches) > 1:
            # Both detectors see a single region. Fit the ink once rather than
            # asking OCR to read the same strokes in several overlapping crops.
            main = max((blocks[i] for i, _ in matches), key=lambda b: b.area)
            points = cv2.findNonZero(ink).reshape(-1, 2) + [x, y]
            corners = rotated_box_polygon(main.enclosing_box(points), main.angle)
            for i, _ in reversed(matches):
                blocks.pop(i)
            blocks.append(TextBlock(lines=[TextLine(np.int32(corners), confidence=ref.lines[0].confidence)]))
            continue
        for i, _ in hits:
            cv2.fillConvexPoly(ink, np.int32(blocks[i].polygon) - [x, y], 0)
        missing = cv2.countNonZero(ink)
        if not missing:
            continue
        if missing < 0.1 * total:
            # 单独一行的短词或标点可能小到被面积筛掉。只在两次检测都确认时
            # 补回该行的范围，不把零星笔迹当成新框，也不改变正文的行方向。
            if not matches:
                continue
            extra = []
            for line in raw_lines:
                center = line.polygon.centroid
                if not shape.covers(center) or blocks[index].shape.covers(center):
                    continue
                left, top, right, bottom = line.xyxy
                if ink[max(0, top - y):bottom - y + 1, max(0, left - x):right - x + 1].any():
                    extra.append(line.pts)
            if not extra:
                continue
            points = np.vstack(extra)
        elif not matches:
            # 独立的大块近方形区域易把插画当字。只有笔迹足够密才新增，
            # 不影响已有文字的补边、窄长文字行和普通尺寸的小字。
            size = ref.lines[0].font_size
            if size >= min(mask.shape) / 10 and shape.area <= 2 * size**2 and total < shape.area / 4:
                continue
            blocks.append(ref)
            continue
        else:
            points = cv2.convexHull(cv2.findNonZero(ink)).reshape(-1, 2) + [x, y]
        block = blocks[index]
        # Each reference contributes only ink outside the current bounds.
        if block.extra_ink is not None:
            points = np.vstack((block.extra_ink, points))
        enlarged = replace(block, extra_ink=points)
        if not any(i != index and enlarged.shape.intersects(b.shape) for i, b in enumerate(blocks)):
            # 只补边时仍是原来的分组，保留整页的排序依据。
            block.extra_ink = points
            block.invalidate_geometry_cache()


def refine_detection_result_with_reference_blocks(
    detection_result: DetectionResult,
    reference_result: DetectionResult,
    image: Image.Image | np.ndarray,
    right_to_left: bool = True,
    reference_overlap_threshold: float = constants.SABER_YOLO_REFINE_OVERLAP_THRESHOLD,
) -> DetectionResult:
    normalized_overlap_threshold = _normalize_overlap_threshold(reference_overlap_threshold)
    img_cv = as_bgr(image)
    references = [ref for ref in reference_result.blocks if ref.shape.area]
    polygons = [ref.shape for ref in references]
    confirmed = [ref.shape for ref in references if any(line.confidence >= 0.5 for line in ref.lines)]
    refined_blocks: List[TextBlock] = []
    for block in detection_result.blocks:
        if detection_result.mask is not None:
            lines = [line for line in block.lines if not _is_line_texture(line, img_cv, confirmed)]
            if len(lines) != len(block.lines):
                block = build_text_block_from_lines(lines)
                if block is None:
                    continue
        replacement_blocks = _split_block_by_reference_blocks(
            block,
            polygons,
            normalized_overlap_threshold,
            detection_result.mask,
        )
        if replacement_blocks is None:
            refined_blocks.append(block)
            continue

        # 分栏后可能仍夹着跨栏旁白。只拆分，不能再把刚分开的相邻框合并。
        for group in replacement_blocks:
            for other in replacement_blocks:
                parts = split_around_inset(group, other)
                if parts:
                    refined_blocks.extend(parts)
                    break
            else:
                refined_blocks.append(group)

    if detection_result.mask is not None:
        _recover_missing_blocks(refined_blocks, references, detection_result.mask, detection_result.raw_lines)
    if len(refined_blocks) == len(detection_result.blocks) and all(
        a is b for a, b in zip(refined_blocks, detection_result.blocks)
    ):
        return detection_result

    sorted_blocks = sort_blocks_by_reading_order(
        refined_blocks,
        right_to_left=right_to_left,
        img=img_cv,
    )
    return DetectionResult(
        blocks=sorted_blocks,
        mask=detection_result.mask,
        raw_lines=detection_result.raw_lines,
    )


def apply_saber_yolo_refinement(
    image: Image.Image | np.ndarray,
    detection_result: DetectionResult,
    detector_type: Optional[str] = None,
    enabled: Optional[bool] = None,
    right_to_left: bool = True,
    reference_overlap_threshold: Optional[float] = None,
) -> DetectionResult:
    if detector_type == DETECTOR_SABER_YOLO:
        return detection_result

    if enabled is None:
        enabled = constants.ENABLE_SABER_YOLO_REFINE
    if reference_overlap_threshold is None:
        reference_overlap_threshold = (
            constants.SABER_YOLO_REFINE_OVERLAP_THRESHOLD
        )
    else:
        reference_overlap_threshold = _normalize_overlap_threshold(reference_overlap_threshold)

    if not enabled or (detection_result.mask is None and len(detection_result.raw_lines) < 2):
        return detection_result

    reference_result = detect(
        image,
        detector_type=DETECTOR_SABER_YOLO,
        merge_lines=False,
        sort_method='none',
        enable_aux_yolo_detection=False,
    )

    return refine_detection_result_with_reference_blocks(
        detection_result,
        reference_result,
        image,
        right_to_left=right_to_left,
        reference_overlap_threshold=reference_overlap_threshold,
    )
