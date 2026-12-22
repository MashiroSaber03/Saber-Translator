"""
统一后处理模块

整合了 CTD 和 YOLO 中的后处理逻辑
"""

import logging
import math
from typing import List

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from src.core.bubble_geometry import rotated_box_polygon
from src.shared.image_helpers import is_panel_rule

from .data_types import TextBlock, TextLine
from .textline_merge import build_text_block_from_lines
from .smart_sort import sort_blocks_by_reading_order

logger = logging.getLogger("DetectorPostprocess")

# Scale relative to the long edge of the source, independent of scan resolution.
TITLE_FRACTION = 1 / 16


def _repeating_border(image: np.ndarray, line: TextLine) -> bool:
    """连续花边可能被两个检测器同时误认。用字间留白区分真正的重复字符。"""
    if line.confidence >= 0.9:
        return False
    x, y, right, bottom = line.xyxy
    crop = image[max(0, y):bottom, max(0, x):right]
    short, long = sorted(crop.shape[:2])
    if short < 3 or long < 6 * short:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] > gray.shape[1]:
        gray = gray.T
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() > 0.5:
        ink = 1 - ink
    if min(ink.any(0).mean(), ink.any(1).mean()) < 0.95:
        return False
    # Only a repeating structure across most of the band counts. Ignore its
    # outer edges, and shifts too small to represent a separate motif.
    band = gray[short // 5:short - short // 5]
    scores = cv2.matchTemplate(band, band[:, :long - long // 3], cv2.TM_CCOEFF_NORMED)
    return scores[0, short // 2:].max() > 0.7


def filter_panel_rules(image: np.ndarray, lines: list[TextLine]) -> list[TextLine]:
    """Remove straight and patterned borders before they merge with text."""
    return [line for line in lines if not is_panel_rule(image, line.xyxy) and not _repeating_border(image, line)]


def _complete_strokes(gray: np.ndarray, mask: np.ndarray, seed: np.ndarray, radius: int) -> None:
    """用原图笔画补分割缺口。只取已有文字支持的前景，不能整片膨胀到邻近画面。"""
    _, light = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contrast = light[seed > 0].mean() - light.mean()
    if abs(contrast) < 0.2:
        return
    foreground = light if contrast > 0 else 1 - light
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    area = stats[:, cv2.CC_STAT_AREA]
    near = cv2.distanceTransform(1 - seed, cv2.DIST_L2, 5) <= radius
    support = np.bincount(labels[near], minlength=count)
    marked = np.bincount(labels[seed > 0], minlength=count)
    # 必须已有笔迹，且大部分在原字附近。排除穿出取样边界的框线。
    selected = (marked >= area * 0.05) & (support * 3 >= area * 2)
    selected[0] = False
    selected[np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]] = False
    mask[selected[labels]] = 255


def _complete_title_fill(patch: Image.Image, mask: np.ndarray, seed: np.ndarray,
                         points: np.ndarray, scale: float) -> np.ndarray | None:
    """Recover clipped ends of a title whose letters share a solid fill."""
    rgb = np.asarray(patch.convert("RGB"))
    color = np.median(rgb[seed > 0], axis=0)
    fill = cv2.inRange(rgb, color - 40, color + 40)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(fill)
    w, h, area = stats[:, 2:].T
    # Look for several independently detected, solid letter-sized components.
    # A matching colour alone is insufficient evidence on illustrated covers.
    letters = (area >= scale**2 / 8) & (area <= 2 * scale**2) & (4 * area >= w * h)
    letters[np.r_[0, labels[0], labels[-1], labels[:, 0], labels[:, -1]]] = False
    marked = np.bincount(labels[seed > 0], minlength=count)
    across, along = sorted((points[1] - points[0], points[3] - points[0]), key=lambda v: v @ v)
    center = points.mean(axis=0)
    letters &= (marked > 0) & (2 * abs((centers - center) @ across) <= across @ across)
    if np.count_nonzero(letters & (2 * marked >= area)) < 3:
        return None
    ink = letters[labels]
    mask[ink] = 255
    # Extend only along the row, so a tall initial cannot absorb a subtitle.
    hull = cv2.convexHull(cv2.findNonZero(ink.view(np.uint8)))
    ends = (hull.reshape(-1, 2) - center) @ along / (along @ along)
    if np.max(abs(ends)) <= 0.5:
        return None
    return np.rint(center + np.outer([ends.min(), ends.max()], along)).astype(np.int32)


def _complete_region(image: Image.Image, mask: np.ndarray, pts: np.ndarray,
                     scale: float, *, title: bool) -> np.ndarray | None:
    # 普通笔画只查框边半个字。标题首尾的大字可能超出一个字以上。
    margin = math.ceil(scale * (1.5 if title else 0.5))
    x, y, w, h = cv2.boundingRect(pts)
    left, top = max(0, x - margin), max(0, y - margin)
    region = mask[top:y+h+margin, left:x+w+margin]
    local = pts - [left, top]
    inside = cv2.fillConvexPoly(np.zeros_like(region), local, 1)
    seed = np.uint8(region >= 128) & inside
    if not seed.any():
        return None
    with image.crop((left, top, left + region.shape[1], top + region.shape[0])) as patch:
        if title:
            ends = _complete_title_fill(patch, region, seed, local, scale)
            return ends + [left, top] if ends is not None else None
        radius = round(scale / 12)
        if radius:
            _complete_strokes(np.asarray(patch.convert("L")), region, seed, radius)

    ink = np.uint8(region >= 128)
    if not np.any(ink > inside):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    covered = np.bincount(labels[inside > 0], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    clipped = (covered * 2 >= area) & (covered < area)
    clipped[np.r_[0, labels[0], labels[-1], labels[:, 0], labels[:, -1]]] = False
    if not clipped.any():
        return None
    return cv2.findNonZero(np.uint8(clipped[labels])).reshape(-1, 2) + [left, top]


def complete_text_regions(
    blocks: list[TextBlock], mask: np.ndarray, image: Image.Image,
) -> list[tuple[int, int, int, int]]:
    """补全精确掩膜并让被截断的框覆盖实际笔迹，保留原始行信息。"""
    boxes = [block.xyxy for block in blocks]
    shapes = [block.shape for block in blocks]
    for i, block in enumerate(blocks):
        if not block.lines:
            continue
        scale = np.median([line.font_size for line in block.lines])
        pts = np.int32(block.polygon)
        for title in (False, True) if scale >= max(mask.shape) * TITLE_FRACTION else (False,):
            extra = _complete_region(image, mask, pts, scale, title=title)
            if extra is None:
                continue
            candidate = block.enclosing_box(np.vstack([pts, extra]))
            if max(abs(a - b) for a, b in zip(candidate, boxes[i])) < max(2, scale / 10):
                continue
            shape = Polygon(rotated_box_polygon(candidate, block.angle))
            extension = shape.difference(shapes[i])
            if not any(i != j and extension.intersects(other) for j, other in enumerate(shapes)):
                boxes[i], shapes[i] = candidate, shape
                pts = np.int32(shape.exterior.coords[:4])
    return boxes


def split_around_inset(block: TextBlock, inset: TextBlock) -> tuple[TextBlock, TextBlock] | None:
    """被框住的文字若在整组行的空角，先尝试拆开误合并的行，不能直接删掉它。"""
    if block is inset or len(block.lines) < 2 or not inset.area <= block.area <= inset.area * 10:
        return None
    if block.angle or not block.shape.covers(inset.shape.centroid):
        return None
    # 以行中心是否与邻框并排分组。旁白的末行常比首行短，不能按行尾分。
    axis = 0 if block.vertical else 1
    start, end = inset.shape.bounds[axis::2]
    beside, beyond = [], []
    for line in block.lines:
        (beside if start < line.center[axis] < end else beyond).append(line)
    if not beside or not beyond:
        return None
    a, b = build_text_block_from_lines(beside), build_text_block_from_lines(beyond)
    if a.shape.intersects(b.shape):
        return None
    # 分组后只容许外接框擦边，不能把原来交织的两段正文从中间截断。
    if any(part.shape.intersection(inset.shape).area > 0.1 * min(part.area, inset.area) for part in (a, b)):
        return None
    return a, b


def merge_overlapping_blocks(blocks: List[TextBlock], overlap_threshold: float = 0.7) -> List[TextBlock]:
    """按实际旋转区域去重，部分重叠的块沿用文本行分组规则。"""
    kept: list[TextBlock] = []
    remaining = list(reversed(blocks))
    while remaining:
        block = remaining.pop()
        for i in reversed(range(len(kept))):
            other = kept[i]
            if not block.shape.intersects(other.shape):
                continue
            outer, inner = (block, other) if block.area >= other.area else (other, block)
            parts = split_around_inset(outer, inner)
            if parts:
                kept.pop(i)
                remaining.extend((inner, *parts))
                break
            if other.shape.covers(block.shape):
                break
            if not block.shape.covers(other.shape):
                overlap = block.shape.intersection(other.shape).area
                if overlap <= overlap_threshold * min(block.shape.area, other.shape.area):
                    continue
                # 大部分落在正文内的小碎片不单算一行，否则会拉歪整框的角度。
                if inner.area * 10 < outer.area:
                    if inner is block:
                        break
                    kept.pop(i)
                    continue
                # 合并后的边界可能继续覆盖之前已比较的块。
                remaining.append(build_text_block_from_lines(kept.pop(i).lines + block.lines))
                break
            kept.pop(i)
        else:
            kept.append(block)
    return kept


def _simple_reading_order_sort(blocks: List[TextBlock], 
                                  right_to_left: bool = True) -> List[TextBlock]:
    """简单阅读顺序排序（日漫从右到左，从上到下）"""
    if not blocks:
        return blocks
    
    if right_to_left:
        # 日漫阅读顺序：从右到左，从上到下
        blocks = sorted(blocks, key=lambda b: (-b.xyxy[0], b.xyxy[1]))
    else:
        # 普通阅读顺序：从左到右，从上到下
        blocks = sorted(blocks, key=lambda b: (b.xyxy[1], b.xyxy[0]))
    
    return blocks


def sort_blocks_by_area(blocks: List[TextBlock], descending: bool = True) -> List[TextBlock]:
    """按面积排序"""
    return sorted(blocks, key=lambda b: b.area, reverse=descending)


def postprocess_blocks(blocks: List[TextBlock],
                       overlap_threshold: float = 0.7,
                       sort_method: str = 'smart',  # 'smart', 'area', 'reading', 'none'
                       img: np.ndarray = None,  # 用于分镜检测
                       right_to_left: bool = True) -> List[TextBlock]:  # 阅读方向
    """
    完整的后处理流程
    
    1. 删除被包围的小块
    2. 合并重叠度高的块
    3. 排序
    
    Args:
        sort_method: 排序方法
            - 'smart': 智能排序（分镜检测 + 标准差分析）
            - 'area': 按面积排序（默认行为）
            - 'reading': 按阅读顺序排序
            - 'none': 不排序
        img: 原始图像（用于分镜检测，仅 smart 模式需要）
        right_to_left: 是否从右到左阅读（日漫模式）
    """
    if (
        isinstance(overlap_threshold, bool)
        or not isinstance(overlap_threshold, (int, float))
        or not math.isfinite(float(overlap_threshold))
        or not 0 <= float(overlap_threshold) <= 1
    ):
        raise ValueError("文本块重叠阈值必须是 0 到 1 之间的数字")
    if sort_method not in {'smart', 'area', 'reading', 'none'}:
        raise ValueError(f"未知的文本块排序方法: {sort_method}")
    if not isinstance(right_to_left, bool):
        raise TypeError("阅读方向必须是布尔值")
    if not blocks:
        return blocks
    
    blocks = merge_overlapping_blocks(blocks, overlap_threshold)
    
    if sort_method == 'smart':
        blocks = sort_blocks_by_reading_order(blocks, right_to_left=right_to_left, img=img)
    elif sort_method == 'reading':
        blocks = _simple_reading_order_sort(blocks, right_to_left=right_to_left)
    elif sort_method == 'area':
        blocks = sort_blocks_by_area(blocks)
    # 'none' 则不排序
    
    logger.debug(f"后处理完成: {len(blocks)} 个文本块（排序: {sort_method}）")
    return blocks
