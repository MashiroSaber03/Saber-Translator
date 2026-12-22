"""Shared automatic-mask geometry and manual overrides; no model imports."""

import math
import cv2
import numpy as np


def _validate_bubble_geometry(bubble_coords, bubble_polygons=None):
    if not isinstance(bubble_coords, list):
        raise ValueError("气泡坐标必须是数组")
    if bubble_polygons is not None and not isinstance(bubble_polygons, list):
        raise ValueError("气泡多边形必须是数组")
    if bubble_polygons is not None and len(bubble_polygons) != len(bubble_coords):
        raise ValueError("气泡多边形数量与坐标数量不匹配")
    for index, coords in enumerate(bubble_coords):
        if (
            not isinstance(coords, (list, tuple))
            or len(coords) != 4
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in coords
            )
        ):
            raise ValueError(f"气泡 {index} 坐标必须包含四个整数")
        x1, y1, x2, y2 = coords
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"气泡 {index} 坐标必须描述正面积区域")
        if bubble_polygons is None or not bubble_polygons[index]:
            continue
        polygon = bubble_polygons[index]
        if (
            not isinstance(polygon, list)
            or len(polygon) != 4
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in point
                )
                for point in polygon
            )
        ):
            raise ValueError(f"气泡 {index} 多边形必须包含四个整数点")


def _box_mask(shape, coords, polygons, expand_ratio=0):
    mask = np.zeros(shape, dtype=np.uint8)
    for i, (x, y, right, bottom) in enumerate(coords):
        polygon = polygons[i] if polygons is not None else None
        points = np.asarray(polygon or [[x, y], [right, y], [right, bottom], [x, bottom]], dtype=np.int32)
        if expand_ratio:
            points = points.astype(np.float32)
            center = points.mean(axis=0)
            points = np.rint(center + (points - center) * (1 + expand_ratio / 100)).astype(np.int32)
        cv2.fillPoly(mask, [points], 255)
    return mask


def _dilate_text(mask, radius, source):
    """Limit growth where a small label's clear margin gives way to a border."""
    def kernel(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)

    grown = cv2.dilate(mask, kernel(radius))
    if source is None or radius < 2:
        return grown

    # 长图只在小块内标出连通像素。内孔跳过，孔中的独立文字仍有自己的外轮廓。
    half = kernel(radius // 2)
    contours, hierarchy = cv2.findContours(grown, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        if hierarchy[0, i, 3] >= 0 or min(w, h) > 6 * radius:
            continue
        region = np.s_[y:y+h, x:x+w]
        ink = mask[region]
        core = cv2.dilate(ink, half)
        component = grown[region].copy()
        cv2.floodFill(component, None, tuple(contour[0, 0] - (x, y)), 1, flags=8)
        added = (component == 1) & (ink == 0)
        inner, outer = added & (core != 0), added & (core == 0)
        if not inner.any() or not outer.any():
            continue
        with source.crop((x, y, x+w, y+h)) as patch:
            gray = np.asarray(patch.convert('L'))
        near, far = gray[inner], gray[outer]
        # A colour shift alone may just be a thick outline. Require a sharp
        # increase in local contrast as well, on either light or dark paper.
        if abs(far.mean() - near.mean()) > 16 and far.std() - near.std() > 32:
            grown[region][outer] = 0
    return grown


def build_automatic_mask_layers(
    image_size,
    bubble_coords,
    bubble_polygons=None,
    precise_mask=None,
    mask_dilate_size=0,
    mask_box_expand_ratio=0,
    method='lama',
    regional_inpainting=False,
    *,
    source=None,
):
    """Return box range and processed automatic mask (255=selected).

    Preview and repair share these stages. Without a precise mask, preserve the
    existing text-box fallback, which does not use expansion or dilation.
    """
    _validate_bubble_geometry(bubble_coords, bubble_polygons)
    if len(image_size) < 2 or image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError("图像尺寸无效")
    if isinstance(mask_dilate_size, bool) or not isinstance(mask_dilate_size, int) or mask_dilate_size < 0:
        raise ValueError("mask_dilate_size 必须是非负整数")
    if (isinstance(mask_box_expand_ratio, bool) or not isinstance(mask_box_expand_ratio, (int, float))
            or not math.isfinite(float(mask_box_expand_ratio)) or mask_box_expand_ratio < 0):
        raise ValueError("mask_box_expand_ratio 必须是非负有限数字")
    if not isinstance(regional_inpainting, bool):
        raise ValueError("regional_inpainting 必须是布尔值")
    shape = tuple(image_size[:2])
    if precise_mask is not None and (not isinstance(precise_mask, np.ndarray) or precise_mask.ndim != 2
                                    or precise_mask.dtype != np.uint8 or precise_mask.shape != shape):
        raise ValueError("精确文字掩膜必须是与原图同尺寸的 uint8 单通道数组")
    ratio = mask_box_expand_ratio if precise_mask is not None else 0
    box_mask = _box_mask(shape, bubble_coords, bubble_polygons, ratio)
    if precise_mask is None or not bubble_coords:
        return box_mask, box_mask

    result = box_mask * (precise_mask >= 128)
    if mask_dilate_size:
        result = _dilate_text(result, mask_dilate_size, source)
    if method == 'lama' and regional_inpainting:
        radius = max(1, round(2 * min(shape) / 1024))
        result = cv2.morphologyEx(np.pad(result, radius), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
        result = result[radius:-radius, radius:-radius]
    if ratio:
        # 只保留和原框相连的笔迹。必须在膨胀、边线保护和闭合之后判断连通性。
        original = _box_mask(shape, bubble_coords, bubble_polygons)
        count, labels = cv2.connectedComponents(result)
        keep = np.zeros(count, dtype=np.uint8)
        keep[labels[original > 0]] = 255
        if not keep[1:].all():
            keep[0] = 0
            result = keep[labels]
    return box_mask, result


def build_repair_mask(
    image_size, bubble_coords, bubble_polygons=None, precise_mask=None,
    user_mask=None, mask_dilate_size=0, mask_box_expand_ratio=0,
    method='lama', regional_inpainting=False, *, source=None,
):
    """Return the final binary mask after automatic processing and user overrides."""
    _, automatic = build_automatic_mask_layers(
        image_size, bubble_coords, bubble_polygons, precise_mask,
        mask_dilate_size, mask_box_expand_ratio, method, regional_inpainting,
        source=source,
    )
    return apply_user_mask(automatic, user_mask)


def apply_user_mask(automatic, user_mask):
    if user_mask is None:
        return automatic
    if (not isinstance(user_mask, np.ndarray) or user_mask.dtype != np.uint8
            or user_mask.shape != automatic.shape):
        raise ValueError("用户掩膜必须是与原图同尺寸的 uint8 单通道数组")
    result = automatic.copy()
    result[user_mask > 200] = 255
    result[user_mask < 50] = 0
    return result
