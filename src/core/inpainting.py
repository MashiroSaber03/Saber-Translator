from collections.abc import Callable
import logging

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.core.repair_mask import build_repair_mask
from src.interfaces.lama_interface import clean_image_with_lama
from src.shared import constants
from src.shared.repair_methods import LAMA_METHODS

logger = logging.getLogger("CoreInpainting")


def _paste_generated_background(image, generated, mask, bounds):
    """Extend the surrounding color difference through the repair selection."""
    left, top, right, bottom = bounds
    # Sample low-frequency color around the selection without borrowing its old ink.
    sigma = 2
    margin = 4 * sigma
    region = (max(left - margin, 0), max(top - margin, 0),
              min(right + margin, image.width), min(bottom + margin, image.height))
    with mask.crop(region) as selection:
        selected = np.asarray(selection)
        known = (selected == 0).astype(np.float32)
        # A single row or column has no 2-D neighbourhood for the colour correction.
        if min(known.shape) < 2 or not known.any():
            return Image.composite(generated, image, mask)
        with image.crop(region).convert("RGB") as base, generated.crop(region).convert("RGB") as patch:
            predicted = np.asarray(patch)
            difference = (np.asarray(base, dtype=np.float32) - predicted) * known[..., None]
        support = cv2.GaussianBlur(known, (0, 0), sigma)
        residual = cv2.GaussianBlur(difference, (0, 0), sigma) / np.maximum(support[..., None], 1e-6)
        correction = cv2.merge([
            cv2.inpaint(channel, selected, 3, cv2.INPAINT_NS) for channel in cv2.split(residual)
        ])
        restored = np.clip(np.rint(predicted + correction), 0, 255).astype(np.uint8)
        result = image.copy()
        with Image.fromarray(restored) as patch:
            result.paste(patch, region[:2], selection)
    return result


def repair_image(
    image, mask, method, *, reference_image=None, fill_color=None,
    disable_resize=False, regional_inpainting=False,
    check_active: Callable[[], None] | None = None,
):
    """Apply one repair to a page using the final binary mask (white repairs)."""
    bounds = mask.getbbox()
    if bounds is None:
        return image.copy()
    if method in LAMA_METHODS:
        with ImageOps.invert(mask) as lama_mask:
            result = clean_image_with_lama(
                image, lama_mask, lama_model=method, disable_resize=disable_resize,
                regional_inpainting=regional_inpainting,
            )
        if not isinstance(result, Image.Image):
            raise RuntimeError("LaMA 修复未返回图像")
        if result.size != image.size:
            result.close()
            raise RuntimeError("LaMA 修复结果尺寸与输入图像不一致")
        return result
    if method == "flux3":
        from src.interfaces.flux3_interface import generate_flux3_background

        reference = image if reference_image is None else reference_image
        with generate_flux3_background(reference, check_active=check_active) as generated:
            if generated.size != image.size:
                raise RuntimeError("FLUX.3 修复结果尺寸与输入图像不一致")
            return _paste_generated_background(image, generated, mask, bounds)
    if method == "solid":
        result = image.convert("RGB")
        result.paste(fill_color, mask=mask)
        return result
    raise ValueError(f"不支持的修复方法: {method}")


def _restore_uniform_backgrounds(source, repaired, mask):
    """Restore known solid paper colours where LaMa can invent faint strokes."""
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == source.width or y + h == source.height:
            continue
        # Require a complete, unmasked border. A neighbouring repair must not
        # be treated as evidence, nor may we paint over part of its selection.
        bounds = (x - 1, y - 1, x + w + 1, y + h + 1)
        region = mask[y - 1:y + h + 1, x - 1:x + w + 1]
        if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
            continue
        with source.crop(bounds).convert("RGB") as patch, Image.fromarray(region) as selection:
            colour = patch.getpixel((0, 0))
            patch.paste(colour, mask=selection)
            # Every visible pixel including holes must agree, down to the last bit.
            if patch.getcolors(1):
                repaired.paste(colour, bounds, selection)


def inpaint_bubbles(
    image_pil, bubble_coords, method=constants.DEFAULT_INPAINT_METHOD, fill_color=None,
    bubble_polygons=None, precise_mask=None, user_mask=None, mask_dilate_size=0,
    mask_box_expand_ratio=0, lama_model='lama_mpe', disable_resize=False,
    regional_inpainting=False, *, check_active: Callable[[], None] | None = None,
):
    """
    根据指定方法修复或填充图像中的气泡区域。

    Args:
        image_pil (PIL.Image.Image): 原始 PIL 图像。
        bubble_coords (list): 气泡坐标列表 [(x1, y1, x2, y2), ...]。
        method (str): 修复方法 ('solid', 'lama', 'flux3')。
        fill_color (str | None): 'solid' 方法使用的填充颜色；LaMA 不接受。
        bubble_polygons (list): 可选，气泡多边形坐标列表 [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ...]
                               如果提供，将使用多边形而不是矩形来创建掩码和填充
        precise_mask (np.ndarray): 可选，模型生成的精确文字掩膜（textMask）。
                                   先按当前文本框裁切，再应用膨胀及局部修复设置。
                                   手动修复和保留标记最后覆盖自动区域。
        user_mask (np.ndarray): 可选，用户笔刷掩膜（userMask）。
                                白色(255)=用户标记需要修复的区域
                                黑色(0)=用户标记需要保留的区域
                                灰色(127)=未修改，使用自动检测结果
        mask_dilate_size (int): 自动掩膜膨胀上限（像素），小块文字贴近边线时可收窄。
        mask_box_expand_ratio (int): 标注框区域扩大比例（%），用于扩大标注框的收录范围。
        lama_model (str): 'lama_mpe' (速度优化)、'litelama' (通用) 或 'lama_manga' (漫画)
        disable_resize (bool): 是否禁止 LaMA 自动缩放。
        regional_inpainting (bool): 是否按局部区域保留上下文并分别修复。
        check_active: FLUX.3 推理期间检查任务是否仍有执行权的回调。

    Returns:
        PIL.Image.Image: 处理后的 PIL 图像。
    """
    if not isinstance(image_pil, Image.Image):
        raise ValueError("修复输入必须是 PIL 图像")
    if not isinstance(bubble_coords, list):
        raise ValueError("气泡坐标必须是数组")
    if not bubble_coords and user_mask is None:
        logger.debug("无气泡坐标，跳过修复")
        return image_pil.copy()

    if method not in {"solid", "lama", "flux3"}:
        raise ValueError(f"不支持的修复方法: {method}")
    if method == "solid":
        if not isinstance(fill_color, str) or not (
            len(fill_color) == 7
            and fill_color.startswith("#")
            and all(
                character in "0123456789abcdefABCDEF"
                for character in fill_color[1:]
            )
        ):
            raise ValueError("填充颜色必须是 #RRGGBB")
    elif fill_color is not None:
        raise ValueError("模型修复不接受填充颜色")
    if method == "lama" and lama_model not in LAMA_METHODS:
        raise ValueError("LaMA 模型必须是 lama_mpe、litelama 或 lama_manga")
    if not isinstance(disable_resize, bool):
        raise ValueError("disable_resize 必须是布尔值")
    repair_mask = build_repair_mask(
        (image_pil.height, image_pil.width), bubble_coords, bubble_polygons,
        precise_mask, user_mask, mask_dilate_size, mask_box_expand_ratio,
        method, regional_inpainting, source=image_pil,
    )
    with Image.fromarray(repair_mask) as mask:
        result = repair_image(
            image_pil, mask, lama_model if method == "lama" else method,
            fill_color=fill_color, disable_resize=disable_resize,
            regional_inpainting=regional_inpainting, check_active=check_active,
        )
    if method == "lama" and precise_mask is not None and user_mask is None:
        _restore_uniform_backgrounds(image_pil, result, repair_mask)
    return result
