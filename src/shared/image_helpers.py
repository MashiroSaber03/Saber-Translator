"""
图像处理辅助模块，提供图像处理相关的通用函数
"""

import base64
import io

import numpy as np
from PIL import Image


VISION_IMAGE_JPEG_QUALITY = 95


def encode_vision_image(
    image: Image.Image,
    *,
    compress: bool,
) -> tuple[str, str]:
    """Encode a PIL image for an OpenAI-compatible vision request."""

    if not isinstance(image, Image.Image):
        raise TypeError("待编码图片必须是 PIL Image")
    if not isinstance(compress, bool):
        raise TypeError("视觉模型图片压缩开关必须是布尔值")

    converted = image.convert("RGB") if compress and image.mode != "RGB" else image
    try:
        with io.BytesIO() as buffered:
            if compress:
                converted.save(
                    buffered,
                    format="JPEG",
                    quality=VISION_IMAGE_JPEG_QUALITY,
                    optimize=True,
                    subsampling=0,
                )
                media_type = "image/jpeg"
            else:
                converted.save(buffered, format="PNG")
                media_type = "image/png"
            encoded = base64.b64encode(buffered.getvalue()).decode("ascii")
    finally:
        if converted is not image:
            converted.close()
    return encoded, media_type


def image_to_rgb_array(image: Image.Image):
    """Copy a PIL image into a three-channel NumPy array."""

    if not isinstance(image, Image.Image):
        raise TypeError("待转换图片必须是 PIL Image")
    converted = image.convert("RGB")
    try:
        return np.array(converted)
    finally:
        if converted is not image:
            converted.close()


def is_panel_rule(image: np.ndarray, coords: tuple[int, int, int, int]) -> bool:
    """Identify a slender border from a continuous or repeating cross-section."""
    x1, y1, x2, y2 = coords
    if y2 - y1 > x2 - x1:
        image = image.swapaxes(0, 1)
        x1, y1, x2, y2 = y1, x1, y2, x2
    length, thickness = x2 - x1, y2 - y1
    if thickness <= 0 or length < 6 * thickness:
        return False

    # Compare slightly beyond the box to distinguish continuous borders from
    # bounded marks such as dashes. This also reveals an edge at the crop boundary.
    if x1 < 2 or x2 + 2 > image.shape[1] or y1 < 0 or y2 > image.shape[0]:
        return False
    strip = image[max(0, y1 - 1):y2 + 1, x1 - 2:x2 + 2].astype(np.int16)
    contrast = 24
    if np.abs(np.diff(np.median(strip, axis=1), axis=0)).max(initial=0) < contrast:
        return False

    # A text stroke anywhere on the border interrupts the repeated cross-section.
    max_period = min(2 * thickness, length // 8)
    return any(
        np.all(np.abs(strip[:, shift:] - strip[:, :-shift]) < contrast)
        for shift in range(1, max_period + 1)
    )
