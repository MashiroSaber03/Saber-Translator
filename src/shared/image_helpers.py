"""
图像处理辅助模块，提供图像处理相关的通用函数
"""

import base64
import io

import numpy as np
from PIL import Image


VISION_IMAGE_JPEG_QUALITY = 95


def as_rgb(image: Image.Image) -> Image.Image:
    """Return the original RGB image or convert it once, before resampling."""
    return image if image.mode == "RGB" else image.convert("RGB")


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

    converted = as_rgb(image) if compress else image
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
    return np.array(as_rgb(image))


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
    import cv2

    # A repeated string of punctuation can end in a gap wider than two pixels.
    # Check a full period beyond its ends when the page allows it.
    max_period = min(2 * thickness, length // 8)
    strip = np.ascontiguousarray(image[max(0, y1 - 1):y2 + 1, max(0, x1 - max_period):x2 + max_period])
    contrast = 24
    # Compare the largest change in any channel without a difference image per
    # shift. Only a periodic strip needs the more expensive contrast check.
    for shift in range(1, max_period + 1):
        if cv2.norm(strip[:, shift:], strip[:, :-shift], cv2.NORM_INF) < contrast:
            return bool(np.abs(np.diff(np.median(strip, axis=1), axis=0)).max(initial=0) >= contrast)
    return False
