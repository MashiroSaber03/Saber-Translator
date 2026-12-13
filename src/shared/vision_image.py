"""Image sizing shared by manga analysis and character reference reading."""

import io
import logging

from PIL import Image

logger = logging.getLogger("MangaInsight.VLM")


def prepare_image(image_bytes: bytes, max_size: int) -> tuple[bytes, str]:
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("VLM image must be non-empty bytes")
    if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 0:
        raise ValueError("VLM image_max_size must be a non-negative integer")

    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        media_type = Image.MIME.get(image.format or "")
        if not media_type or not media_type.startswith("image/"):
            raise ValueError("VLM image format is unsupported")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("VLM image dimensions are invalid")
        if max_size == 0 or max(width, height) <= max_size:
            return image_bytes, media_type

        ratio = max_size / max(width, height)
        resized = image.resize(
            (max(1, round(width * ratio)), max(1, round(height * ratio))),
            Image.Resampling.LANCZOS,
        )
        if resized.mode != "RGB":
            resized = resized.convert("RGB")
        output = io.BytesIO()
        resized.save(output, format="JPEG", quality=85)
        result = output.getvalue()
        if not result:
            raise ValueError("VLM image compression produced an empty image")
        logger.debug(
            "压缩 VLM 图片: %sx%s -> %sx%s",
            width,
            height,
            resized.width,
            resized.height,
        )
        return result, "image/jpeg"
