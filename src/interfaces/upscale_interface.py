"""Available 2× upscalers for page jobs."""

from collections.abc import Callable
from typing import Protocol

from PIL import Image

from src.interfaces.waifu2x_interface import Waifu2xUpscaler
from src.shared.model_catalog import WAIFU2X_MODEL


class Upscaler(Protocol):
    def run(self, image: Image.Image, check_active: Callable[[], None]) -> Image.Image: ...
    def release(self) -> None: ...


UPSCALERS: dict[str, Callable[[], Upscaler]] = {
    WAIFU2X_MODEL.model_id: Waifu2xUpscaler,
}
