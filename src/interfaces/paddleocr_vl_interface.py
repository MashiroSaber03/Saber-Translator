"""PaddleOCR-VL bubble OCR using the native Transformers model."""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.core.bubble_geometry import crop_ocr_bubble
from src.shared import constants
from src.shared.image_helpers import as_rgb
from src.shared.memory_errors import is_memory_allocation_error
from src.shared.paddleocr_vl import (
    PADDLEOCR_VL_LANGUAGE_NAMES,
    build_paddleocr_vl_prompt,
)
from src.shared.model_catalog import model_directory, require_local_models
from src.shared.user_logging import inline_log_text, user_log

logger = logging.getLogger("PaddleOCR_VL")

PADDLEOCR_VL_MAX_NEW_TOKENS = 512
_REPEATED_TAIL_TOKENS = 96
_MAX_REPEAT_PERIOD = 16
_MAX_SINGLE_LINE_THICKNESS = 192
_RUBY_TAG_RE = re.compile(r"<ruby>(.*?)</ruby>", re.DOTALL)
_RUBY_ANNOTATION_RE = re.compile(r"<r[tp]>.*?</r[tp]>", re.DOTALL)
_HALFWIDTH_DOTS_RE = re.compile(r"\uff65{2,}")


def _clean_ocr_text(text: str) -> str:
    """Strip HTML ruby furigana tags and normalize halfwidth dot ellipses emitted by PaddleOCR-VL-1.8."""
    cleaned = _RUBY_TAG_RE.sub(
        lambda match: _RUBY_ANNOTATION_RE.sub("", match.group(1)),
        text,
    )
    return _HALFWIDTH_DOTS_RE.sub("…", cleaned).strip()


def _dot_leader(image: Image.Image) -> str | None:
    """Read rows or columns consisting entirely of regularly spaced, solid dots.

    Autoregressive decoding can invent symbols or loop on these featureless
    runs. Leave mixed text and ambiguous marks to the model.
    """
    if max(image.size) < 2 * min(image.size):
        return None
    gray = np.asarray(image.convert("L"))
    if np.ptp(gray) < 24:
        return None
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() > 0.5:
        ink = 1 - ink
    count, _, stats, centers = cv2.connectedComponentsWithStats(ink)
    if count < 4:  # background plus at least three marks
        return None
    sizes = stats[1:, 2:4]
    diameter = np.median(sizes)
    # A round dot scaled down to a few pixels can alternate between 2 and 3 px.
    if diameter < 3 or np.max(abs(sizes - diameter)) > max(1, diameter / 4):
        return None
    fill = stats[1:, cv2.CC_STAT_AREA] / sizes.prod(axis=1)
    # Small printed dots can rasterize as solid squares.
    if fill.min() < 0.6:
        return None
    x, y = centers[1:].T
    vertical = image.height > image.width
    along, across = (y, -x) if vertical else (x, y)
    order = np.argsort(across)
    breaks = np.flatnonzero(np.diff(across[order]) > diameter) + 1
    rows = []
    for row in np.split(order, breaks):
        if len(row) < 3 or np.ptp(across[row]) > diameter / 2:
            return None
        gaps = np.diff(np.sort(along[row]))
        if gaps.min() <= diameter or np.ptp(gaps) > diameter / 2:
            return None
        rows.append(("・" if vertical else "·") * len(row))
    return "\n".join(rows)


class _StopOnRepeatedTail:
    """Stop only sustained short-period repetition in the generated text."""

    def __init__(self, input_length: int, line_count: int = 1) -> None:
        self.input_length = input_length
        self.line_count = max(1, line_count)
        self.repeated: bool | torch.Tensor = False

    def __call__(self, input_ids: torch.Tensor, _scores: object) -> bool | torch.Tensor:
        length = input_ids.shape[-1] - self.input_length
        if length < _REPEATED_TAIL_TOKENS or length % 8:
            return False

        tail = input_ids[:, -_REPEATED_TAIL_TOKENS:]
        # Identical rows in a list can legitimately repeat. A period of p
        # tokens cannot have exceeded the visible rows until length > p * rows.
        period = min(_MAX_REPEAT_PERIOD, (length - 1) // self.line_count)
        windows = tail.unfold(-1, _REPEATED_TAIL_TOKENS - period, 1)
        repeated = (windows[:, -1:] == windows[:, :-1]).all(dim=-1).any(dim=-1)
        self.repeated = repeated
        return repeated


class PaddleOCRVLHandler:
    """Process-local native PaddleOCR-VL handler."""

    def __init__(self) -> None:
        self.model = None
        self.processor = None
        self.device: str | None = None
        self.torch_dtype: torch.dtype | None = None
        self.initialized = False

    def _get_model_path(self) -> str:
        require_local_models(("paddleocr_vl",))
        return model_directory("paddleocr_vl")

    @staticmethod
    def _resolve_device_and_dtype(requested_device: str) -> Tuple[str, torch.dtype]:
        if requested_device == "cuda" and torch.cuda.is_available():
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
            return "cuda", dtype
        if requested_device == "mps" and torch.backends.mps.is_available():
            return "mps", torch.float16
        return "cpu", torch.float32

    def _release_loaded_model(self) -> None:
        loaded_device = self.device
        self.model = None
        self.processor = None
        self.device = None
        self.torch_dtype = None
        self.initialized = False
        if loaded_device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif loaded_device == "mps":
            torch.mps.empty_cache()

    def initialize(self, device: str = "cpu") -> bool:
        if self.initialized:
            return True

        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            model_path = self._get_model_path()
            self.device, self.torch_dtype = self._resolve_device_and_dtype(device)

            self.processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=True,
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=self.torch_dtype,
            )
            self.model = self.model.to(self.device).eval()
            self.initialized = True
            logger.debug(
                "%s 原生模型已加载到 %s，精度=%s",
                constants.PADDLEOCR_VL_VERSION,
                self.device,
                self.torch_dtype,
            )
            user_log(
                "system",
                f"{constants.PADDLEOCR_VL_VERSION} 模型已加载｜"
                f"设备 {self.device.upper()}｜精度 {self.torch_dtype}",
            )
            return True
        except ImportError as error:
            logger.error("PaddleOCR-VL 原生 Transformers 运行时不可用: %s", error)
            user_log(
                "error",
                f"PaddleOCR-VL 运行库不可用｜{inline_log_text(error)}",
            )
            self._release_loaded_model()
            return False
        except Exception as error:
            logger.error("PaddleOCR-VL 初始化失败: %s", error, exc_info=True)
            self._release_loaded_model()
            if is_memory_allocation_error(error):
                raise
            return False

    def _generate_ocr(
        self, image: Image.Image, prompt: str, *, line_count: int, retry: bool = False,
    ) -> str | None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        input_length = inputs["input_ids"].shape[-1]
        stop = _StopOnRepeatedTail(input_length, line_count)
        logits_processors = None
        if retry:
            from transformers import RepetitionPenaltyLogitsProcessor

            logits_processors = [
                RepetitionPenaltyLogitsProcessor(1.15, prompt_ignore_length=input_length)
            ]
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=PADDLEOCR_VL_MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                stopping_criteria=[stop],
                logits_processor=logits_processors,
            )[0, input_length:]

        if bool(stop.repeated):
            return None
        if generated_ids.numel() == PADDLEOCR_VL_MAX_NEW_TOKENS:
            eos = self.model.generation_config.eos_token_id
            eos_ids = (eos,) if isinstance(eos, int) else (eos or ())
            if generated_ids[-1].item() not in eos_ids:
                return None
        return _clean_ocr_text(
            self.processor.decode(
                generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
        )

    def _recognize_single(self, image: Image.Image, prompt: str, line_count: int = 0) -> str:
        try:
            marks = _dot_leader(image)
            if marks is not None:
                return marks
            # Limit glyph scale, not line length. A paragraph or an unmeasured
            # selection may contain small print even in a very large crop.
            short = min(image.size)
            first = image
            if line_count == 1 and short > _MAX_SINGLE_LINE_THICKNESS:
                size = tuple(round(side * _MAX_SINGLE_LINE_THICKNESS / short) for side in image.size)
                first = image.resize(size, Image.Resampling.LANCZOS)
            text = self._generate_ocr(first, prompt, line_count=line_count)
            if text is not None:
                return text

            # Retry once with padding on the original, preserving details lost to resizing.
            pixels = np.asarray(image)
            edges = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
            fill = tuple(np.median(edges, axis=0).astype(np.uint8).tolist())
            border = max(4, round(short * 0.2))
            with ImageOps.expand(image, border=border, fill=fill) as padded:
                text = self._generate_ocr(padded, prompt, line_count=line_count, retry=True)
            if text is None:
                raise RuntimeError("PaddleOCR-VL 识别未正常结束，请调整文字框后重试")
            return text
        except Exception as error:
            logger.error(
                "PaddleOCR-VL 识别失败 (%s, image=%s): %s",
                type(error).__name__,
                image.size,
                error,
            )
            raise

    def recognize_text(
        self,
        image: Image.Image,
        bubble_coords: List[Tuple[int, int, int, int]],
        source_language: str,
        *,
        bubble_angles: list[float] | None = None,
        textlines_per_bubble: list[list[dict]] | None = None,
    ) -> List[str]:
        if not self.initialized or self.model is None:
            raise RuntimeError("PaddleOCR-VL 未初始化")
        if not bubble_coords:
            return []

        prompt = build_paddleocr_vl_prompt(source_language)
        image = as_rgb(image)
        logger.debug(
            "使用 %s 识别 %d 个气泡，源语言=%s",
            constants.PADDLEOCR_VL_VERSION,
            len(bubble_coords),
            PADDLEOCR_VL_LANGUAGE_NAMES[source_language],
        )

        results: List[str] = []
        for index, (x1, y1, x2, y2) in enumerate(bubble_coords):
            if x1 >= x2 or y1 >= y2:
                raise ValueError(f"气泡 {index} 图像区域无效")
            line_count = len(textlines_per_bubble[index]) if textlines_per_bubble else 0
            with crop_ocr_bubble(image, bubble_coords, index, bubble_angles, textlines_per_bubble) as bubble:
                text = self._recognize_single(bubble, prompt, line_count)
            results.append(text)
            logger.debug(
                "气泡 %d/%d %s 识别完成",
                index + 1,
                len(bubble_coords),
                constants.PADDLEOCR_VL_VERSION,
            )
        return results


_paddleocr_vl_handler: PaddleOCRVLHandler | None = None


def get_paddleocr_vl_handler() -> PaddleOCRVLHandler:
    global _paddleocr_vl_handler
    if _paddleocr_vl_handler is None:
        _paddleocr_vl_handler = PaddleOCRVLHandler()
    return _paddleocr_vl_handler


def reset_paddleocr_vl_handler() -> None:
    global _paddleocr_vl_handler
    handler = _paddleocr_vl_handler
    _paddleocr_vl_handler = None
    if handler is not None:
        handler._release_loaded_model()
    logger.debug("PaddleOCR-VL 处理器已重置")
