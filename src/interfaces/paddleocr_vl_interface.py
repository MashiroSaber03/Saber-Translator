"""PaddleOCR-VL bubble OCR using the native Transformers model."""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

from src.shared import constants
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


class _StopOnRepeatedTail:
    """Stop only sustained short-period repetition in the generated text."""

    def __init__(self, input_length: int) -> None:
        self.input_length = input_length
        self.repeated: bool | torch.Tensor = False

    def __call__(self, input_ids: torch.Tensor, _scores: object) -> bool | torch.Tensor:
        length = input_ids.shape[-1] - self.input_length
        if length < _REPEATED_TAIL_TOKENS or length % 8:
            return False

        tail = input_ids[:, -_REPEATED_TAIL_TOKENS:]
        # Compare the suffix with each preceding shift in one tensor operation.
        windows = tail.unfold(-1, _REPEATED_TAIL_TOKENS - _MAX_REPEAT_PERIOD, 1)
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
        self, image: Image.Image, prompt: str, *, retry: bool = False,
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
        stop = _StopOnRepeatedTail(input_length)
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
        return self.processor.decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        ).strip()

    def _recognize_single(self, image: Image.Image, prompt: str) -> str:
        try:
            text = self._generate_ocr(image, prompt)
            if text is not None:
                return text

            # Keep the original glyphs and language. A small background border
            # changes the visual token alignment for the second pass.
            pixels = np.asarray(image)
            edges = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
            fill = tuple(np.median(edges, axis=0).astype(np.uint8).tolist())
            border = max(4, round(min(image.size) * 0.1))
            with ImageOps.expand(image, border=border, fill=fill) as padded:
                text = self._generate_ocr(padded, prompt, retry=True)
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
    ) -> List[str]:
        if not self.initialized or self.model is None:
            raise RuntimeError("PaddleOCR-VL 未初始化")
        if not bubble_coords:
            return []

        prompt = build_paddleocr_vl_prompt(source_language)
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
            with image.crop((x1, y1, x2, y2)) as bubble:
                if bubble.mode == "RGB":
                    text = self._recognize_single(bubble, prompt)
                else:
                    with bubble.convert("RGB") as rgb:
                        text = self._recognize_single(rgb, prompt)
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
