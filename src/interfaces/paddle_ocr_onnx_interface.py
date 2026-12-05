"""PP-OCRv6 ONNX integration backed by RapidOCR 3.x.

Uses the locally installed official PP-OCRv6 ``medium`` detection and
recognition models. PaddlePaddle itself is not required at runtime.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock
import time
from numbers import Real
from typing import List, Tuple

import numpy as np
from PIL import Image

from src.core.ocr_types import OcrResult, create_ocr_result
from src.shared import constants
from src.shared.image_helpers import image_to_rgb_array
from src.shared.memory_errors import is_memory_allocation_error
from src.shared.model_catalog import model_directory
from src.shared.user_logging import inline_log_text, user_log

logger = logging.getLogger("PaddleOCR_ONNX")
_paddle_ocr_load_lock = Lock()


class PaddleOCRHandlerONNX:
    """Bubble-level PP-OCRv6 Medium handler using ONNX Runtime."""

    MODEL_VERSION = constants.PADDLE_OCR_VERSION
    MODEL_TIER = constants.PADDLE_OCR_MODEL_TIER
    CUDA_EXECUTION_PROVIDER = "CUDAExecutionProvider"

    def __init__(self) -> None:
        self.model_base_dir = model_directory("paddle_ocr")
        self.text_detector = None
        self.text_recognizer = None
        self._global_config = None
        self.initialized = False
        self._detection_lock = Lock()

    def _get_model_paths(self) -> Tuple[str, str, str]:
        return (
            os.path.join(self.model_base_dir, "det.onnx"),
            os.path.join(self.model_base_dir, "rec.onnx"),
            os.path.join(self.model_base_dir, "ppocrv6_dict.txt"),
        )

    @staticmethod
    def _check_models_exist(
        det_path: str,
        rec_path: str,
        dict_path: str,
    ) -> Tuple[bool, List[str]]:
        missing: List[str] = []
        if not os.path.isfile(det_path):
            missing.append(f"检测模型: {det_path}")
        if not os.path.isfile(rec_path):
            missing.append(f"识别模型: {rec_path}")
        if not os.path.isfile(dict_path):
            missing.append(f"识别字典: {dict_path}")
        return not missing, missing

    @classmethod
    def _cuda_execution_provider_available(cls) -> bool:
        import onnxruntime as ort

        if cls.CUDA_EXECUTION_PROVIDER not in ort.get_available_providers():
            return False

        import torch

        if not torch.cuda.is_available():
            return False

        preload_dlls = getattr(ort, "preload_dlls", None)
        if callable(preload_dlls):
            try:
                preload_dlls()
            except Exception as error:
                if is_memory_allocation_error(error):
                    raise
                logger.debug("CUDA 运行库预加载失败，PP-OCRv6 将使用 CPU: %s", error)
                user_log(
                    "warning",
                    "PP-OCRv6 无法加载 CUDA 运行库，已切换到 CPU｜"
                    f"{inline_log_text(error)}",
                )
                return False
        return True

    def initialize(self) -> bool:
        with _paddle_ocr_load_lock:
            return self._initialize()

    def _initialize(self) -> bool:
        try:
            if (
                self.initialized
                and self.text_detector is not None
                and self.text_recognizer is not None
            ):
                return True

            self.model_base_dir = model_directory("paddle_ocr")
            det_path, rec_path, dict_path = self._get_model_paths()

            exists, missing = self._check_models_exist(
                det_path,
                rec_path,
                dict_path,
            )
            if not exists:
                for item in missing:
                    logger.error("缺少 %s", item)
                logger.error(
                    "请在设置 → 更多 → 模型管理中安装 PP-OCRv6，下载目录: %s",
                    self.model_base_dir,
                )
                user_log(
                    "error",
                    "PP-OCRv6 模型文件不完整",
                    details=missing,
                )
                return False

            from rapidocr import (
                EngineType,
                LangDet,
                LangRec,
                ModelType,
                OCRVersion,
            )
            import rapidocr
            from rapidocr.ch_ppocr_det import TextDetector
            from rapidocr.ch_ppocr_rec import TextRecognizer
            from rapidocr.utils.parse_parameters import ParseParams

            use_cuda = self._cuda_execution_provider_available()

            logger.debug(
                "初始化 %s %s ONNX 模型 (%s)",
                self.MODEL_VERSION,
                self.MODEL_TIER,
                "CUDA" if use_cuda else "CPU",
            )
            params = {
                "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "EngineConfig.onnxruntime.use_cuda": use_cuda,
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MEDIUM,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_path": det_path,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec.CH,
                "Rec.model_type": ModelType.MEDIUM,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_path": rec_path,
                "Rec.rec_keys_path": dict_path,
            }
            cfg = ParseParams.update_batch(
                ParseParams.load(Path(rapidocr.__file__).with_name("config.yaml")), params,
            )
            for section in (cfg.Det, cfg.Rec):
                section.engine_cfg = cfg.EngineConfig[section.engine_type.value]
                section.model_root_dir = self.model_base_dir
            cfg.Rec.font_path = cfg.Global.font_path
            # The project handles line crops itself. Load only the SDK's two
            # required components; RapidOCR's full pipeline also loads CLS even
            # when classification is disabled, which can silently download it.
            detector = TextDetector(cfg.Det)
            recognizer = TextRecognizer(cfg.Rec)
            self.text_detector, self.text_recognizer = detector, recognizer
            self._global_config = cfg.Global
            self.initialized = True
            logger.debug(
                "%s %s 已初始化（%s）",
                self.MODEL_VERSION,
                self.MODEL_TIER,
                "CUDA" if use_cuda else "CPU",
            )
            user_log(
                "system",
                f"PP-OCRv6 {self.MODEL_TIER} 模型已加载｜"
                f"设备 {'GPU' if use_cuda else 'CPU'}",
            )
            return True
        except ImportError as error:
            logger.error("rapidocr 3.x 或 onnxruntime 未安装: %s", error)
            logger.error("请安装 requirements-cpu.txt 或 requirements-gpu.txt 中的依赖")
            user_log(
                "error",
                f"PP-OCRv6 运行库未安装｜{inline_log_text(error)}",
            )
            return False
        except Exception as error:
            logger.error("Paddle OCR 初始化失败: %s", error, exc_info=True)
            self.text_detector = None
            self.text_recognizer = None
            self._global_config = None
            self.initialized = False
            if is_memory_allocation_error(error):
                raise
            return False

    def _prepare_image(self, image: np.ndarray, *, detection: bool = False):
        """Keep the SDK's resizing, padding and coordinate mapping unchanged."""
        from rapidocr.utils.process_img import (
            apply_vertical_padding,
            resize_image_within_bounds,
        )

        cfg = self._global_config
        operations = {"preprocess": {"ratio_h": 1.0, "ratio_w": 1.0}}
        if cfg.use_preprocess_img:
            image, ratio_h, ratio_w = resize_image_within_bounds(
                image, cfg.min_side_len, cfg.max_side_len,
            )
            operations["preprocess"] = {"ratio_h": ratio_h, "ratio_w": ratio_w}
        if detection and cfg.use_vertical_padding:
            image, operations = apply_vertical_padding(
                image, operations, cfg.width_height_ratio, cfg.min_height,
            )
        else:
            operations["padding_1"] = {"top": 0, "left": 0}
        return image, operations

    def recognize_text(
        self,
        image: Image.Image,
        bubble_coords: List[Tuple[int, int, int, int]],
        textlines_per_bubble: List[List[dict]],
    ) -> List[str]:
        return [
            result.text
            for result in self.recognize_text_with_details(
                image,
                bubble_coords,
                textlines_per_bubble,
            )
        ]

    @staticmethod
    def _extract_output_lines(output: object) -> Tuple[List[str], List[float]]:
        """Normalize RapidOCR 3.x output and reject malformed partial data."""

        texts_raw = getattr(output, "txts", None)
        scores_raw = getattr(output, "scores", None)
        if texts_raw is None:
            return [], []
        if scores_raw is None:
            raise RuntimeError("RapidOCR 返回文本但缺少置信度")

        texts = list(texts_raw)
        scores = list(scores_raw)
        if len(texts) != len(scores):
            raise RuntimeError("RapidOCR 文本行与置信度数量不一致")

        normalized_texts: List[str] = []
        normalized_scores: List[float] = []
        for text, score in zip(texts, scores):
            if not isinstance(text, str):
                raise RuntimeError("RapidOCR 文本必须是字符串")
            if isinstance(score, bool) or not isinstance(score, Real):
                raise RuntimeError("RapidOCR 置信度必须是数字")
            normalized_texts.append(text)
            normalized_scores.append(float(score))
        return normalized_texts, normalized_scores

    def detect_textlines(self, image: Image.Image) -> List[dict]:
        """Detect ordered text lines inside one bubble crop.

        Returned polygons use coordinates local to ``image``.  The shared OCR
        dispatcher is responsible for translating them back to source-image
        coordinates before recognition.
        """

        if not self.initialized or self.text_detector is None:
            raise RuntimeError("Paddle OCR 未初始化")
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise ValueError("Paddle OCR 文本行检测图像无效")

        try:
            rgb = image_to_rgb_array(image)
            image_bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            prepared, operations = self._prepare_image(image_bgr, detection=True)
            # RapidOCR stores preprocessing state on its shared detector.
            with self._detection_lock:
                output = self.text_detector(prepared)
        except Exception as error:
            logger.error("Paddle OCR 文本行检测失败: %s", error, exc_info=True)
            raise

        boxes_raw = getattr(output, "boxes", None)
        if boxes_raw is None:
            return []
        try:
            boxes = np.asarray(boxes_raw, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise RuntimeError("RapidOCR 检测框必须由数字坐标组成") from error
        if boxes.size == 0:
            return []
        if boxes.ndim != 3 or boxes.shape[1:] != (4, 2) or not np.isfinite(boxes).all():
            raise RuntimeError("RapidOCR 检测框必须包含四个有效坐标点")

        from rapidocr.utils.process_img import map_boxes_to_original
        boxes = map_boxes_to_original(boxes, operations, image.height, image.width)

        scores_raw = getattr(output, "scores", None)
        if scores_raw is None:
            scores: List[float] = [0.0] * len(boxes)
        else:
            scores = list(scores_raw)
            if len(scores) != len(boxes):
                raise RuntimeError("RapidOCR 检测框与置信度数量不一致")

        textlines: List[dict] = []
        for index, (box, score) in enumerate(zip(boxes, scores)):
            if isinstance(score, bool) or not isinstance(score, Real):
                raise RuntimeError(f"RapidOCR 检测框 {index} 的置信度必须是数字")
            confidence = float(score)
            if not np.isfinite(confidence):
                raise RuntimeError(f"RapidOCR 检测框 {index} 的置信度必须是有限数字")

            points = np.asarray(box, dtype=np.float32).copy()
            points[:, 0] = np.clip(points[:, 0], 0, image.width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, image.height - 1)
            horizontal_length = float(
                (
                    np.linalg.norm(points[1] - points[0])
                    + np.linalg.norm(points[2] - points[3])
                )
                / 2
            )
            vertical_length = float(
                (
                    np.linalg.norm(points[3] - points[0])
                    + np.linalg.norm(points[2] - points[1])
                )
                / 2
            )
            polygon = np.rint(points).astype(np.int64)
            area = abs(
                float(
                    np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
                    - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
                )
                / 2
            )
            if horizontal_length <= 0 or vertical_length <= 0 or area <= 0:
                logger.warning("忽略无有效面积的 Paddle OCR 检测框: index=%d", index)
                continue

            textlines.append(
                {
                    "polygon": polygon.tolist(),
                    "direction": "v" if vertical_length > horizontal_length else "h",
                    "confidence": min(max(confidence, 0.0), 1.0),
                }
            )

        if not textlines:
            return []

        vertical_count = sum(line["direction"] == "v" for line in textlines)
        vertical_layout = (
            vertical_count > len(textlines) - vertical_count
            or (
                vertical_count == len(textlines) - vertical_count
                and image.height > image.width
            )
        )
        if vertical_layout:
            # Japanese vertical text reads from right to left.  Stable sorting
            # preserves RapidOCR's top-to-bottom order inside one column.
            textlines.sort(
                key=lambda line: -sum(point[0] for point in line["polygon"]) / 4
            )
        else:
            # Stable sorting preserves RapidOCR's left-to-right order inside
            # one horizontal row.
            textlines.sort(
                key=lambda line: sum(point[1] for point in line["polygon"]) / 4
            )
        return textlines

    @staticmethod
    def _expand_textline_polygon(
        polygon: object,
        *,
        image_width: int,
        image_height: int,
    ) -> np.ndarray:
        """Add one source pixel around an ordered text-line quadrilateral."""

        try:
            points = np.asarray(polygon, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError("文本行多边形必须由数字坐标组成") from error
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("文本行多边形必须包含四个有效坐标点")

        horizontal = (points[1] - points[0] + points[2] - points[3]) / 2
        vertical = (points[3] - points[0] + points[2] - points[1]) / 2
        horizontal_length = float(np.linalg.norm(horizontal))
        vertical_length = float(np.linalg.norm(vertical))
        if horizontal_length <= 0 or vertical_length <= 0:
            raise ValueError("文本行多边形面积无效")

        horizontal /= horizontal_length
        vertical /= vertical_length
        points = points + np.stack(
            (
                -horizontal - vertical,
                horizontal - vertical,
                horizontal + vertical,
                -horizontal + vertical,
            )
        )
        points[:, 0] = np.clip(points[:, 0], 0, image_width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, image_height - 1)
        return np.ascontiguousarray(points, dtype=np.float32)

    def recognize_text_with_details(
        self,
        image: Image.Image,
        bubble_coords: List[Tuple[int, int, int, int]],
        textlines_per_bubble: List[List[dict]],
        primary_engine: str = "paddle_ocr",
        fallback_used: bool = False,
    ) -> List[OcrResult]:
        if not self.initialized or self.text_recognizer is None:
            raise RuntimeError("Paddle OCR 未初始化")
        if not bubble_coords:
            return []
        if not isinstance(textlines_per_bubble, list):
            raise ValueError("Paddle OCR 文本行必须是数组")
        if len(textlines_per_bubble) != len(bubble_coords):
            raise ValueError("Paddle OCR 文本行分组数量与气泡数量不匹配")

        try:
            from rapidocr.utils.process_img import get_rotate_crop_image

            rgb = image_to_rgb_array(image)
            # RapidOCR treats a three-channel numpy array as BGR.  Convert
            # explicitly so coloured pages are not inferred with swapped
            # red/blue channels.
            image_bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        except Exception as error:
            logger.error("图像转换失败: %s", error, exc_info=True)
            raise

        recognized_results: List[OcrResult] = []
        image_height, image_width = image_bgr.shape[:2]
        for index, textlines in enumerate(textlines_per_bubble):
            try:
                if not isinstance(textlines, list) or not textlines:
                    raise ValueError(f"气泡 {index} 缺少当前文本行")

                started = time.perf_counter()
                texts: List[str] = []
                scores: List[float] = []
                for line_index, textline in enumerate(textlines):
                    if not isinstance(textline, dict):
                        raise ValueError(
                            f"气泡 {index} 的文本行 {line_index} 必须是对象"
                        )
                    points = self._expand_textline_polygon(
                        textline.get("polygon"),
                        image_width=image_width,
                        image_height=image_height,
                    )
                    line_image = np.ascontiguousarray(
                        get_rotate_crop_image(image_bgr, points)
                    )
                    if line_image.size == 0:
                        raise ValueError(
                            f"气泡 {index} 的文本行 {line_index} 图像区域无效"
                        )
                    from rapidocr.ch_ppocr_rec import TextRecInput
                    prepared, _ = self._prepare_image(line_image)
                    output = self.text_recognizer(
                        TextRecInput(img=[prepared], return_word_box=False),
                    )
                    line_texts, line_scores = self._extract_output_lines(output)
                    texts.extend(line_texts)
                    scores.extend(line_scores)
                elapsed = time.perf_counter() - started

                text = " ".join(texts)
                confidence = float(np.mean(scores)) if scores else 0.0
                recognized_results.append(
                    create_ocr_result(
                        text,
                        "paddle_ocr",
                        confidence=confidence,
                        confidence_supported=True,
                        primary_engine=primary_engine,
                        fallback_used=fallback_used,
                    )
                )
                logger.debug(
                    "气泡 %d/%d OCR 完成，文本行=%d，耗时=%.2fs",
                    index + 1,
                    len(bubble_coords),
                    len(textlines),
                    elapsed,
                )
            except Exception as error:
                logger.error("气泡 %d 识别失败: %s", index, error, exc_info=True)
                raise

        if len(recognized_results) != len(bubble_coords):
            raise RuntimeError("Paddle OCR 结果数量与气泡数量不一致")
        return recognized_results


_paddle_ocr_onnx_handler: PaddleOCRHandlerONNX | None = None


def get_paddle_ocr_handler() -> PaddleOCRHandlerONNX:
    """Return the process-local lazy PP-OCRv6 handler."""

    global _paddle_ocr_onnx_handler
    with _paddle_ocr_load_lock:
        if _paddle_ocr_onnx_handler is None:
            _paddle_ocr_onnx_handler = PaddleOCRHandlerONNX()
        return _paddle_ocr_onnx_handler


def reset_paddle_ocr_handler() -> None:
    """Release RapidOCR/ONNX sessions and reset the lazy singleton."""

    global _paddle_ocr_onnx_handler
    handler = _paddle_ocr_onnx_handler
    _paddle_ocr_onnx_handler = None
    if handler is None:
        return
    handler.text_detector = None
    handler.text_recognizer = None
    handler._global_config = None
    handler.initialized = False
