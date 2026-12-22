"""
48px OCR 接口 - 与 MangaOCR/PaddleOCR 并列

提供标准的 OCR 识别接口

关键点：48px OCR 需要使用原始文本行（TextLine）进行识别，而不是合并后的大框。
这是因为 48px 模型是针对单行文本训练的，输入需要是经过透视变换的单行图像。

工作流程：
1. 文本检测器输出原始 TextLine（单行/单列框）
2. 合并算法将 TextLine 合并为 TextBlock（大框）
3. 48px OCR 对每个 TextBlock 内的 TextLine 分别识别
4. 将识别结果拼接成 TextBlock 的完整文本
"""

import math

import torch
import numpy as np
from threading import Lock
from typing import List, Tuple, Dict, Optional, NamedTuple
from PIL import Image
import logging
import os
import cv2

from src.shared.model_catalog import model_directory
from src.shared import constants
from src.shared.image_helpers import image_to_rgb_array
from src.shared.memory_errors import is_memory_allocation_error
from src.shared.user_logging import user_log
from src.core.ocr_types import OcrResult, OcrTextlineResult, create_ocr_result, create_ocr_textline_result

logger = logging.getLogger("Model48pxOCR")

_model_48px_instance = None
_model_48px_load_lock = Lock()
DEFAULT_BATCH_CHUNK_SIZE = 16
MIN_LINE_PROBABILITY = 0.2


class ColorExtractionResult(NamedTuple):
    """颜色提取结果"""
    fg_color: Optional[Tuple[int, int, int]]  # 前景色 RGB (0-255)
    bg_color: Optional[Tuple[int, int, int]]  # 背景色 RGB (0-255)
    confidence: float  # 置信度 0-1


def get_transformed_region(image: np.ndarray, pts: np.ndarray, direction: str, target_height: int = 48) -> np.ndarray:
    """
    获取变换后的文本行区域，并缩放到目标高度
    
    实现逻辑:
    1. 计算文本行的宽高比
    2. 从原图按四角坐标做透视变换
    3. 如果是竖排，旋转90度
    
    Args:
        image: 输入图像 (RGB)
        pts: 四边形顶点 shape (4, 2)，顺序: 左上、右上、右下、左下
        direction: 文本方向 'h' (水平) 或 'v' (垂直)
        target_height: 目标高度
    
    Returns:
        变换并缩放后的图像
    """
    src_pts = np.asarray(pts, dtype=np.float32)
    if src_pts.shape != (4, 2):
        raise ValueError("文本行几何无效")
    x1, y1 = src_pts.min(axis=0)
    x2, y2 = src_pts.max(axis=0)
    if min(image.shape[1], x2) <= max(0, x1) or min(image.shape[0], y2) <= max(0, y1):
        raise ValueError("文本行裁剪区域无效")
    
    # 计算中点和向量
    middle_pnt = (src_pts[[1, 2, 3, 0]] + src_pts) / 2
    vec_v = middle_pnt[2] - middle_pnt[0]  # 垂直向量
    vec_h = middle_pnt[1] - middle_pnt[3]  # 水平向量
    norm_v = np.linalg.norm(vec_v)
    norm_h = np.linalg.norm(vec_h)
    
    if norm_v <= 0 or norm_h <= 0:
        raise ValueError("文本行多边形面积无效")
    
    ratio = norm_v / norm_h
    
    if direction == 'h':
        w, h = max(1, round(target_height / ratio)), target_height
    else:
        w, h = target_height, max(1, round(target_height * ratio))

    # 直接从原图取样，避免先裁矩形丢掉最右一列和最下一行，插值时产生黑边。
    dst_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    transform = cv2.getPerspectiveTransform(src_pts, dst_pts)
    region = cv2.warpPerspective(image, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return region if direction == 'h' else cv2.rotate(region, cv2.ROTATE_90_COUNTERCLOCKWISE)


class Model48pxOCR:
    """48px OCR - 使用原始文本行进行识别"""
    
    def __init__(self):
        self.model = None
        self.device = 'cpu'
        self.dictionary = []
        self.initialized = False
        
    def initialize(self, device='cpu') -> bool:
        """加载模型"""
        with _model_48px_load_lock:
            return self._initialize(device)

    def _initialize(self, device: str) -> bool:
        if self.initialized:
            if self.model is not None and self.device != device:
                try:
                    self.model.to(device)
                    self.device = device
                    logger.debug(f"48px OCR 已切换到设备: {device}")
                    user_log("system", f"48px OCR 模型已切换｜设备 {device.upper()}")
                except Exception as e:
                    logger.error(f"48px OCR 切换设备失败: {e}", exc_info=True)
                    if is_memory_allocation_error(e):
                        raise
                    return False
            return True
            
        try:
            # 检查模型文件
            model_dir = model_directory("ocr_48px")
            ckpt_path = os.path.join(model_dir, constants.MODEL_48PX_CHECKPOINT)
            dict_path = os.path.join(model_dir, constants.MODEL_48PX_DICT)
            
            if not os.path.exists(ckpt_path) or not os.path.exists(dict_path):
                logger.error(
                    "48px OCR 模型文件不存在，请在设置 → 更多 → 模型管理中安装 48px OCR"
                )
                return False
            
            # 加载字典
            with open(dict_path, 'r', encoding='utf-8') as f:
                self.dictionary = [line.strip() for line in f.readlines()]
            
            # 导入并初始化模型
            from .core import OCR
            self.model = OCR(self.dictionary, 768)
            
            # 加载权重
            state_dict = torch.load(ckpt_path, map_location=device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            
            # 设置设备
            self.device = device
            if device in ('cuda', 'mps'):
                self.model = self.model.to(device)
            
            self.initialized = True
            logger.debug(f"48px OCR 已加载 (设备: {device})")
            user_log("system", f"48px OCR 模型已加载｜设备 {device.upper()}")
            return True
            
        except Exception as e:
            logger.error(f"48px OCR 初始化失败: {e}", exc_info=True)
            if is_memory_allocation_error(e):
                raise
            return False

    def _infer_regions_with_color(
        self,
        regions: List[np.ndarray],
        *,
        max_chunk_size: int = DEFAULT_BATCH_CHUNK_SIZE,
        estimate_background: bool = False,
    ) -> List[Tuple[str, Optional[Tuple[int, int, int]], Optional[Tuple[int, int, int]], float]]:
        """按行宽分批推理，按输入顺序返回文字、前景色、背景色和置信度。"""
        if max_chunk_size <= 0:
            raise ValueError("48px OCR 批大小必须大于零")

        lines = [self._prepare_region_for_batch(region) for region in regions]
        order = sorted(range(len(lines)), key=lambda i: lines[i].shape[1])
        results = [("", None, None, 0.0)] * len(lines)
        for start in range(0, len(order), max_chunk_size):
            indices = order[start:start + max_chunk_size]
            widths = [lines[i].shape[1] for i in indices]
            # 复用取色的右侧留白。经过两次 2 倍下采样，最长行也能保留一个空位。
            padded = widths[-1] + 7
            batch = np.zeros((len(indices), 48, padded, 3), dtype=np.uint8)
            for row, index in enumerate(indices):
                batch[row, :, :widths[row]] = lines[index]

            tensor = (torch.from_numpy(batch).float() - 127.5) / 127.5
            tensor = tensor.permute(0, 3, 1, 2).to(self.device)
            if tensor.is_cuda:
                # 变宽行图的 channels-last 深度卷积会按线程和形状重复占用大量主存。
                tensor = tensor.contiguous()
            with torch.no_grad():
                preds = self.model.infer_beam_batch_tensor(
                    tensor, widths, beams_k=5, max_seq_length=255
                )
            if len(preds) != len(indices):
                raise RuntimeError("48px OCR 模型结果数量不匹配")

            for index, pred in zip(indices, preds):
                if pred is None or len(pred) < 6:
                    raise RuntimeError("48px OCR 模型返回了无效结果")
                chars, prob, fg, bg, has_fg, has_bg = pred
                prob = float(prob)
                if not 0 <= prob <= 1:
                    raise RuntimeError("48px OCR 模型置信度超出范围")
                text, ink, paper = self._decode_with_colors(chars, fg, bg, has_fg, has_bg)
                if prob < MIN_LINE_PROBABILITY:
                    # 整行概率是逐字概率的乘积。单字、双字保留原门槛；
                    # 较长的行按文字长度部分归一化，不因空白或一串标点放宽。
                    length = sum(ch.isalnum() for ch in text)
                    if prob < MIN_LINE_PROBABILITY ** math.sqrt(length / 2):
                        results[index] = ("", None, None, prob)
                        continue
                if estimate_background and paper is None and ink is not None:
                    # 行图已转为横向，沿长边采样尽量避开笔画。
                    edges = lines[index][[0, -1]].reshape(-1, 3)
                    paper = tuple(int(c) for c in np.median(edges, axis=0))
                results[index] = (text, ink, paper, prob)
            del tensor, batch, preds
        return results

    def recognize_text(
        self, 
        image: Image.Image, 
        bubble_coords: List[Tuple[int, int, int, int]],
        textlines_per_bubble: Optional[List[List[Dict]]] = None,
    ) -> List[str]:
        """
        识别文本
        
        Args:
            image: PIL Image
            bubble_coords: 合并后的大框坐标 [(x1, y1, x2, y2), ...]
            textlines_per_bubble: 每个大框对应的原始文本行列表
                每个元素是一个列表，包含该大框内所有文本行的信息:
                [{'polygon': [[x,y], ...], 'direction': 'h'/'v', 'angle': float}, ...]
                如果为 None，则退化为简单的大框裁剪识别
            
        Returns:
            ['text1', 'text2', ...] - 每个大框的识别结果
        """
        return [
            result.text
            for result in self.recognize_text_with_details(
                image,
                bubble_coords,
                textlines_per_bubble,
            )
        ]

    def _infer_bubble_lines(
        self, image, bubble_coords, textlines_per_bubble, *,
        max_chunk_size=DEFAULT_BATCH_CHUNK_SIZE, estimate_background=False,
    ):
        """文字和取色共用行裁剪与分批，缺少行的气泡用整框作为一行。"""
        if not self.initialized or self.model is None:
            raise RuntimeError("48px OCR 未初始化")
        if not bubble_coords:
            return
        if textlines_per_bubble is not None and len(textlines_per_bubble) != len(bubble_coords):
            raise ValueError("48px OCR 文本行分组数量与气泡数量不匹配")

        pixels = image_to_rgb_array(image)
        regions = []
        ends = []
        for i, (x1, y1, x2, y2) in enumerate(bubble_coords):
            lines = textlines_per_bubble[i] if textlines_per_bubble is not None else None
            if lines:
                regions.extend(get_transformed_region(pixels, line["polygon"], line["direction"]) for line in lines)
            else:
                regions.append(pixels[y1:y2, x1:x2])
            ends.append(len(regions))

        predictions = self._infer_regions_with_color(
            regions, max_chunk_size=max_chunk_size, estimate_background=estimate_background,
        )
        start = 0
        for end in ends:
            yield predictions[start:end]
            start = end

    def recognize_text_with_details(
        self,
        image: Image.Image,
        bubble_coords: List[Tuple[int, int, int, int]],
        textlines_per_bubble: Optional[List[List[Dict]]] = None,
        primary_engine: str = constants.OCR_ENGINE_48PX,
        fallback_used: bool = False,
    ) -> List[OcrResult]:
        return [
            create_ocr_result(
                " ".join(text for text, _, _, _ in lines if text),
                constants.OCR_ENGINE_48PX,
                confidence=sum(prob for _, _, _, prob in lines) / len(lines),
                confidence_supported=True,
                primary_engine=primary_engine,
                fallback_used=fallback_used,
            )
            for lines in self._infer_bubble_lines(image, bubble_coords, textlines_per_bubble)
        ]

    def recognize_textlines_with_details(
        self,
        image: Image.Image,
        textlines: List[Dict],
        primary_engine: str = constants.OCR_ENGINE_48PX,
        fallback_used: bool = False,
    ) -> List[OcrTextlineResult]:
        if not self.initialized or self.model is None:
            raise RuntimeError("48px OCR 未初始化")

        if not textlines:
            return []

        pixels = image_to_rgb_array(image)
        regions = [get_transformed_region(pixels, line["polygon"], line["direction"]) for line in textlines]
        predictions = self._infer_regions_with_color(regions)
        return [
            create_ocr_textline_result(
                text,
                constants.OCR_ENGINE_48PX,
                confidence=prob,
                confidence_supported=True,
                primary_engine=primary_engine,
                fallback_used=fallback_used,
                polygon=[list(map(int, point)) for point in line["polygon"]],
                direction=line["direction"],
                fg_color=fg,
                bg_color=bg,
            )
            for line, (text, fg, bg, prob) in zip(textlines, predictions, strict=True)
        ]

    def _decode_with_colors(
        self,
        char_indices: torch.Tensor,
        fg_pred: torch.Tensor,
        bg_pred: torch.Tensor,
        fg_ind_pred: torch.Tensor,
        bg_ind_pred: torch.Tensor
    ) -> Tuple[str, Optional[Tuple[int, int, int]], Optional[Tuple[int, int, int]]]:
        """按序列一次读取各项预测，避免逐字逐通道同步显卡。"""
        text = []
        positions = []
        for i, index in enumerate(char_indices.tolist()):
            if index >= len(self.dictionary):
                continue
            char = self.dictionary[index]
            if char == '</S>':
                break
            if char == '<S>':
                continue
            if char == '<SP>':
                text.append(' ')
            else:
                text.append(char)
                positions.append(i)

        def color(values, indicators):
            rgb = values[:len(char_indices)].tolist()
            present = indicators[:len(char_indices)].tolist()
            return self._average_colors([
                tuple(c * 255 for c in rgb[i]) for i in positions
                if present[i][1] > present[i][0]
            ])

        return ''.join(text), color(fg_pred, fg_ind_pred), color(bg_pred, bg_ind_pred)

    def extract_colors_for_bubbles(
        self,
        image: Image.Image,
        bubble_coords: List[Tuple[int, int, int, int]],
        textlines_per_bubble: Optional[List[List[Dict]]] = None,
        max_chunk_size: int = DEFAULT_BATCH_CHUNK_SIZE,
    ) -> List[ColorExtractionResult]:
        """按气泡汇总有效行的颜色。"""
        results = []
        for lines in self._infer_bubble_lines(
            image, bubble_coords, textlines_per_bubble,
            max_chunk_size=max_chunk_size, estimate_background=True,
        ):
            inks = [fg for _, fg, _, _ in lines if fg is not None]
            papers = [bg for _, _, bg, _ in lines if bg is not None]
            probs = [p for _, fg, bg, p in lines if fg is not None or bg is not None]
            results.append(ColorExtractionResult(
                self._average_colors(inks), self._average_colors(papers),
                sum(probs) / len(probs) if probs else 0.0,
            ))
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        return results

    def _prepare_region_for_batch(self, region: np.ndarray) -> np.ndarray:
        """准备区域图像用于批量处理（缩放到48px高度）"""
        if region is None or region.shape[0] == 0 or region.shape[1] == 0:
            raise ValueError("48px OCR 区域图像无效")
        h, w = region.shape[:2]
        if h == 48:
            return region
        new_w = max(int(w * (48 / h)), 1)
        return cv2.resize(region, (new_w, 48), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _average_colors(colors: List[Tuple[float, float, float]]) -> Optional[Tuple[int, int, int]]:
        if not colors:
            return None
        return tuple(min(255, max(0, int(sum(channel) / len(colors)))) for channel in zip(*colors))


def get_48px_ocr_handler() -> Model48pxOCR:
    """获取单例"""
    global _model_48px_instance
    with _model_48px_load_lock:
        if _model_48px_instance is None:
            _model_48px_instance = Model48pxOCR()
        return _model_48px_instance


def reset_48px_ocr_handler():
    """卸载 48px OCR 单例，使下一次识别按需重新加载。"""
    global _model_48px_instance
    handler = _model_48px_instance
    _model_48px_instance = None
    if handler is not None:
        model = getattr(handler, "model", None)
        if model is not None and hasattr(model, "to"):
            try:
                model.to("cpu")
            except Exception as error:
                if is_memory_allocation_error(error):
                    raise
                logger.debug("48px OCR 模型迁移到 CPU 失败", exc_info=True)
        handler.model = None
        handler.initialized = False
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.debug("48px OCR 实例已重置")
