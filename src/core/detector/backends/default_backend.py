"""
Default (DBNet ResNet34) 后端

只保留模型推理核心逻辑，合并和后处理使用统一架构
"""

import logging
import math
import os
from typing import List, Tuple

import cv2
import numpy as np
import torch
import einops

from ..base import BaseTextDetector
from ..data_types import TextLine
from ..postprocess import TITLE_FRACTION
from src.shared.model_catalog import model_directory
from src.shared.user_logging import user_log

logger = logging.getLogger("DefaultBackend")

# 默认配置
DEFAULT_MODEL_NAME = 'detect-20241225.ckpt'
DEFAULT_DETECT_SIZE = 1536
DEFAULT_TEXT_THRESHOLD = 0.5
DEFAULT_UNCLIP_RATIO = 2.2
TITLE_DETECT_SIZE = 320


def _supplement_titles(lines: list[TextLine], mask: np.ndarray,
                       candidates: list[TextLine], title_mask: np.ndarray) -> list[TextLine]:
    """大字用两种尺度的笔迹互补，只在原行框确有缺口时调整框。"""
    added, confirmed = [], []
    long_side = max(mask.shape)
    for candidate in candidates:
        if candidate.font_size < long_side * TITLE_FRACTION or candidate.confidence < 0.55:
            continue
        area = candidate.area
        overlaps = [candidate.polygon.intersection(line.polygon).area for line in lines]
        # 粗尺度容易把插画、刊名和旁边的小字一起圈住。主尺度应能找到同量级的字。
        if not any(hit > 0 and line.font_size * 2 >= candidate.font_size for hit, line in zip(overlaps, lines)):
            continue
        missing = sum(overlaps) < area * 0.85
        if missing and candidate.font_size < long_side / 10:
            fragments = sum(hit > line.area * 0.6 for hit, line in zip(overlaps, lines))
            if fragments < 2:
                continue
        x, y, w, h = cv2.boundingRect(candidate.pts)
        region = mask[y:y+h, x:x+w]
        inside = np.zeros_like(region)
        cv2.fillConvexPoly(inside, candidate.pts - [x, y], 1)
        if np.count_nonzero((region >= 128) & (inside > 0)) < 0.1 * area:
            continue
        confirmed.append(candidate.pts)
        if missing:
            added.append(candidate)
    if confirmed:
        # 粗尺度的行框也可能截断字。用两次检测共同支持的连通笔迹补齐边缘，
        # 不把低分辨率分割中的其他物体或相邻小字并入标题。
        support = np.zeros_like(mask)
        for points in confirmed:
            cv2.fillConvexPoly(support, points, 1)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(title_mask >= 128))
        area = stats[:, cv2.CC_STAT_AREA]
        covered = np.bincount(labels[support > 0], minlength=count)
        marked = np.bincount(labels[mask >= 128], minlength=count)
        connected = (covered * 2 >= area) & (marked >= area * 0.1)
        connected[0] = False
        np.maximum(mask, title_mask, out=mask, where=connected[labels] | (support > 0))
    if not added:
        return lines
    # 同一个大字可能曾被切成几段，或横跨多个补出的行。
    return [
        line for line in lines
        if sum(title.polygon.intersection(line.polygon).area for title in added) < 0.6 * line.area
    ] + added


class DefaultBackend(BaseTextDetector):
    """
    Default (DBNet ResNet34) 检测后端
    
    输出文本行需要合并 (requires_merge = True)
    """
    
    # 需要文本行合并
    requires_merge: bool = True
    detector_id: str = 'default'
    
    def __init__(self,
                 model_dir: str = None,
                 device: str = 'cuda',
                 detect_size: int = DEFAULT_DETECT_SIZE,
                 text_threshold: float = DEFAULT_TEXT_THRESHOLD,
                 unclip_ratio: float = DEFAULT_UNCLIP_RATIO):
        """
        初始化 Default 检测器
        
        Args:
            model_dir: 模型目录
            device: 设备 ('cuda', 'cpu', 'mps')
            detect_size: 检测尺寸
            text_threshold: 文本阈值
            unclip_ratio: 框扩展比例
        """
        self.model_dir = model_directory("detector_default") if model_dir is None else model_dir
        if isinstance(detect_size, bool) or not isinstance(detect_size, int) or detect_size <= 0:
            raise ValueError("Default 检测尺寸必须是正整数")
        if (
            isinstance(text_threshold, bool)
            or not isinstance(text_threshold, (int, float))
            or not math.isfinite(float(text_threshold))
            or not 0 <= float(text_threshold) <= 1
        ):
            raise ValueError("Default 文本阈值必须是 0 到 1 之间的数字")
        if (
            isinstance(unclip_ratio, bool)
            or not isinstance(unclip_ratio, (int, float))
            or not math.isfinite(float(unclip_ratio))
            or unclip_ratio <= 0
        ):
            raise ValueError("Default 文本框扩展比例必须大于零")
        self.detect_size = detect_size
        self.text_threshold = float(text_threshold)
        self.unclip_ratio = float(unclip_ratio)
        self.seg_rep = None
        
        super().__init__(device=device)
    
    def _load_model(self):
        """加载模型"""
        from src.interfaces.default.DBNet_resnet34 import TextDetection
        from src.interfaces.ctd.utils.db_utils import SegDetectorRepresenter
        
        model_path = os.path.join(self.model_dir, DEFAULT_MODEL_NAME)
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"模型文件未找到: {model_path}\n"
                f"请下载 detect-20241225.ckpt\n"
                f"并放置到 {self.model_dir} 目录"
            )
        
        # 加载模型
        logger.debug(f"加载 Default 模型: {model_path}")
        self.model = TextDetection()
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        if self.device in ('cuda', 'mps'):
            self.model = self.model.to(self.device)
        
        # 初始化后处理器 (复用 CTD 的 SegDetectorRepresenter)
        self.seg_rep = SegDetectorRepresenter(
            thresh=self.text_threshold,
            unclip_ratio=self.unclip_ratio
        )
        
        logger.debug(f"Default 检测器初始化完成 - 设备: {self.device}")
        user_log("system", f"DBNet 文本检测模型已加载｜设备 {self.device.upper()}")
    
    @torch.no_grad()
    def _detect_raw(self, image: np.ndarray) -> Tuple[List[TextLine], np.ndarray]:
        if self.model is None:
            raise RuntimeError("模型未加载")

        lines, mask = self._detect_scale(image, self.detect_size)
        # 只在已出现大字的图上补查。缩到普通对白的尺度，用反色找漏掉的彩色、反白标题。
        long_side = max(image.shape[:2])
        if min(long_side, self.detect_size) > TITLE_DETECT_SIZE and any(
            line.font_size >= long_side * TITLE_FRACTION for line in lines
        ):
            titles, title_mask = self._detect_scale(image, TITLE_DETECT_SIZE, invert=True)
            lines = _supplement_titles(lines, mask, titles, title_mask)
        return lines, mask

    def _detect_scale(self, image: np.ndarray, size: int, *, invert: bool = False):
        from src.interfaces.default.imgproc import resize_aspect_ratio

        im_h, im_w = image.shape[:2]
        resized, ratio, pad_w, pad_h = resize_aspect_ratio(image, size)
        # 在网络输入分辨率去噪，避免对高分辨率原图做大核双边滤波。
        img_resized = 255 - resized if invert else cv2.bilateralFilter(resized, 9, 60, 60)
        img_resized_h, img_resized_w = img_resized.shape[:2]
        ratio_h = ratio_w = 1 / ratio

        # 转换为 tensor: (H, W, C) -> (1, C, H, W), 归一化到 [-1, 1]
        batch = einops.rearrange(
            img_resized.astype(np.float32) / 127.5 - 1.0,
            'h w c -> 1 c h w'
        )
        batch = torch.from_numpy(batch).to(self.device)
        
        # 模型推理
        db, mask = self.model(batch)
        db = db.sigmoid().cpu().numpy()
        mask = mask.cpu().numpy()
        
        # 后处理 - 使用 SegDetectorRepresenter 提取文本框
        # 注意: CTD 版本的 SegDetectorRepresenter 需要显式传入 height/width 参数
        mask_squeezed = mask[0, 0, :, :]
        boxes, scores = self.seg_rep(
            db,
            height=img_resized_h,
            width=img_resized_w
        )
        boxes, scores = boxes[0], scores[0]
        
        # 过滤无效框并调整坐标
        textlines = []
        if boxes.size > 0:
            # 历史 Default 流程只过滤全零框，不按置信度做二次筛选。
            idx = boxes.reshape(boxes.shape[0], -1).sum(axis=1) > 0
            polys = boxes[idx].astype(np.float64)
            valid_scores = scores[idx]
            
            # 调整坐标到原图尺寸
            polys *= (ratio_w, ratio_h)
            polys = np.clip(polys, (0, 0), (im_w, im_h)).astype(np.int32)
            
            # 转换为 TextLine 对象
            for pts, score in zip(polys, valid_scores):
                if pts.shape[0] == 4:
                    textline = TextLine(pts=pts, confidence=float(score))
                    if textline.area > 16:
                        textlines.append(textline)
        
        # 处理掩码 - 缩放到原图尺寸
        # mask 输出是 1/2 分辨率（从 up4 输出，经过 upconv7 上采样后是 H/2）
        # 不需要额外放大，直接移除 padding
        
        # 移除填充区域 (pad 值需要除以 2，因为 mask 是在 1/2 分辨率上)
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        
        mask_cropped = mask_squeezed
        if pad_h_half > 0:
            mask_cropped = mask_cropped[:-pad_h_half, :]
        if pad_w_half > 0:
            mask_cropped = mask_cropped[:, :-pad_w_half]
        
        # 缩放到原图尺寸
        raw_mask = cv2.resize(mask_cropped, (im_w, im_h), interpolation=cv2.INTER_LINEAR)
        raw_mask = np.clip(raw_mask * 255, 0, 255).astype(np.uint8)
        
        logger.debug(f"Default 检测到 {len(textlines)} 个文本行")
        return textlines, raw_mask
