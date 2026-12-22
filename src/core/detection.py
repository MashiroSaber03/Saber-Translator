"""
文本检测核心模块 (重构版)

使用统一检测器框架。
"""

import logging
import math
from typing import List, Tuple, Dict, Any
from PIL import Image

from src.shared import constants
from src.core.bubble_geometry import rotated_box_polygon
from src.core.detector import DETECTOR_DEFAULT, detect
from src.core.detector.base import as_bgr
from src.core.detector.postprocess import complete_text_regions
from src.core.detector.refinement import apply_saber_yolo_refinement
from src.core.detector.smart_sort import sort_blocks_by_reading_order
from src.utils.image_rearrange import single_image_limit

logger = logging.getLogger("CoreDetection")


def _filter_small_text_blocks(
    blocks,
    image_width: int,
    image_height: int,
    min_text_block_area_percent: float = 0,
    *,
    raw_lines=(),
):
    """按页面面积过滤极小文本框，避免长条漫画按拼接长度线性放大门槛。"""
    if (
        isinstance(min_text_block_area_percent, bool)
        or not isinstance(min_text_block_area_percent, (int, float))
        or not math.isfinite(float(min_text_block_area_percent))
    ):
        raise ValueError("最小文本框面积比例必须是有限数字")
    threshold = float(min_text_block_area_percent)
    if threshold < 0:
        raise ValueError("最小文本框面积比例不能小于零")

    if threshold <= 0 or image_width <= 0 or image_height <= 0:
        return list(blocks)

    short, long = sorted((image_width, image_height))
    unit = short * threshold / 100.0
    tile = constants.LARGE_IMAGE_TARGET_SIZE
    limit = single_image_limit(short, tile)
    if not constants.LARGE_IMAGE_ENABLED or long <= limit:
        return [block for block in blocks if block.area >= unit * long]

    # 短对白按分片判断。补检框的边缘常与原行不同，只要求框内确有主检测行，
    # 防止仅靠辅助框把窗格、衣纹等碎片补回来。
    primary = {line.xyxy for line in raw_lines}

    def confirmed(line):
        return line.confidence >= 0.75 and (
            line.xyxy in primary or any(line.polygon.covers(raw.polygon.centroid) for raw in raw_lines)
        )

    min_area = unit * math.sqrt(long * limit)
    return [
        block for block in blocks
        if block.area >= min_area
        or (block.area >= unit * tile and any(confirmed(line) for line in block.lines))
    ]


def _detect_with_optional_saber_refinement(
    image_pil: Image.Image,
    detector_type: str,
    edge_ratio_threshold: float,
    merge_lines: bool = None,
    enable_aux_yolo_detection: bool = None,
    aux_yolo_conf_threshold: float = None,
    aux_yolo_overlap_threshold: float = None,
    enable_saber_yolo_refine: bool = None,
    saber_yolo_refine_overlap_threshold: float = None,
    min_text_block_area_percent: float = 0,
):
    image = as_bgr(image_pil)
    detection_result = detect(
        image,
        detector_type=detector_type,
        sort_method="none",
        merge_lines=merge_lines,
        edge_ratio_threshold=edge_ratio_threshold,
        enable_aux_yolo_detection=enable_aux_yolo_detection,
        aux_yolo_conf_threshold=aux_yolo_conf_threshold,
        aux_yolo_overlap_threshold=aux_yolo_overlap_threshold,
    )
    # 先排除无效碎片，避免它们阻止完整文字框补检。二次分框的新结果也遵守同一阈值。
    def filter_blocks(result):
        result.blocks = _filter_small_text_blocks(
            result.blocks, image_pil.width, image_pil.height, min_text_block_area_percent,
            raw_lines=result.raw_lines,
        )

    primary = detection_result.blocks
    filter_blocks(detection_result)
    refined = apply_saber_yolo_refinement(
        image,
        detection_result,
        detector_type=detector_type,
        enabled=enable_saber_yolo_refine,
        reference_overlap_threshold=saber_yolo_refine_overlap_threshold,
    )
    # 只对最终分组做一次分镜排序。二阶段有变化时已排过序，否则沿用
    # 主检测的完整分组判断版面，避免小框过滤改变相邻对白的先后。
    if refined is detection_result:
        if len(refined.blocks) < 2:
            return refined
        refined.blocks = sort_blocks_by_reading_order(primary, img=image)
    filter_blocks(refined)
    return refined


def expand_coordinates(
    coords: List[Tuple[int, int, int, int]],
    image_width: int,
    image_height: int,
    expand_ratio: float = 0,
    expand_top: float = 0,
    expand_bottom: float = 0,
    expand_left: float = 0,
    expand_right: float = 0
) -> List[Tuple[int, int, int, int]]:
    """
    扩展文本框坐标，用于解决检测框偏小导致文字漏出的问题
    """
    if not coords:
        return coords
    
    if all(
        value == 0
        for value in (
            expand_ratio,
            expand_top,
            expand_bottom,
            expand_left,
            expand_right,
        )
    ):
        return coords
    
    expanded = []
    for x1, y1, x2, y2 in coords:
        width = x2 - x1
        height = y2 - y1
        
        if width <= 0 or height <= 0:
            expanded.append((x1, y1, x2, y2))
            continue
        
        base_expand_w = int(width * expand_ratio / 100)
        base_expand_h = int(height * expand_ratio / 100)
        extra_top = int(height * expand_top / 100)
        extra_bottom = int(height * expand_bottom / 100)
        extra_left = int(width * expand_left / 100)
        extra_right = int(width * expand_right / 100)
        
        new_x1 = max(0, x1 - base_expand_w - extra_left)
        new_y1 = max(0, y1 - base_expand_h - extra_top)
        new_x2 = min(image_width, x2 + base_expand_w + extra_right)
        new_y2 = min(image_height, y2 + base_expand_h + extra_bottom)
        
        expanded.append((new_x1, new_y1, new_x2, new_y2))
    
    return expanded


def get_bubble_detection_result_with_auto_directions(
    image_pil: Image.Image,
    detector_type: str = None,
    expand_ratio: float = 0,
    expand_top: float = 0,
    expand_bottom: float = 0,
    expand_left: float = 0,
    expand_right: float = 0,
    edge_ratio_threshold: float = None,
    enable_aux_yolo_detection: bool = None,
    aux_yolo_conf_threshold: float = None,
    aux_yolo_overlap_threshold: float = None,
    enable_saber_yolo_refine: bool = None,
    saber_yolo_refine_overlap_threshold: float = None,
    min_text_block_area_percent: float = 0,
) -> Dict[str, Any]:
    """
    获取气泡检测结果，并返回每个气泡的自动排版方向
    """
    if detector_type is None:
        detector_type = DETECTOR_DEFAULT
    
    if edge_ratio_threshold is None:
        edge_ratio_threshold = constants.CTD_EDGE_RATIO_THRESHOLD
    
    result = {
        'coords': [],
        'polygons': [],
        'angles': [],
        'auto_directions': [],
        'textlines_per_bubble': [],
        'raw_mask': None,  # 模型生成的精确文字掩膜
    }
    
    try:
        logger.debug(f"使用 {detector_type} 检测器（自动排版）")
        
        detection_result = _detect_with_optional_saber_refinement(
            image_pil,
            detector_type=detector_type,
            edge_ratio_threshold=edge_ratio_threshold,
            merge_lines=None,
            enable_aux_yolo_detection=enable_aux_yolo_detection,
            aux_yolo_conf_threshold=aux_yolo_conf_threshold,
            aux_yolo_overlap_threshold=aux_yolo_overlap_threshold,
            enable_saber_yolo_refine=enable_saber_yolo_refine,
            saber_yolo_refine_overlap_threshold=saber_yolo_refine_overlap_threshold,
            min_text_block_area_percent=min_text_block_area_percent,
        )
        
        im_w, im_h = image_pil.width, image_pil.height
        
        blocks = detection_result.blocks
        if detector_type == DETECTOR_DEFAULT and detection_result.mask is not None:
            boxes = complete_text_regions(blocks, detection_result.mask, image_pil)
        else:
            boxes = [b.xyxy for b in blocks]
        result['raw_mask'] = detection_result.mask
        for block, (x1, y1, x2, y2) in zip(blocks, boxes):
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(im_w, int(x2))
            y2 = min(im_h, int(y2))
            if x1 >= x2 or y1 >= y2:
                continue
            
            result['coords'].append((x1, y1, x2, y2))
            result['angles'].append(float(block.angle))
            result['polygons'].append(rotated_box_polygon((x1, y1, x2, y2), block.angle))
            
            # 获取文本行信息
            textlines_info = []
            if block.lines:
                for line in block.lines:
                    line_pts = line.pts.tolist()
                    direction = line.direction
                    textlines_info.append({
                        'polygon': line_pts,
                        'direction': direction,
                        'confidence': float(line.confidence),
                    })
            
            result['textlines_per_bubble'].append(textlines_info)
            
            result['auto_directions'].append('v' if block.vertical else 'h')

        # 应用坐标扩展
        if result['coords']:
            result['coords'] = expand_coordinates(
                result['coords'],
                image_pil.width,
                image_pil.height,
                expand_ratio,
                expand_top,
                expand_bottom,
                expand_left,
                expand_right
            )
        
        logger.debug(f"检测完成: {len(result['coords'])} 个气泡")
        return result

    
    except Exception:
        logger.exception("自动排版检测出错")
        raise
