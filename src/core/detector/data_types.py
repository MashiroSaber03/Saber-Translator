"""
统一数据结构

整合了 CTD 的 Quadrilateral/TextBlock 和 YOLO 的 TextBlock
"""

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple
from functools import cached_property
import numpy as np
from shapely.geometry import Polygon, MultiPoint

from src.core.bubble_geometry import rotated_box_polygon


@dataclass
class TextLine:
    """
    单个文本行（四边形）
    
    整合自:
    - CTD: Quadrilateral
    - YOLO: 检测框
    """
    pts: np.ndarray  # shape: (4, 2), 四个角点坐标
    confidence: float = 1.0
    text: str = ""
    
    # 颜色信息（可选）
    fg_color: Tuple[int, int, int] = (0, 0, 0)
    bg_color: Tuple[int, int, int] = (255, 255, 255)
    
    def __post_init__(self):
        pts = np.asarray(self.pts)
        if pts.shape != (4, 2) or not np.issubdtype(pts.dtype, np.number):
            raise ValueError("文本行坐标必须是 4×2 数字数组")
        if not np.isfinite(pts).all():
            raise ValueError("文本行坐标必须是有限数字")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not 0 <= float(self.confidence) <= 1
        ):
            raise ValueError("文本行置信度必须是 0 到 1 之间的数字")
        self.pts = pts.astype(np.int32)
        # 排序点
        self.pts, self._is_vertical = self._sort_points(self.pts)

    def _invalidate_geometry_cache(self) -> None:
        for cache_key in (
            'xyxy',
            'xywh',
            'center',
            'centroid',
            'structure',
            'font_size',
            'aspect_ratio',
            'is_vertical',
            'direction',
            'angle',
            'angle_degrees',
            'polygon',
            'area',
        ):
            self.__dict__.pop(cache_key, None)
    
    @staticmethod
    def _sort_points(pts: np.ndarray) -> Tuple[np.ndarray, bool]:
        """对四边形的四个点进行排序，并判断是否为竖排文本"""
        pts = pts.astype(np.float32)
        
        # 使用结构向量判断方向
        pairwise_vec = (pts[:, None] - pts[None]).reshape((16, -1))
        pairwise_vec_norm = np.linalg.norm(pairwise_vec, axis=1)
        long_side_ids = np.argsort(pairwise_vec_norm)[[8, 10]]
        long_side_vecs = pairwise_vec[long_side_ids]
        inner_prod = (long_side_vecs[0] * long_side_vecs[1]).sum()
        if inner_prod < 0:
            long_side_vecs[0] = -long_side_vecs[0]
        struc_vec = np.abs(long_side_vecs.mean(axis=0))
        is_vertical = struc_vec[0] <= struc_vec[1]
        
        if is_vertical:
            pts = pts[np.argsort(pts[:, 1])]
            pts = pts[[*np.argsort(pts[:2, 0]), *np.argsort(pts[2:, 0])[::-1] + 2]]
        else:
            pts = pts[np.argsort(pts[:, 0])]
            pts_sorted = np.zeros_like(pts)
            pts_sorted[[0, 3]] = sorted(pts[[0, 1]], key=lambda x: x[1])
            pts_sorted[[1, 2]] = sorted(pts[[2, 3]], key=lambda x: x[1])
            pts = pts_sorted
        
        return pts.astype(np.int32), is_vertical
    
    @cached_property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """轴对齐边界框 (x1, y1, x2, y2)"""
        x1, y1 = self.pts.min(axis=0)
        x2, y2 = self.pts.max(axis=0)
        return int(x1), int(y1), int(x2), int(y2)
    
    @cached_property
    def xywh(self) -> Tuple[int, int, int, int]:
        """(x, y, width, height) 格式"""
        x1, y1, x2, y2 = self.xyxy
        return x1, y1, x2 - x1, y2 - y1
    
    @cached_property
    def center(self) -> np.ndarray:
        """中心点"""
        return np.mean(self.pts, axis=0)
    
    @cached_property
    def centroid(self) -> np.ndarray:
        """质心（与 center 相同）"""
        return self.center
    
    @cached_property
    def structure(self) -> List[np.ndarray]:
        """结构点：四条边的中点"""
        p1 = ((self.pts[0] + self.pts[1]) / 2).astype(int)
        p2 = ((self.pts[2] + self.pts[3]) / 2).astype(int)
        p3 = ((self.pts[1] + self.pts[2]) / 2).astype(int)
        p4 = ((self.pts[3] + self.pts[0]) / 2).astype(int)
        return [p1, p2, p3, p4]
    
    @cached_property
    def font_size(self) -> float:
        """估计的字号（短边长度）"""
        [l1a, l1b, l2a, l2b] = [a.astype(np.float32) for a in self.structure]
        v1 = l1b - l1a
        v2 = l2b - l2a
        return min(np.linalg.norm(v2), np.linalg.norm(v1))
    
    @cached_property
    def aspect_ratio(self) -> float:
        """宽高比"""
        [l1a, l1b, l2a, l2b] = [a.astype(np.float32) for a in self.structure]
        v1 = l1b - l1a
        v2 = l2b - l2a
        norm_v = np.linalg.norm(v1)
        if norm_v == 0:
            return 1.0
        return np.linalg.norm(v2) / norm_v
    
    @cached_property
    def is_vertical(self) -> bool:
        """是否为竖排文本"""
        return self._is_vertical
    
    @cached_property
    def direction(self) -> str:
        """方向: 'h' (横向) 或 'v' (竖向)"""
        return 'v' if self._is_vertical else 'h'
    
    @cached_property
    def angle(self) -> float:
        """旋转角度（弧度）"""
        top, bottom, _, _ = self.structure
        dx, dy = bottom - top
        if not dx and not dy:
            return 0.0
        return math.atan2(dy, dx) % math.pi
    
    @cached_property
    def angle_degrees(self) -> float:
        """旋转角度（度）"""
        return np.rad2deg(self.angle) - 90
    
    @cached_property
    def polygon(self) -> Polygon:
        """Shapely 多边形对象"""
        return MultiPoint([tuple(p) for p in self.pts]).convex_hull
    
    @cached_property
    def area(self) -> float:
        """面积"""
        return self.polygon.area
    
    def poly_distance(self, other: 'TextLine') -> float:
        """计算两个框之间的距离，优先使用平行边的中点距离"""
        dir_a = self.direction
        dir_b = other.direction
        
        if dir_a == dir_b:
            if dir_a == 'h':
                self_top_mid = (self.pts[0] + self.pts[1]) / 2
                self_bottom_mid = (self.pts[2] + self.pts[3]) / 2
                other_top_mid = (other.pts[0] + other.pts[1]) / 2
                other_bottom_mid = (other.pts[2] + other.pts[3]) / 2
                
                distances = [
                    np.linalg.norm(self_top_mid - other_top_mid),
                    np.linalg.norm(self_top_mid - other_bottom_mid),
                    np.linalg.norm(self_bottom_mid - other_top_mid),
                    np.linalg.norm(self_bottom_mid - other_bottom_mid),
                ]
                return min(distances)
            else:
                self_left_mid = (self.pts[0] + self.pts[3]) / 2
                self_right_mid = (self.pts[1] + self.pts[2]) / 2
                other_left_mid = (other.pts[0] + other.pts[3]) / 2
                other_right_mid = (other.pts[1] + other.pts[2]) / 2
                
                distances = [
                    np.linalg.norm(self_left_mid - other_left_mid),
                    np.linalg.norm(self_left_mid - other_right_mid),
                    np.linalg.norm(self_right_mid - other_left_mid),
                    np.linalg.norm(self_right_mid - other_right_mid),
                ]
                return min(distances)
        
        return self.polygon.distance(other.polygon)
    
    def clip(self, width: int, height: int):
        """裁剪到图像边界"""
        if width < 0 or height < 0:
            raise ValueError("图像尺寸不能小于零")
        clipped = self.pts.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0, width)
        clipped[:, 1] = np.clip(clipped[:, 1], 0, height)
        self.pts, self._is_vertical = self._sort_points(clipped)
        self._invalidate_geometry_cache()


@dataclass
class TextBlock:
    """
    合并后的文本块
    
    整合自:
    - CTD: textblock.py 的 TextBlock
    - YOLO: utils.py 的 TextBlock
    """
    lines: List[TextLine] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    
    # 字体信息
    font_size: float = -1
    _angle: float = 0  # 度
    
    # 颜色
    fg_color: Tuple[int, int, int] = (0, 0, 0)
    bg_color: Tuple[int, int, int] = (255, 255, 255)
    
    # 方向
    _direction: str = 'auto'
    
    # 置信度
    prob: float = 1.0
    
    # 标签（用于 YOLO 分类）
    label: str = ""
    
    # 分镜索引（用于智能排序）
    panel_index: int = -1
    # 参考检测框内新确认的笔迹仅用于定界，不虚构新的文字行。
    extra_ink: Optional[np.ndarray] = field(default=None, repr=False)
    
    def __post_init__(self):
        if not isinstance(self.lines, list) or any(
            not isinstance(line, TextLine) for line in self.lines
        ):
            raise TypeError("文本块 lines 必须是 TextLine 列表")
        if not isinstance(self.texts, list) or any(
            not isinstance(text, str) for text in self.texts
        ):
            raise TypeError("文本块 texts 必须是字符串列表")
        if self._direction not in ('auto', 'h', 'v', 'hr', 'vr'):
            raise ValueError(f"未知的排版方向: {self._direction}")
        if (
            isinstance(self._angle, bool)
            or not isinstance(self._angle, (int, float))
            or not math.isfinite(float(self._angle))
        ):
            raise ValueError("文本块角度必须是有限数字")
        if (
            isinstance(self.prob, bool)
            or not isinstance(self.prob, (int, float))
            or not math.isfinite(float(self.prob))
            or not 0 <= float(self.prob) <= 1
        ):
            raise ValueError("文本块置信度必须是 0 到 1 之间的数字")

    def invalidate_geometry_cache(self) -> None:
        for cache_key in (
            'xyxy',
            'xywh',
            'center',
            'vertical',
            'shape',
            'polygon',
            'area',
        ):
            self.__dict__.pop(cache_key, None)
    
    @cached_property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """Bounds in the block's writing axes, centered back on the page."""
        if not self.lines:
            return (0, 0, 0, 0)
        points = [line.pts for line in self.lines]
        if self.extra_ink is not None:
            points.append(self.extra_ink)
        return self.enclosing_box(np.vstack(points))

    def enclosing_box(self, points: np.ndarray) -> Tuple[int, int, int, int]:
        angle = math.radians(self.angle)
        if not angle:
            return (*points.min(axis=0).tolist(), *points.max(axis=0).tolist())

        # minAreaRect can pick a different angle. Its center would shift an
        # asymmetric group and crop the ends of some lines when straightened.
        c, s = math.cos(angle), math.sin(angle)
        axes = np.array(((c, -s), (s, c)))
        local = points @ axes
        lo, hi = local.min(axis=0), local.max(axis=0)
        center = (lo + hi) / 2 @ axes.T
        half = (hi - lo) / 2
        return (*np.floor(center - half).astype(int).tolist(), *np.ceil(center + half).astype(int).tolist())

    @cached_property
    def xywh(self) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.xyxy
        return x1, y1, x2 - x1, y2 - y1
    
    @cached_property
    def center(self) -> np.ndarray:
        xyxy = np.array(self.xyxy)
        return (xyxy[:2] + xyxy[2:]) / 2
    
    @property
    def angle(self) -> float:
        """旋转角度（度）"""
        if self._angle != 0:
            return self._angle
        if not self.lines:
            return 0
        # 计算平均角度
        angles = [line.angle_degrees for line in self.lines]
        avg = np.mean(angles)
        # 小角度归零
        if abs(avg) < 3:
            return 0
        return avg
    
    @angle.setter
    def angle(self, value: float):
        self._angle = value
        self.invalidate_geometry_cache()
    
    @property
    def direction(self) -> str:
        """排版方向: 'h' (横向) 或 'v' (竖向)"""
        if self._direction in ('h', 'v', 'hr', 'vr'):
            return self._direction
        
        # 自动判断
        if not self.lines:
            x1, y1, x2, y2 = self.xyxy
            return 'v' if (y2 - y1) > (x2 - x1) else 'h'
        
        # 根据面积最大的文本行判断
        max_area = 0
        max_direction = 'h'
        for line in self.lines:
            if line.area > max_area:
                max_area = line.area
                max_direction = line.direction
        return max_direction
    
    @direction.setter
    def direction(self, value: str):
        if value not in ('auto', 'h', 'v', 'hr', 'vr'):
            raise ValueError(f"未知的排版方向: {value}")
        self._direction = value
        self.__dict__.pop('vertical', None)
    
    @cached_property
    def vertical(self) -> bool:
        return self.direction.startswith('v')
    
    
    @cached_property
    def polygon(self) -> List[List[int]]:
        return rotated_box_polygon(self.xyxy, self.angle)

    @cached_property
    def shape(self) -> Polygon:
        return Polygon(self.polygon)

    @cached_property
    def area(self) -> float:
        """面积"""
        x1, y1, x2, y2 = self.xyxy
        return (x2 - x1) * (y2 - y1)
    
    @property
    def text(self) -> str:
        """合并后的文本"""
        if self.texts:
            return ' '.join(self.texts)
        return ' '.join([line.text for line in self.lines if line.text])
    


@dataclass
class DetectionResult:
    """统一的检测结果"""
    blocks: List[TextBlock] = field(default_factory=list)
    mask: Optional[np.ndarray] = None
    
    # 原始文本行（合并前）
    raw_lines: List[TextLine] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.blocks, list) or any(
            not isinstance(block, TextBlock) for block in self.blocks
        ):
            raise TypeError("检测结果 blocks 必须是 TextBlock 列表")
        if not isinstance(self.raw_lines, list) or any(
            not isinstance(line, TextLine) for line in self.raw_lines
        ):
            raise TypeError("检测结果 raw_lines 必须是 TextLine 列表")
        if self.mask is not None and (
            not isinstance(self.mask, np.ndarray) or self.mask.ndim != 2
        ):
            raise TypeError("检测结果 mask 必须是二维 numpy 数组")
    
    def __len__(self) -> int:
        return len(self.blocks)
    
    def __iter__(self):
        return iter(self.blocks)
