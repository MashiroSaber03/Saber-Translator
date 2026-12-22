"""
统一的文本行合并模块

基于 CTD 的合并算法，为所有文本检测器提供统一的合并接口
"""

import logging
import itertools
import math
from typing import List, Sequence, Optional

import numpy as np
import networkx as nx

from .data_types import TextLine, TextBlock
from .geometry import merge_gap

logger = logging.getLogger("TextlineMerge")


def build_text_block_from_lines(lines: Sequence[TextLine]) -> Optional[TextBlock]:
    """基于文本行构建一个 TextBlock，保持与主合并逻辑一致。"""
    unique_lines = []
    seen_coords = set()
    for line in lines:
        coords_tuple = tuple(line.pts.reshape(-1))
        if coords_tuple not in seen_coords:
            seen_coords.add(coords_tuple)
            unique_lines.append(line)

    if not unique_lines:
        return None

    fg_color = np.mean([line.fg_color for line in unique_lines], axis=0)
    bg_color = np.mean([line.bg_color for line in unique_lines], axis=0)

    # Use the dominant writing direction, breaking a tie by the area of text
    # instead of giving horizontal lines an advantage over tall columns.
    majority_dir = max(('h', 'v'), key=lambda d: (
        sum(line.direction == d for line in unique_lines),
        sum(line.area for line in unique_lines if line.direction == d),
    ))
    if majority_dir == 'h':
        unique_lines.sort(key=lambda line: line.centroid[1])
    else:
        unique_lines.sort(key=lambda line: -line.centroid[0])

    total_logprobs = 0.0
    total_area = sum(line.area for line in unique_lines)
    for line in unique_lines:
        if line.area <= 0:
            continue
        if line.confidence == 0:
            total_logprobs = float('-inf')
            break
        total_logprobs += np.log(line.confidence) * line.area
    if total_area > 0:
        total_logprobs /= total_area

    font_size = int(min(line.font_size for line in unique_lines))
    return TextBlock(
        lines=unique_lines,
        texts=[line.text for line in unique_lines],
        font_size=font_size,
        fg_color=tuple(map(round, fg_color)),
        bg_color=tuple(map(round, bg_color)),
        _direction=majority_dir,
        prob=np.exp(total_logprobs)
    )


def _paragraph_breaks(graph: nx.Graph, lines: Sequence[TextLine]):
    """用同一组内的行距变化识别段间空白。单个间距不足以判断。"""
    for group in nx.connected_components(graph):
        if len(group) < 3:
            continue
        edges = list(graph.edges(group, data='gap'))
        gaps = [d for _, _, d in edges]
        limit = 0.3 * sum(float(lines[i].font_size) for i in group) / len(group) + 5
        # 标准差不超过极差的一半。多数段落在这里就能排除。
        cutoff = min(gaps) + 2 * limit
        if max(gaps) < cutoff or np.std(gaps) < limit:
            continue
        for i, j, gap in edges:
            # 跨过中间一行的距离不代表段间留白。
            if gap >= cutoff and not any(
                max(graph[i][k]['gap'], graph[j][k]['gap']) < cutoff
                for k in graph[i].keys() & graph[j].keys()
            ):
                yield i, j


def merge_textlines(
    textlines: List[TextLine],
    image_width: int,
    image_height: int,
    edge_ratio_threshold: float = 0.0,
    verbose: bool = False
) -> List[TextBlock]:
    """
    统一的文本行合并接口
    
    Args:
        textlines: TextLine 列表
        image_width: 图像宽度
        image_height: 图像高度
        edge_ratio_threshold: 边缘距离比例阈值
        verbose: 是否输出详细日志
    
    Returns:
        List[TextBlock]: 合并后的文本块列表
    """
    if not isinstance(textlines, list) or any(
        not isinstance(line, TextLine) for line in textlines
    ):
        raise TypeError("待合并文本行必须是 TextLine 列表")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("图像尺寸必须大于零")
    if (
        isinstance(edge_ratio_threshold, bool)
        or not isinstance(edge_ratio_threshold, (int, float))
        or not math.isfinite(float(edge_ratio_threshold))
        or edge_ratio_threshold < 0
    ):
        raise ValueError("边缘距离比例阈值必须是非负有限数字")
    if not isinstance(verbose, bool):
        raise TypeError("详细日志开关必须是布尔值")
    if not textlines:
        return []
    
    graph = nx.Graph()
    graph.add_nodes_from(range(len(textlines)))
    for u, v in itertools.combinations(graph.nodes, 2):
        gap = merge_gap(textlines[u], textlines[v])
        if gap is not None:
            graph.add_edge(u, v, gap=gap)
    graph.remove_edges_from(list(_paragraph_breaks(graph, textlines)))

    # 可选的间距比例筛选使用整张图的邻接关系，最后一次性断开长边。
    if edge_ratio_threshold > 0 and len(textlines) > 2:
        edges_to_remove = set()
        for node in graph.nodes():
            if graph.degree(node) < 2:
                continue
            distances = sorted((textlines[node].poly_distance(textlines[j]), j) for j in graph[node])
            nearest = distances[0][0]
            if nearest > 0:
                edges_to_remove.update(
                    (node, j) for dist, j in distances[1:] if dist > nearest * edge_ratio_threshold
                )
        graph.remove_edges_from(edges_to_remove)

    blocks = [
        build_text_block_from_lines([textlines[i] for i in group])
        for group in nx.connected_components(graph)
    ]
    if verbose:
        logger.debug(f"文本行合并: {len(textlines)} 行 -> {len(blocks)} 块")
    
    return blocks
