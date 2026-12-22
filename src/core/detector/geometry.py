"""相邻文本行的合并条件。"""

import math

from .data_types import TextLine


def merge_gap(a: TextLine, b: TextLine) -> float | None:
    """返回相邻行的净间距。相交为零，不能相连时为 None。"""
    size = min(a.font_size, b.font_size)
    if size <= 0 or max(a.font_size, b.font_size) > 2 * size:
        return None
    # 负值表示投影重叠。另一轴的间距大于重叠时，只是两行的角靠近，
    # 不能据此把各自所在的整段连起来。
    x, y, right, bottom = a.xyxy
    u, v, end, base = b.xyxy
    dx = max(x - end, u - right)
    dy = max(y - base, v - bottom)
    if dx + dy > 0 or max(dx, dy) > size:
        return None
    if max(a.aspect_ratio, b.aspect_ratio) > 1.3 and min(a.aspect_ratio, b.aspect_ratio) < 1 / 1.3:
        return None

    angle = abs(a.angle - b.angle)
    if angle > math.radians(15):
        return None
    # 两端靠近的斜行并不一定属于一组。用行长投影估计另一端多出的间距。
    drift = math.sin(angle) * max(a.area / a.font_size, b.area / b.font_size)
    distance = a.polygon.distance(b.polygon)
    return distance if drift + distance <= size else None
