"""Read-only lettering hints for dialogue translation."""

import math
from statistics import median_high


def line_hint(bubble: dict) -> dict:
    """Count distinct rows/columns on the source, not OCR fragments or translated glyphs."""
    direction = bubble["textDirection"]
    if direction != bubble["autoTextDirection"]:
        return {}

    # Project onto the axis across the lines using the original detection angle.
    angle = math.radians(bubble.get("sourceRegion", bubble)["rotationAngle"])
    dx, dy = math.cos(angle), math.sin(angle)
    if direction == "horizontal":
        dx, dy = -dy, dx
    bands = []
    for line in bubble["textlines"]:
        if line["direction"] != direction[0]:
            continue
        points = [x * dx + y * dy for x, y in line["polygon"]]
        left, right = min(points), max(points)
        if right > left:
            bands.append(((left + right) / 2, right - left))
    if not bands:
        return {}

    # Ruby is usually half the body size. Fragments on the same baseline
    # contribute only once, even if split by a gap in the source.
    size = median_high(width for _, width in bands)
    count = 0
    previous = -math.inf
    for center, width in sorted(bands):
        if width > size / 2 and center - previous > size / 2:
            count += 1
            previous = center
    return {"textDirection": direction, "lineCount": count}


def break_instruction(*, json_output: bool, proofread: bool = False) -> str:
    return (
        "\n\n【译文断句】每条原文对应一个文本框。先自然翻译整框，再按语义停顿在框内换行。"
        "横排参考行数，竖排参考列数。建议 N 行或列时，尽量插入 N−1 个换行，使各段长短相近。"
        "语义完整优先。不拆词语、人名和术语，避免让单字、标点、语气词单独成行。"
        "短句可少分，不得为凑数增删内容或改变目标语言和用字规范（包括简繁体）。"
        "无参考的条目照常处理。"
        + ("校对时保留已经合理的分行，对尚未分行的长句按上述规则断句。" if proofread else "")
        + (
            r"lineCount 是建议数量。仅在译文字符串内用 JSON 转义 \n 表示换行，不要返回排版字段。"
            if json_output else "使用真实换行，不输出排版说明，不为续行添加编号。"
        )
    )
