"""Visual review of a frozen continuation page and its reference images."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from src.backend_v2.insight.continuation_artwork import artwork_box
from src.backend_v2.insight.provider_runtime import frozen_vlm_config
from src.backend_v2.serialization import canonical_json


MAX_REVIEW_REDRAWS = 5


def review_page(
    images: Sequence[bytes],
    *,
    image_roles: Sequence[str],
    production_prompt: str,
    planned_panel_count: int,
    editable_dialogue: bool,
    config: Mapping[str, Any],
    repair_issues: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    from src.core.manga_insight.vlm_client import VLMClient

    dialogue_check = (
        "这是留给独立排字的底图。只在气泡缺失、明确错格、阅读顺序颠倒或气泡被明显印入错误文字时判为重大问题。"
        "空白气泡是预期结果，能容纳对白的小幅位置和大小变化可以接受。"
        if editable_dialogue else
        "比对画面中实际可读的对白。漏掉或重复句子、明显错字、错说话人和读序改变会影响交付。"
        "不能辨认的细字仅记待确认。"
    )
    panel_check = (
        f"分镜固定为 {planned_panel_count} 格。检查实际漏格、多格或相邻画格的阅读关系颠倒。"
        f"panel 只填应去的分镜格号，范围 1 到 {planned_panel_count}。整页问题或无法确定对应分镜时省略 panel。"
        if planned_panel_count else
        "这页使用整页绘制说明，省略 panel。"
    )
    comparison = (
        "第 1 张是重绘候选，第 2 张是重绘前的画面。逐项核实旧问题在候选中是否还存在，检查是否新增同级错误。"
        "只报告第 1 张现在能看到的问题，保持与首稿相同的交付标准。"
        "主要内容已修好，只剩放大后才能辨认的布置、细节或间距时，评为待确认或细节即可。"
        "明确出现了会让人理解错动作、道具或对白的画面才继续标 blocking。"
        "问题仍在时，说清重绘具体改错了什么，给出可以换一种画法执行的修法。"
        if repair_issues else "你在审查漫画续写的第 1 张图。其他图只作为证据。"
    )
    prompt = (
        comparison
        + "以读者能正确读懂本页为交付标准。按从上到下及指定横向阅读方向检查。"
        "blocking 会触发重绘，只标记有足够画面证据且影响剧情、角色身份或阅读的错误。"
        "例如主角缺失或认错、明确换装情节画反、关键道具被替换、分镜漏画、明确要求连续跨格的人物被重复绘制。"
        "构图草图用于确认格与格的关系、主要角色和气泡的相对位置，允许镜头、格线和站位的变化。"
        "只在主角换位让动作归属出错、应并列的格被拆开并改变阅读关系等情况下要求返工。"
        "轻微色差、姿态或表情变化、遮挡、裁边、背景细节、气泡形状变化均可通过。"
        "取景只露出小部分道具、服装或人物时，以可见部分核对是否有明确矛盾。"
        "参考图里的动作、背景和文字可以改动。看不清或不能确定有错时至多标 review。"
        + dialogue_check
        + panel_check
        + "observedLocation 用上、下、左、右等方位描述问题实际出现在画面的哪里。"
        "修法用方位说明从哪里调整，目标画格使用分镜格号。"
        + "只有会影响交付的问题标 blocking，需要人确认的标 review，值得记录的细小瑕疵标 minor。"
        "同一个根因只列一次。每项写出可见事实和最小修改范围。"
        '返回 JSON {"pages":[{"page_number":1,"issues":[{"severity":"blocking",'
        '"observedLocation":"右中格","message":"观察到的问题","fix":"需要如何修正"}]}]}。'
        "有对应的分镜格时另填 panel。重大问题若能在局部修好，另填 repairBox：[左,上,右,下]，"
        "四边相对第 1 张完整画面为 0 至 1000。框住需要一起改的部位，例如两只手、袖口和接触处。"
        "涉及分格、全页读序或多个分散部位时省略 repairBox。"
        "同一个问题局部重绘后仍在，且换机位可解决时，另给 replacementShot。"
        "它是一条独立、肯定的整格画面说明，写明从哪个不同角度看、谁在哪里、用什么姿势做什么。"
        "如果原视角遮挡关键动作，选择能直接看到动作的正面、侧前方或近景。"
        "把‘原来的手／同一处’写成可以直接画出的明确动作，保留与剧情相关的人物和道具。"
        "没有发现问题时返回空 issues。\n\n"
        + canonical_json({
            "images": list(image_roles),
            "productionPrompt": production_prompt,
            **({"previousBlockingIssues": list(repair_issues)} if repair_issues else {}),
        })
    )
    client = VLMClient(frozen_vlm_config(config))
    result = asyncio.run(client.analyze_batch(
        list(images), list(range(1, len(images) + 1)), prompt,
        validator=lambda result: _validate_review(result, planned_panel_count),
    ))
    return result["issues"]


def _validate_review(result: Mapping[str, Any], planned_panel_count: int) -> dict[str, Any]:
    page = next((page for page in result["pages"] if page["page_number"] == 1), None)
    if page is None or not isinstance(page.get("issues"), list):
        raise ValueError("审片结果缺少第 1 张图的问题列表")
    issues = []
    for issue in page["issues"]:
        if not isinstance(issue, Mapping) or issue.get("severity") not in ("blocking", "review", "minor") or any(
            not isinstance(issue.get(key), str) or not issue[key].strip() for key in ("message", "fix")
        ):
            raise ValueError("审片问题缺少等级、证据或处理意见")
        panel = issue.get("panel")
        if panel is not None and (type(panel) is not int or not 1 <= panel <= planned_panel_count):
            raise ValueError("审片问题的 panel 须对应分镜格号，无法对应时请省略")
        location = issue.get("observedLocation")
        if location is not None and (not isinstance(location, str) or not location.strip()):
            raise ValueError("审片问题的 observedLocation 须为画面方位")
        box = _repair_box(issue.get("repairBox")) if issue["severity"] == "blocking" else None
        shot = issue.get("replacementShot")
        issues.append({
            "severity": issue["severity"], "message": issue["message"].strip(), "fix": issue["fix"].strip(),
            **({"panel": panel} if panel is not None else {}),
            **({"observedLocation": location.strip()} if location is not None else {}),
            **({"repairBox": box} if box else {}),
            **({"replacementShot": shot.strip()} if box and panel is not None and isinstance(shot, str) and shot.strip() else {}),
        })
    return {"issues": issues}


def _repair_box(value: object) -> list[int] | None:
    if value is None:
        return None
    try:
        box = artwork_box(value)
    except ValueError:
        return None
    width, height = box[2] - box[0], box[3] - box[1]
    return box if max(width, height) <= 650 and width * height <= 200_000 else None
