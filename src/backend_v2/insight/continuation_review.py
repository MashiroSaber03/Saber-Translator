"""Visual review of a frozen continuation page and its reference images."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from src.backend_v2.insight.provider_runtime import frozen_vlm_config
from src.backend_v2.serialization import canonical_json


MAX_REVIEW_REDRAWS = 2


def review_page(
    images: Sequence[bytes],
    *,
    image_roles: Sequence[str],
    production_prompt: str,
    planned_panel_count: int,
    editable_dialogue: bool,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    from src.core.manga_insight.vlm_client import VLMClient

    dialogue_check = (
        "这是独立排字的底图。检查预留气泡是否足够、是否被错误填字，不要求图上已经印出台词。"
        if editable_dialogue else
        "逐句比对画面中实际可读的对白。检查漏句、重句、错字、简繁、说话人和阅读顺序。"
    )
    panel_check = (
        f"分镜固定为 {planned_panel_count} 格。检查漏画、多画、对白错格或顺序不符。"
        f"panel 只填应去的分镜格号，范围 1 到 {planned_panel_count}。整页问题或无法确定对应分镜时省略 panel。"
        if planned_panel_count else
        "这页使用整页绘制说明，省略 panel。"
    )
    prompt = (
        "你在审查漫画续写的第 1 张图。其他图是证据，不是待评审页。"
        "检查本页是否完成了分镜、露脸人物是否对上造型参考、服装、地点和关键道具是否连续。"
        "按从上到下及给定阅读方向检查画格。衣物、道具和文字要有画面证据才报问题；"
        "遮挡和看不清的细节不能当作错画。参考图中的文字和动作本身无须照抄。"
        + dialogue_check
        + panel_check
        + "observedLocation 用上、下、左、右等方位描述问题实际出现在画面的哪里。"
        "修法用方位说明从哪里调整，目标画格使用分镜格号。"
        + "只有有明确证据且影响剧情、身份或正确对白的错误标 blocking；"
        "需要人确认的标 review，细小瑕疵标 minor。"
        "每项写出看到的问题和只针对它的明确改法，已通过的项目不列。"
        '返回 JSON {"pages":[{"page_number":1,"issues":[{"severity":"blocking",'
        '"observedLocation":"右中格","message":"观察到的问题","fix":"需要如何修正"}]}]}。'
        "有对应的分镜格时另填 panel。没有发现问题时返回空 issues。\n\n"
        + canonical_json({
            "images": list(image_roles),
            "productionPrompt": production_prompt,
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
        issues.append({
            "severity": issue["severity"], "message": issue["message"].strip(), "fix": issue["fix"].strip(),
            **({"panel": panel} if panel is not None else {}),
            **({"observedLocation": location.strip()} if location is not None else {}),
        })
    return {"issues": issues}
