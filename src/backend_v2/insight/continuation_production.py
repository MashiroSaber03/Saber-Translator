"""Scene references and ordered panels shared by planning and page generation."""

from collections.abc import Mapping, Sequence
from typing import Any

from src.backend_v2.insight.continuation_artwork import artwork_box, dialogue_box_order
from src.backend_v2.insight.continuation_composition import figures


def scene_references(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError("场景参考必须是列表")
    references = []
    names = set()
    for reference in value:
        if not isinstance(reference, Mapping) or set(reference) != {"kind", "name", "scene", "assetId"}:
            raise ValueError("场景参考需要类型、名称、适用场景和图片")
        kind, name, scene, asset = (reference[key] for key in ("kind", "name", "scene", "assetId"))
        if kind not in ("location", "prop") or not all(isinstance(item, str) for item in (name, scene, asset)):
            raise ValueError("场景参考格式无效")
        if not name.strip() or not asset:
            raise ValueError("请填写参考名称并选择一张图片")
        key = (kind, scene.strip().casefold(), name.strip().casefold())
        if key in names:
            raise ValueError("同一场景的参考名称不能重复")
        names.add(key)
        references.append({"kind": kind, "name": name.strip(), "scene": scene.strip(), "assetId": asset})
    return references


def page_panels(value: object, *, reading_order: str, arrange_dialogue: bool = False) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("分镜至少需要一格")
    panels = []
    for panel in value:
        if not isinstance(panel, Mapping) or not {"action", "dialogue"} <= panel.keys() or panel.keys() - {
            "action", "dialogue", "frame", "figures",
        }:
            raise ValueError("每格分镜需要画面说明及对白列表")
        action, dialogue = panel["action"], panel["dialogue"]
        if not isinstance(action, str) or not action.strip() or not isinstance(dialogue, list):
            raise ValueError("画面说明或对白列表无效")
        lines = []
        for line in dialogue:
            if not isinstance(line, Mapping) or not {"speaker", "text", "direction"} <= set(line) or (
                set(line) - {"speaker", "text", "direction", "box"}
            ):
                raise ValueError("每句对白需要说话人、原句和排字方向")
            speaker, text, direction = (line[key] for key in ("speaker", "text", "direction"))
            if not isinstance(speaker, str) or not isinstance(text, str) or not text.strip() or (
                direction not in ("horizontal", "vertical")
            ):
                raise ValueError("分镜对白或排字方向无效")
            lines.append({"speaker": speaker.strip(), "text": text.strip(), "direction": direction,
                          **({"box": artwork_box(line["box"])} if "box" in line else {})})
        if (arrange_dialogue or "frame" not in panel) and len(lines) > 1 and all("box" in line for line in lines):
            boxes = [line["box"] for line in lines]
            for line, index in zip(lines, dialogue_box_order(boxes, right_to_left=reading_order == "rtl"), strict=True):
                line["box"] = boxes[index]
        panels.append({
            "action": action.strip(), "dialogue": lines,
            **({"frame": artwork_box(panel["frame"])} if "frame" in panel else {}),
            **({"figures": figures(panel["figures"])} if "figures" in panel else {}),
        })
    return panels


def dialogue_text(lines: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(f"{line['speaker']}：{line['text']}" if line["speaker"] else line["text"] for line in lines)


def _panel_position(panels: Sequence[Mapping[str, Any]], frame: Sequence[int]) -> str:
    """Locate a frame relative to its neighbours, independent of reading order."""
    def axis(start: int, before: str, after: str) -> str:
        lower = any(p["frame"][start + 2] <= frame[start] for p in panels)
        higher = any(p["frame"][start] >= frame[start + 2] for p in panels)
        if lower and higher:
            return "中"
        return after if lower else before if higher else ""

    row, column = axis(1, "上", "下"), axis(0, "左", "右")
    return row if row == column else row + column


def describe_panels(
    panels: Sequence[Mapping[str, Any]], *, editable: bool, first_side: str, next_side: str,
    with_guide: bool, cast_names: Mapping[str, str],
) -> str:
    def identity(name: str) -> str:
        key = name.casefold()
        return cast_names.get(key, key)

    result = []
    for ordinal, panel in enumerate(panels, 1):
        label = f"第 {ordinal} 格"
        if with_guide:
            position = _panel_position(panels, panel["frame"])
            label = f"P{ordinal}" + (f"（{position}）" if position else "")
        result.append(f"{label}：{panel['action']}")
        dialogue = panel["dialogue"]
        if not dialogue:
            result.append("本格无对白。")
        visible = {identity(f["character"]): f["character"] for f in panel["figures"]} if with_guide and editable else {}
        for index, line in enumerate(dialogue, 1):
            direction = "竖排" if line["direction"] == "vertical" else "横排"
            speaker = line["speaker"] or "旁白或音效"
            if editable:
                number = f"{ordinal}.{index} " if with_guide else ""
                if with_guide:
                    speaker = visible.get(identity(line["speaker"]))
                if not speaker:
                    result.append(f"{number}在 {line['box']} 留一个{direction}的无尾空白框。")
                else:
                    result.append(f"{number}给「{speaker}」在 {line['box']} 留一个{direction}的空白气泡。")
            else:
                text = f"「{speaker}」的{direction}文字，逐字写一次：「{line['text']}」"
                if len(dialogue) > 1:
                    position = (
                        f"先读，靠画格{first_side}上方" if index == 1
                        else f"接在上句后，同排时放在上一气泡{next_side}边"
                    )
                    text = f"第 {index} 个气泡（{position}）：{text}"
                result.append(text)
    return "\n".join(result)
