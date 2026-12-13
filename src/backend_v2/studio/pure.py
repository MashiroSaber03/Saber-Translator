"""Dependency-light Character Studio document and runtime functions.

This module is independent from Worker-only Manga Insight implementations so
the API import graph stays dependency-light.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


def summary_context(blocks: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Keep previous summaries separate from the exchanges being summarized."""
    return {
        "messageId": "summary-context",
        "role": "system",
        "content": "已有会话摘要（发生在新增对话之前，从旧到新）：\n"
                   + "\n\n".join(block["summary"] for block in blocks),
    }


def create_empty_document(book_id: str, *, title: str = "新角色") -> dict[str, Any]:
    return {
        "bookId": book_id,
        "origin": {"type": "manual", "source_character": None},
        "status": {
            "is_favorite": False,
            "frozen_sections": [],
            "last_diagnostics": None,
            "last_validated_at": None,
        },
        "meta": {"title": title, "tags": []},
        "identity": {
            "name": title,
            "aliases": [],
            "description": "",
            "personality": "",
            "scenario": "",
        },
        "coreMessages": {
            "first_message": "",
            "message_example": "",
            "alternate_greetings": [],
            "system_prompt": "",
            "post_history_instructions": "",
            "creator_notes": "",
            "character_version": "2.0.0",
        },
        "lorebook": {"name": f"{title} 世界书", "entries": []},
        "regexScripts": [],
        "stateTasks": [],
        "exportArtifacts": {},
    }


UNBOUND_NAME = "未命名角色"
_PERSONALITY = json.loads((Path(__file__).parents[2] / "shared/studio_personality.json").read_text("utf-8"))
CORE_FACETS = tuple(_PERSONALITY["core"])
PERSONALITY_FACETS = {key: label for group in _PERSONALITY.values() for key, label in group.items()}


def card_design(value: object) -> dict[str, Any]:
    """Optional creation settings. Old cards have no design and keep their own instructions."""
    raw = _exact_object(
        value,
        allowed={"kind", "nameMode", "setting", "playerRole", "direction", "usePages", "facets"},
        required={"kind"},
        label="角色卡生成设置",
    )
    kind = raw["kind"]
    naming = raw.get("nameMode", "original")
    if kind not in ("story", "personality"):
        raise ValueError("请选择剧情角色卡或人格角色卡")
    if naming not in ("original", "custom", "unbound") or (kind == "story" and naming != "original"):
        raise ValueError("角色卡命名方式无效")
    design = {
        "kind": kind,
        "nameMode": naming,
        "setting": _string(raw.get("setting", ""), "故事起点").strip(),
        "playerRole": _string(raw.get("playerRole", ""), "用户身份").strip(),
        "direction": _string(raw.get("direction", ""), "创作要求").strip(),
        "usePages": _boolean(raw.get("usePages", True), "查阅原作"),
    }
    if kind == "personality":
        facets = _string_array(raw.get("facets", list(CORE_FACETS)), "人格提取范围")
        if not facets or len(set(facets)) != len(facets) or set(facets).difference(PERSONALITY_FACETS):
            raise ValueError("请至少选择一项有效的人格特征，且不要重复选择")
        design["facets"] = [key for key in PERSONALITY_FACETS if key in facets]
    elif "facets" in raw:
        raise ValueError("只有人格卡可以配置提取范围")
    return design


def render_names(text: str, identity: Mapping[str, Any], *, user: str = "你") -> str:
    # Only resolve the two portable role names. Never evaluate imported scripts.
    name = identity["name"]
    if name == UNBOUND_NAME and identity.get("design", {}).get("nameMode") == "unbound":
        name = "我"
    names = {"char": name, "user": user}
    return re.sub(r"\{\{(char|user)\}\}", lambda m: names[m[1].lower()], text, flags=re.I)


def select_provider_section(
    config: Mapping[str, Any],
    *,
    prefer_vlm: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Return the single provider section a Studio request will use."""

    primary_name = "vlm" if prefer_vlm else "chat"
    fallback_name = "chat" if prefer_vlm else "vlm"
    primary = _provider_section(config, primary_name)
    fallback = _provider_section(config, fallback_name)
    if primary.get("provider") or not fallback.get("provider"):
        return primary_name, primary
    return fallback_name, fallback


def validate_current_document(
    document: Mapping[str, Any],
    *,
    book_id: str,
    title: str | None = None,
) -> dict[str, Any]:
    raw = _exact_object(
        document,
        allowed={
            "bookId",
            "title",
            "origin",
            "status",
            "meta",
            "identity",
            "coreMessages",
            "lorebook",
            "regexScripts",
            "stateTasks",
            "exportArtifacts",
            "id",
            "revision",
            "avatarAssetId",
            "avatarUrl",
            "createdAt",
            "updatedAt",
        },
        required={
            "origin",
            "status",
            "meta",
            "identity",
            "coreMessages",
            "lorebook",
            "regexScripts",
            "stateTasks",
            "exportArtifacts",
        },
        label="Studio document",
    )
    if "bookId" in raw and _required_string(
        raw["bookId"],
        "Studio document bookId",
    ) != book_id:
        raise ValueError("Studio document bookId does not match its book")
    if "id" in raw:
        _required_string(raw["id"], "Studio document id")
    if "revision" in raw:
        _integer(raw["revision"], "Studio document revision", minimum=1)
    if "avatarAssetId" in raw:
        _nullable_string(raw["avatarAssetId"], "Studio document avatarAssetId")
    if "avatarUrl" in raw:
        _nullable_string(raw["avatarUrl"], "Studio document avatarUrl")
    for field in ("createdAt", "updatedAt"):
        if field in raw:
            _date_string(raw[field], f"Studio document {field}")

    origin = _exact_object(
        raw["origin"],
        allowed={"type", "source_character"},
        required={"type", "source_character"},
        label="Studio document origin",
    )
    origin_type = _required_string(
        origin["type"],
        "Studio document origin.type",
    )
    if origin_type not in {"analysis", "manual", "imported"}:
        raise ValueError("Studio document origin.type is invalid")

    status = _exact_object(
        raw["status"],
        allowed={
            "is_favorite",
            "frozen_sections",
            "last_diagnostics",
            "last_validated_at",
        },
        required={
            "is_favorite",
            "frozen_sections",
            "last_diagnostics",
            "last_validated_at",
        },
        label="Studio document status",
    )
    frozen_sections = _string_array(
        status["frozen_sections"],
        "Studio document status.frozen_sections",
    )
    allowed_frozen = {
        "identity",
        "greetings",
        "lorebook",
        "regex",
        "state-tasks",
    }
    if any(value not in allowed_frozen for value in frozen_sections):
        raise ValueError("Studio document frozen_sections contains an invalid value")
    diagnostics = (
        None
        if status["last_diagnostics"] is None
        else _current_diagnostics(status["last_diagnostics"])
    )
    validated_at = (
        None
        if status["last_validated_at"] is None
        else _date_string(
            status["last_validated_at"],
            "Studio document status.last_validated_at",
        )
    )

    meta = _exact_object(
        raw["meta"],
        allowed={"title", "tags"},
        required={"title", "tags"},
        label="Studio document meta",
    )
    identity = _exact_object(
        raw["identity"],
        allowed={"name", "aliases", "description", "personality", "scenario", "design"},
        required={"name", "aliases", "description", "personality", "scenario"},
        label="Studio document identity",
    )
    identity_name = _required_string(
        identity["name"],
        "Studio document identity.name",
    )
    meta_title = _required_string(meta["title"], "Studio document meta.title")
    raw_title = (
        _required_string(raw["title"], "Studio document title")
        if "title" in raw
        else identity_name
    )
    explicit_title = (
        _required_string(title, "Studio document title")
        if title is not None
        else identity_name
    )
    if len({identity_name, meta_title, raw_title, explicit_title}) != 1:
        raise ValueError(
            "title, meta.title and identity.name must agree"
        )

    core = _exact_object(
        raw["coreMessages"],
        allowed={
            "first_message",
            "message_example",
            "alternate_greetings",
            "system_prompt",
            "post_history_instructions",
            "creator_notes",
            "character_version",
        },
        required={
            "first_message",
            "message_example",
            "alternate_greetings",
            "system_prompt",
            "post_history_instructions",
            "creator_notes",
            "character_version",
        },
        label="Studio document coreMessages",
    )
    lorebook = _exact_object(
        raw["lorebook"],
        allowed={"name", "entries"},
        required={"name", "entries"},
        label="Studio document lorebook",
    )

    return {
        "bookId": book_id,
        "title": identity_name,
        "origin": {
            "type": origin_type,
            "source_character": _nullable_string(
                origin["source_character"],
                "Studio document origin.source_character",
            ),
        },
        "status": {
            "is_favorite": _boolean(
                status["is_favorite"],
                "Studio document status.is_favorite",
            ),
            "frozen_sections": frozen_sections,
            "last_diagnostics": diagnostics,
            "last_validated_at": validated_at,
        },
        "meta": {
            "title": identity_name,
            "tags": _string_array(meta["tags"], "Studio document meta.tags"),
        },
        "identity": {
            "name": identity_name,
            **({"design": card_design(identity["design"])} if "design" in identity else {}),
            "aliases": _string_array(
                identity["aliases"],
                "Studio document identity.aliases",
            ),
            "description": _string(
                identity["description"],
                "Studio document identity.description",
            ),
            "personality": _string(
                identity["personality"],
                "Studio document identity.personality",
            ),
            "scenario": _string(
                identity["scenario"],
                "Studio document identity.scenario",
            ),
        },
        "coreMessages": {
            "first_message": _string(
                core["first_message"],
                "Studio document coreMessages.first_message",
            ),
            "message_example": _string(
                core["message_example"],
                "Studio document coreMessages.message_example",
            ),
            "alternate_greetings": _string_array(
                core["alternate_greetings"],
                "Studio document coreMessages.alternate_greetings",
            ),
            "system_prompt": _string(
                core["system_prompt"],
                "Studio document coreMessages.system_prompt",
            ),
            "post_history_instructions": _string(
                core["post_history_instructions"],
                "Studio document coreMessages.post_history_instructions",
            ),
            "creator_notes": _string(
                core["creator_notes"],
                "Studio document coreMessages.creator_notes",
            ),
            "character_version": _string(
                core["character_version"],
                "Studio document coreMessages.character_version",
            ),
        },
        "lorebook": {
            "name": _string(lorebook["name"], "Studio document lorebook.name"),
            "entries": _current_entries(lorebook["entries"]),
        },
        "regexScripts": _current_regex_scripts(raw["regexScripts"]),
        "stateTasks": _current_state_tasks(raw["stateTasks"]),
        "exportArtifacts": deepcopy(
            _mapping_value(
                raw["exportArtifacts"],
                "Studio document exportArtifacts",
            )
        ),
    }


def _exact_object(
    value: object,
    *,
    allowed: set[str],
    required: set[str],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    result = dict(value)
    if not required.issubset(result) or not set(result).issubset(allowed):
        raise ValueError(f"{label} fields are invalid")
    return result


def _mapping_value(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _required_string(value: object, label: str) -> str:
    result = _string(value, label)
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def _nullable_string(value: object, label: str) -> str | None:
    return None if value is None else _string(value, label)


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _integer(value: object, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return value


def _string_array(value: object, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a string array")
    return [_string(item, f"{label}[{index}]") for index, item in enumerate(value)]


def _date_string(value: object, label: str) -> str:
    rendered = _required_string(value, label)
    parsed = rendered[:-1] + "+00:00" if rendered.endswith("Z") else rendered
    try:
        datetime.fromisoformat(parsed)
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO timestamp") from exc
    return rendered


def _current_diagnostics(value: object) -> dict[str, Any]:
    diagnostics = _exact_object(
        value,
        allowed={"valid", "errors", "warnings", "checks"},
        required={"valid", "errors", "warnings", "checks"},
        label="Studio document diagnostics",
    )
    checks = _exact_object(
        diagnostics["checks"],
        allowed={"document", "v3_export", "v2_export"},
        required={"document", "v3_export", "v2_export"},
        label="Studio document diagnostics.checks",
    )
    return {
        "valid": _boolean(
            diagnostics["valid"],
            "Studio document diagnostics.valid",
        ),
        "errors": _string_array(
            diagnostics["errors"],
            "Studio document diagnostics.errors",
        ),
        "warnings": _string_array(
            diagnostics["warnings"],
            "Studio document diagnostics.warnings",
        ),
        "checks": {
            key: _boolean(
                checks[key],
                f"Studio document diagnostics.checks.{key}",
            )
            for key in ("document", "v3_export", "v2_export")
        },
    }


def _current_entries(value: object, *, label: str = "Studio lorebook entries") -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return [
        _current_entry(item, label=f"{label}[{index}]")
        for index, item in enumerate(value)
    ]


_MATCH_FLAGS = {
    "match_persona_description", "match_character_description", "match_character_personality",
    "match_character_depth_prompt", "match_scenario",
}


def _current_entry(value: object, *, label: str) -> dict[str, Any]:
    optional = _MATCH_FLAGS | {"secondary_keys", "probability", "prevent_recursion", "use_regex"}
    required = {
        "id",
        "comment",
        "keys",
        "content",
        "enabled",
        "constant",
        "selective",
        "priority",
        "position",
        "depth",
        "children",
    }
    entry = _exact_object(
        value,
        allowed=required | optional,
        required=required,
        label=label,
    )
    result: dict[str, Any] = {
        "id": _required_string(entry["id"], f"{label}.id"),
        "comment": _string(entry["comment"], f"{label}.comment"),
        "keys": _string_array(entry["keys"], f"{label}.keys"),
        "content": _string(entry["content"], f"{label}.content"),
        "enabled": _boolean(entry["enabled"], f"{label}.enabled"),
        "constant": _boolean(entry["constant"], f"{label}.constant"),
        "selective": _boolean(entry["selective"], f"{label}.selective"),
        "priority": _integer(entry["priority"], f"{label}.priority"),
        "position": _required_string(entry["position"], f"{label}.position"),
        "depth": _integer(entry["depth"], f"{label}.depth", minimum=0),
        "children": _current_entries(
            entry["children"],
            label=f"{label}.children",
        ),
    }
    if "secondary_keys" in entry:
        result["secondary_keys"] = _string_array(
            entry["secondary_keys"],
            f"{label}.secondary_keys",
        )
    if "probability" in entry:
        probability = _integer(
            entry["probability"],
            f"{label}.probability",
            minimum=0,
        )
        if probability > 100:
            raise ValueError(f"{label}.probability must not exceed 100")
        result["probability"] = probability
    for key in optional - {"secondary_keys", "probability"}:
        if key in entry:
            result[key] = _boolean(entry[key], f"{label}.{key}")
    return result


def _current_regex_scripts(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("Studio document regexScripts must be an array")
    result = []
    fields = {
        "id",
        "scriptName",
        "findRegex",
        "replaceString",
        "placement",
        "markdownOnly",
        "promptOnly",
        "runOnEdit",
        "disabled",
    }
    for index, raw in enumerate(value):
        label = f"Studio document regexScripts[{index}]"
        script = _exact_object(
            raw,
            allowed=fields,
            required=fields,
            label=label,
        )
        placement = script["placement"]
        if not isinstance(placement, list):
            raise ValueError(f"{label}.placement must be an integer array")
        result.append(
            {
                "id": _required_string(script["id"], f"{label}.id"),
                "scriptName": _string(
                    script["scriptName"],
                    f"{label}.scriptName",
                ),
                "findRegex": _string(
                    script["findRegex"],
                    f"{label}.findRegex",
                ),
                "replaceString": _string(
                    script["replaceString"],
                    f"{label}.replaceString",
                ),
                "placement": [
                    _integer(item, f"{label}.placement[{item_index}]")
                    for item_index, item in enumerate(placement)
                ],
                **{
                    key: _boolean(script[key], f"{label}.{key}")
                    for key in (
                        "markdownOnly",
                        "promptOnly",
                        "runOnEdit",
                        "disabled",
                    )
                },
            }
        )
    return result


def _current_state_tasks(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("Studio document stateTasks must be an array")
    result = []
    fields = {"id", "name", "triggerTiming", "interval", "commands", "disabled"}
    for index, raw in enumerate(value):
        label = f"Studio document stateTasks[{index}]"
        task = _exact_object(
            raw,
            allowed=fields,
            required=fields,
            label=label,
        )
        result.append(
            {
                "id": _required_string(task["id"], f"{label}.id"),
                "name": _string(task["name"], f"{label}.name"),
                "triggerTiming": _string(
                    task["triggerTiming"],
                    f"{label}.triggerTiming",
                ),
                "interval": _integer(task["interval"], f"{label}.interval"),
                "commands": _string(task["commands"], f"{label}.commands"),
                "disabled": _boolean(task["disabled"], f"{label}.disabled"),
            }
        )
    return result


def build_export_bundle(document: Mapping[str, Any]) -> dict[str, Any]:
    book_id = _required_string(
        document.get("bookId"),
        "Studio document bookId",
    )
    doc = validate_current_document(document, book_id=book_id)
    identity = doc["identity"]
    core = doc["coreMessages"]
    lorebook = doc["lorebook"]
    entries = _book_entries(lorebook["entries"], player_triggers="design" in identity)
    default_book_name = f"{identity['name']} 世界书"
    book_name = lorebook["name"].strip() or default_book_name
    saber = {"aliases": identity["aliases"]}
    if design := identity.get("design"):
        # Export the play mode, not the original character or the user's drafting notes.
        saber["design"] = {key: design[key] for key in ("kind", "nameMode", "facets") if key in design}
    shared = {
        "name": identity["name"],
        "description": identity["description"],
        "personality": identity["personality"],
        "scenario": identity["scenario"],
        "first_mes": core["first_message"],
        "mes_example": core["message_example"],
        "creator_notes": core["creator_notes"],
        "system_prompt": core["system_prompt"],
        "post_history_instructions": core["post_history_instructions"],
        "alternate_greetings": core["alternate_greetings"],
        "tags": doc["meta"]["tags"],
        "creator": "Saber Translator",
        "character_version": core["character_version"],
        "extensions": {
            "fav": doc["status"]["is_favorite"],
            "saber": saber,
            "regex_scripts": deepcopy(doc["regexScripts"]),
            "xiaobaix-tasks": {
                "tasks": deepcopy(doc["stateTasks"])
            },
        },
    }
    if entries:
        shared["extensions"]["world"] = book_name
    if entries or book_name != default_book_name:
        shared["character_book"] = {"name": book_name, "entries": entries, "extensions": {}}
    return {
        "document": doc,
        "v3": {
            "spec": "chara_card_v3", "spec_version": "3.0", "name": identity["name"],
            "data": {**shared, "group_only_greetings": []},
        },
        "v2": {
            "spec": "chara_card_v2", "spec_version": "2.0", "data": shared,
        },
        "worldbook": {
            "name": book_name,
            "entries": {str(item["id"]): _standalone_entry(item) for item in entries},
        },
    }


def import_document_payload(
    book_id: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    raw_spec = payload.get("spec")
    if raw_spec is not None and not isinstance(raw_spec, str):
        raise ValueError("Studio import spec must be a string")
    spec = raw_spec.lower() if raw_spec is not None else ""
    if spec in {"chara_card_v2", "chara_card_v3"}:
        data = _external_object(payload, "data", label="Studio card data")
        name = _external_name(
            (data, "name", "Studio card data.name"),
            (payload, "name", "Studio card name"),
            fallback="导入角色",
        )
        doc = create_empty_document(book_id, title=name)
        doc["origin"]["type"] = "imported"
        doc["identity"].update(
            {
                "name": name,
                "description": _external_string(
                    data,
                    "description",
                    label="Studio card description",
                ),
                "personality": _external_string(
                    data,
                    "personality",
                    label="Studio card personality",
                ),
                "scenario": _external_string(
                    data,
                    "scenario",
                    label="Studio card scenario",
                ),
            }
        )
        doc["coreMessages"].update(
            {
                "first_message": _external_string(
                    data,
                    "first_mes",
                    label="Studio card first_mes",
                ),
                "message_example": _external_string(
                    data,
                    "mes_example",
                    label="Studio card mes_example",
                ),
                "alternate_greetings": _external_string_array(
                    data,
                    "alternate_greetings",
                    label="Studio card alternate_greetings",
                ),
                "system_prompt": _external_string(
                    data,
                    "system_prompt",
                    label="Studio card system_prompt",
                ),
                "post_history_instructions": _external_string(
                    data,
                    "post_history_instructions",
                    label="Studio card post_history_instructions",
                ),
                "creator_notes": _external_string(
                    data,
                    "creator_notes",
                    label="Studio card creator_notes",
                ),
                "character_version": _external_string(
                    data,
                    "character_version",
                    label="Studio card character_version",
                    default="2.0.0",
                ),
            }
        )
        doc["meta"]["tags"] = _external_string_array(
            data,
            "tags",
            label="Studio card tags",
        )
        extensions = _external_object(
            data,
            "extensions",
            label="Studio card extensions",
            required=False,
        )
        saber = _external_object(
            extensions, "saber", label="Studio card extensions.saber", required=False,
        )
        if "design" in saber:
            doc["identity"]["design"] = card_design(saber["design"])
        doc["identity"]["aliases"] = _external_string_array(
            saber, "aliases", label="Studio card extensions.saber.aliases",
        )
        doc["status"]["is_favorite"] = _external_boolean(
            extensions,
            "fav",
            label="Studio card extensions.fav",
        )
        doc["regexScripts"] = _external_regex_scripts(
            extensions.get("regex_scripts")
        )
        task_extension = _external_object(
            extensions,
            "xiaobaix-tasks",
            label="Studio card xiaobaix-tasks",
            required=False,
        )
        doc["stateTasks"] = _external_state_tasks(
            task_extension.get("tasks")
        )
        book = _external_object(
            data,
            "character_book",
            label="Studio card character_book",
            required=False,
        )
        doc["lorebook"] = {
            "name": _external_name(
                (book, "name", "Studio card character_book.name"),
                fallback=f"{name} 世界书",
            ),
            "entries": _import_entries(book.get("entries")),
        }
        return validate_current_document(doc, book_id=book_id)
    if "entries" in payload:
        name = _external_name(
            (payload, "name", "Studio worldbook name"),
            fallback="导入世界书",
        )
        doc = create_empty_document(book_id, title=name)
        doc["origin"]["type"] = "imported"
        doc["lorebook"] = {
            "name": name,
            "entries": _import_entries(payload.get("entries")),
        }
        return validate_current_document(doc, book_id=book_id)
    raise ValueError("unable to recognize Studio import format")


def build_diagnostics_report(document: Mapping[str, Any]) -> dict[str, Any]:
    book_id = _required_string(
        document.get("bookId"),
        "Studio document bookId",
    )
    doc = validate_current_document(document, book_id=book_id)
    errors: list[str] = []
    warnings: list[str] = []
    if not doc["coreMessages"]["first_message"].strip():
        warnings.append("coreMessages.first_message 为空")
    for index, script in enumerate(doc["regexScripts"]):
        pattern = script["findRegex"]
        try:
            re.compile(pattern)
        except re.error as exc:
            errors.append(f"regexScripts[{index}] 正则非法: {exc}")
    for index, entry in enumerate(flatten_entries(doc["lorebook"]["entries"])):
        if not entry["constant"] and not entry["keys"]:
            errors.append(f"lorebook.entries[{index}].keys 必须为非空数组")
    allowed_task_events = {
        "initialization",
        "message_received",
        "message_sent",
    }
    for index, task in enumerate(doc["stateTasks"]):
        if not task["name"].strip():
            errors.append(f"stateTasks[{index}].name 不能为空")
        trigger = task["triggerTiming"]
        if trigger not in allowed_task_events:
            errors.append(
                f"stateTasks[{index}].triggerTiming 不支持值: {trigger}"
            )
        if task["interval"] < 0:
            errors.append(f"stateTasks[{index}].interval 不能为负数")
        commands = task["commands"]
        if not commands.strip():
            errors.append(f"stateTasks[{index}].commands 不能为空")
        if "<<taskjs>>" in commands and "<</taskjs>>" not in commands:
            errors.append(f"stateTasks[{index}] 缺少 <</taskjs>> 结束标记")
    bundle = build_export_bundle(doc)
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "checks": {
            "document": not errors,
            "v3_export": bundle["v3"]["spec"] == "chara_card_v3",
            "v2_export": bundle["v2"]["spec"] == "chara_card_v2",
        },
    }


def apply_regex_scripts(
    text: str,
    scripts: list[Mapping[str, Any]],
    placement: int,
    *,
    respect_run_on_edit: bool = False,
) -> tuple[str, str, list[dict[str, Any]]]:
    visible = text
    prompt = text
    hits: list[dict[str, Any]] = []
    for script in scripts:
        if script["disabled"]:
            continue
        if respect_run_on_edit and not script["runOnEdit"]:
            continue
        placements = script["placement"]
        if placement not in placements:
            continue
        pattern = script["findRegex"]
        if not pattern:
            continue
        try:
            regex = re.compile(pattern)
        except re.error:
            continue
        replacement = script["replaceString"]
        if regex.search(visible) or regex.search(prompt):
            hits.append(
                {
                    "type": "regex",
                    "scriptName": script["scriptName"],
                    "pattern": pattern,
                }
            )
        if script["promptOnly"]:
            prompt = regex.sub(replacement, prompt)
        elif script["markdownOnly"]:
            visible = regex.sub(replacement, visible)
        else:
            visible = regex.sub(replacement, visible)
            prompt = regex.sub(replacement, prompt)
    return visible, prompt, hits


def match_lorebook(
    entries: list[Mapping[str, Any]],
    text: str,
    *,
    identity: Mapping[str, Any] | None = None,
    depth_prompt: str = "",
    action: str | None = None,
    last_reply: str = "",
    budget: int = 3200,
) -> list[dict[str, Any]]:
    """Resolve recent dialogue first, then links from entries that allow recursion."""
    identity = identity or {}
    fields = {
        "match_character_description": identity.get("description", ""),
        "match_character_personality": identity.get("personality", ""),
        "match_character_depth_prompt": depth_prompt,
        "match_scenario": identity.get("scenario", ""),
        "match_persona_description": identity.get("design", {}).get("playerRole", ""),
    }
    pending = [entry for entry in flatten_entries(entries) if entry["enabled"]]
    pending.sort(key=lambda entry: (entry["constant"], entry["priority"]), reverse=True)
    matched = []
    # Never split an entry halfway through a condition or discard a pinned rule.
    for _ in range(3):
        remaining, links = [], []
        for entry in pending:
            if not entry["constant"] and len(entry["content"]) > budget:
                continue
            scan = "\n".join([text, *(value for flag, value in fields.items() if entry.get(flag))])
            regex = entry.get("use_regex", False)
            keys = entry["keys"]
            secondary = entry.get("secondary_keys", [])
            if not entry["constant"]:
                primary_hit = _matches(scan, keys, regex)
                if secondary:
                    secondary_hit = _matches(action if action is not None else scan, secondary, regex)
                    # A reply can supply the object of "let me inspect it", never the player's action.
                    if entry["selective"] and secondary_hit and last_reply and not primary_hit:
                        primary_hit = _matches(last_reply, keys, regex)
                    hit = primary_hit and secondary_hit if entry["selective"] else primary_hit or secondary_hit
                else:
                    hit = primary_hit
                if not hit:
                    remaining.append(entry)
                    continue
            if not _probability(entry, text):
                continue
            matched.append(entry)
            budget -= len(entry["content"])
            if not entry.get("prevent_recursion", True):
                links.append(entry["content"])
        if not remaining or not links:
            break
        pending = remaining
        text += "\n" + "\n".join(links)
    return sort_lorebook_hits(matched)


def sort_lorebook_hits(entries: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    order = {"before_char": 0, "at_depth": 1, "after_char": 2}
    return sorted(
        (dict(entry) for entry in entries),
        key=lambda entry: (
            order.get(entry["position"], 1),
            -entry["priority"],
            entry["comment"],
        ),
    )


def run_state_tasks(
    session: dict[str, Any],
    tasks: list[Mapping[str, Any]],
    *,
    event: str,
) -> list[dict[str, Any]]:
    runtime = session.setdefault("_runtime", {})
    counts = runtime.setdefault("event_counts", {})
    previous_count = counts.get(event, 0)
    if isinstance(previous_count, bool) or not isinstance(previous_count, int):
        raise ValueError("Studio runtime event count must be an integer")
    if event != "initialization":
        counts[event] = previous_count + 1
    current_count = counts.get(event, 0)
    logs: list[dict[str, Any]] = []
    for task in tasks:
        if task["disabled"] or task["triggerTiming"] != event:
            continue
        interval = task["interval"]
        if (
            event != "initialization"
            and interval > 1
            and current_count % interval
        ):
            continue
        variables = dict(session.setdefault("variables", {}))
        try:
            _execute_task_commands(task["commands"], variables)
        except ValueError as exc:
            logs.append({"type": "task_error", "name": task["name"], "message": str(exc)})
            continue
        session["variables"].update(variables)
        logs.append(
            {
                "type": "task",
                "name": task["name"],
                "event": event,
                "interval": interval,
            }
        )
    return logs


def _execute_task_commands(commands: str, variables: dict[str, Any]) -> None:
    executed = False
    for raw in commands.splitlines():
        line = raw.strip()
        if not line or line in {"<<taskjs>>", "<</taskjs>>"}:
            continue
        # 已有任务使用这个固定包装；只提取指令，不执行 JavaScript。
        wrapped = re.fullmatch(r"(?:await\s+)?STscript\(([\"'])(.*?)\1\);?", line)
        if wrapped:
            line = wrapped.group(2)
        match = re.fullmatch(r"/(setvar|addvar)\s+key=([A-Za-z0-9_\-.]+)\s+(.+)", line)
        if not match:
            raise ValueError(f"不支持的状态指令：{line}。支持 /setvar 和 /addvar。")
        command, key, value = match.groups()
        if value[:1] in {"'", '"'} and value[-1:] == value[:1]:
            value = value[1:-1]
        if command == "addvar":
            try:
                amount = Decimal(value)
                current = Decimal(str(variables.get(key, "0")))
                result = current + amount
            except InvalidOperation as exc:
                raise ValueError(f"变量 {key} 和增量必须是数字") from exc
            if not result.is_finite():
                raise ValueError(f"变量 {key} 和增量必须是有限数字")
            value = format(result, "f")
        variables[key] = value
        executed = True
    if not executed:
        raise ValueError("任务没有可执行的状态指令")


def _provider_section(
    config: Mapping[str, Any],
    name: str,
) -> dict[str, Any]:
    value = config.get(name)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Studio provider section {name} must be an object")
    return dict(value)


def flatten_entries(entries: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for entry in entries:
        result.append(dict(entry))
        result.extend(flatten_entries(entry["children"]))
    return result


_POSITIONS = {"before_char": 0, "after_char": 1, "at_depth": 4}


def _book_entries(entries, *, player_triggers=False):
    """Character books are flat. Preserve the editor tree by referencing earlier rows."""
    result = []

    def append(entry, parent=None):
        uid = len(result)
        extensions = {
            # SillyTavern sets use_regex on every exported entry, including literal keys.
            "saber": {"id": entry["id"], "parent": parent, "use_regex": entry.get("use_regex", False)},
            "position": _POSITIONS.get(entry["position"], 0),
            "depth": entry["depth"],
            "probability": entry.get("probability", 100),
            "prevent_recursion": entry.get("prevent_recursion", True),
            **{k: v for k, v in entry.items() if k.startswith("match_")},
        }
        # Tavern scans both speakers. Restrict conditional entries to the current
        # user turn so the character's last reply cannot re-activate an old event.
        if player_triggers and not entry["constant"]:
            extensions["scan_depth"] = 1
        result.append({
            "id": uid,
            "keys": entry["keys"],
            "secondary_keys": entry.get("secondary_keys", []),
            "comment": entry["comment"],
            "content": entry["content"],
            "constant": entry["constant"],
            "selective": entry["selective"],
            "insertion_order": entry["priority"],
            "enabled": entry["enabled"],
            "position": "before_char" if entry["position"] == "before_char" else "after_char",
            "use_regex": entry.get("use_regex", False),
            "extensions": extensions,
        })
        for child in entry["children"]:
            append(child, uid)

    for entry in entries:
        append(entry)
    return result


def _standalone_entry(item):
    # SillyTavern's independent world files use its own representation.
    ext = item["extensions"]
    return {
        "uid": item["id"], "key": item["keys"], "keysecondary": item["secondary_keys"],
        "order": item["insertion_order"], "disable": not item["enabled"],
        "comment": item["comment"], "content": item["content"],
        "constant": item["constant"], "selective": item["selective"],
        "position": ext["position"], "depth": ext["depth"], "probability": ext["probability"],
        "preventRecursion": ext["prevent_recursion"], "useProbability": True,
        "scanDepth": ext.get("scan_depth"),
        "use_regex": item["use_regex"], "extensions": ext,
    }


def _external_name(
    *candidates: tuple[Mapping[str, Any], str, str],
    fallback: str,
) -> str:
    for source, field, label in candidates:
        value = source.get(field)
        if value is None:
            continue
        rendered = _string(value, label).strip()
        if rendered:
            return rendered
    return fallback


def _external_object(
    source: Mapping[str, Any],
    field: str,
    *,
    label: str,
    required: bool = True,
) -> dict[str, Any]:
    if field not in source or source[field] is None:
        if required:
            raise ValueError(f"{label} must be an object")
        return {}
    return dict(_mapping_value(source[field], label))


def _external_string(
    source: Mapping[str, Any],
    field: str,
    *,
    label: str,
    default: str = "",
) -> str:
    value = source.get(field)
    return default if value is None else _string(value, label)


def _external_string_array(
    source: Mapping[str, Any],
    field: str,
    *,
    label: str,
) -> list[str]:
    value = source.get(field)
    return [] if value is None else _string_array(value, label)


def _external_boolean(
    source: Mapping[str, Any],
    field: str,
    *,
    label: str,
    default: bool = False,
) -> bool:
    value = source.get(field)
    return default if value is None else _boolean(value, label)


def _external_alias(
    source: Mapping[str, Any],
    *fields: str,
    label: str,
    default: object,
) -> object:
    present = [field for field in fields if source.get(field) is not None]
    if not present:
        return default
    value = source[present[0]]
    if any(source[field] != value for field in present[1:]):
        raise ValueError(f"{label} aliases disagree")
    return value


def _external_regex_scripts(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Studio card regex_scripts must be an array")
    result = []
    for index, raw in enumerate(value):
        label = f"Studio card regex_scripts[{index}]"
        script = dict(_mapping_value(raw, label))
        placement = _external_alias(
            script,
            "placement",
            label=f"{label}.placement",
            default=[2],
        )
        if not isinstance(placement, list):
            raise ValueError(f"{label}.placement must be an integer array")
        result.append(
            {
                "id": _string(
                    _external_alias(
                        script,
                        "id",
                        label=f"{label}.id",
                        default=f"regex_{index}",
                    ),
                    f"{label}.id",
                ),
                "scriptName": _string(
                    _external_alias(
                        script,
                        "scriptName",
                        "script_name",
                        label=f"{label}.scriptName",
                        default="",
                    ),
                    f"{label}.scriptName",
                ),
                "findRegex": _string(
                    _external_alias(
                        script,
                        "findRegex",
                        "find_regex",
                        label=f"{label}.findRegex",
                        default="",
                    ),
                    f"{label}.findRegex",
                ),
                "replaceString": _string(
                    _external_alias(
                        script,
                        "replaceString",
                        "replace_string",
                        label=f"{label}.replaceString",
                        default="",
                    ),
                    f"{label}.replaceString",
                ),
                "placement": [
                    _integer(item, f"{label}.placement[{item_index}]")
                    for item_index, item in enumerate(placement)
                ],
                **{
                    internal: _boolean(
                        _external_alias(
                            script,
                            internal,
                            external,
                            label=f"{label}.{internal}",
                            default=default,
                        ),
                        f"{label}.{internal}",
                    )
                    for internal, external, default in (
                        ("markdownOnly", "markdown_only", False),
                        ("promptOnly", "prompt_only", False),
                        ("runOnEdit", "run_on_edit", True),
                        ("disabled", "disabled", False),
                    )
                },
            }
        )
    return result


def _external_state_tasks(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Studio card state tasks must be an array")
    result = []
    for index, raw in enumerate(value):
        label = f"Studio card state tasks[{index}]"
        task = dict(_mapping_value(raw, label))
        result.append(
            {
                "id": _string(task.get("id", f"task_{index}"), f"{label}.id"),
                "name": _external_string(task, "name", label=f"{label}.name"),
                "triggerTiming": _string(
                    _external_alias(
                        task,
                        "triggerTiming",
                        "trigger_timing",
                        label=f"{label}.triggerTiming",
                        default="initialization",
                    ),
                    f"{label}.triggerTiming",
                ),
                "interval": _integer(
                    task.get("interval", 0),
                    f"{label}.interval",
                ),
                "commands": _external_string(
                    task,
                    "commands",
                    label=f"{label}.commands",
                ),
                "disabled": _external_boolean(
                    task,
                    "disabled",
                    label=f"{label}.disabled",
                ),
            }
        )
    return result


def _entry_values(value: object) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        items = list(value.values())
    elif isinstance(value, list):
        items = value
    else:
        raise ValueError("Studio worldbook entries must be an array or object")
    if not all(isinstance(item, Mapping) for item in items):
        raise ValueError("Studio worldbook entries must contain objects")
    return items


def _import_entries(value: object) -> list[dict[str, Any]]:
    roots = []
    seen = {}
    for index, entry in enumerate(_entry_values(value)):
        converted = _entry_internal(entry, index)
        tree = _external_object(entry.get("extensions", {}), "saber", label="Studio tree", required=False)
        if "id" in tree:
            converted["id"] = _required_string(tree["id"], "Studio worldbook entry id")
        if "use_regex" in tree:
            converted["use_regex"] = _boolean(tree["use_regex"], "Studio worldbook entry use_regex")
        uid = tree.get("parent")
        parent = seen.get(_integer(uid, "Studio entry parent")) if uid is not None else None
        (parent["children"] if parent else roots).append(converted)
        seen[entry.get("id", entry.get("uid", index))] = converted
    return roots


def _entry_internal(entry: Mapping[str, Any], index: int) -> dict[str, Any]:
    extensions = _external_object(
        entry,
        "extensions",
        label=f"Studio worldbook entries[{index}].extensions",
        required=False,
    )
    raw_id = entry.get("id", entry.get("uid", f"entry_{index}"))
    if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
        raise ValueError(f"Studio worldbook entries[{index}].id is invalid")
    enabled = (
        _boolean(
            entry["enabled"],
            f"Studio worldbook entries[{index}].enabled",
        )
        if entry.get("enabled") is not None
        else not _external_boolean(
            entry,
            "disable",
            label=f"Studio worldbook entries[{index}].disable",
        )
    )
    priority = entry.get("insertion_order", entry.get("order", entry.get("priority", 100)))
    position = extensions.get("position", entry.get("position", "before_char"))
    if isinstance(position, int):
        position = next((key for key, number in _POSITIONS.items() if number == position), "after_char")
    depth = extensions.get("depth", entry.get("depth", 4))
    probability = extensions.get(
        "probability",
        entry.get("probability", 100),
    )
    return {
        "id": str(raw_id),
        "comment": _string(
            entry.get("comment", entry.get("name", "")),
            f"Studio worldbook entries[{index}].comment",
        ),
        "keys": _string_array(
            entry.get("keys", entry.get("key", [])),
            f"Studio worldbook entries[{index}].keys",
        ),
        "secondary_keys": _string_array(
            entry.get("secondary_keys", entry.get("keysecondary", [])),
            f"Studio worldbook entries[{index}].secondary_keys",
        ),
        "content": _string(
            entry.get("content", ""),
            f"Studio worldbook entries[{index}].content",
        ),
        "enabled": enabled,
        "constant": _boolean(
            entry.get("constant", False),
            f"Studio worldbook entries[{index}].constant",
        ),
        "selective": _boolean(
            entry.get("selective", True),
            f"Studio worldbook entries[{index}].selective",
        ),
        "priority": _integer(
            priority,
            f"Studio worldbook entries[{index}].priority",
        ),
        "position": _string(
            position,
            f"Studio worldbook entries[{index}].position",
        ),
        "depth": _integer(
            depth,
            f"Studio worldbook entries[{index}].depth",
            minimum=0,
        ),
        "probability": _integer(
            probability,
            f"Studio worldbook entries[{index}].probability",
            minimum=0,
        ),
        "prevent_recursion": _boolean(
            extensions.get("prevent_recursion", entry.get("preventRecursion", True)),
            f"Studio worldbook entries[{index}].prevent_recursion",
        ),
        "use_regex": _boolean(
            entry.get("use_regex", False),
            f"Studio worldbook entries[{index}].use_regex",
        ),
        **{key: _boolean(value, key) for key, value in extensions.items() if key in _MATCH_FLAGS},
        "children": [
            _entry_internal(child, child_index)
            for child_index, child in enumerate(
                _entry_values(entry.get("children"))
            )
        ],
    }


def _matches(text: str, keys: list[str], use_regex: bool) -> bool:
    for key in keys:
        if not key.strip():
            continue
        try:
            if use_regex and re.search(key, text, re.IGNORECASE):
                return True
        except re.error:
            continue
        if not use_regex and key.lower() in text.lower():
            return True
    return False


def _probability(entry: Mapping[str, Any], text: str) -> bool:
    probability = entry.get("probability", 100)
    if probability <= 0:
        return False
    if probability >= 100:
        return True
    token = f"{entry['id']}|{text}".encode("utf-8")
    return int(hashlib.sha1(token).hexdigest()[:8], 16) % 100 < probability
