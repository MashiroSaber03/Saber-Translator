"""Resolve mutable settings into immutable, secret-free job configuration."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Iterable, Mapping

from sqlalchemy import Engine, or_, select
from sqlalchemy.engine import Connection

from src.backend_v2.auth.credential_broker import credential_reference
from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.runtime_profile import resolve_runtime_profile
from src.shared.ai_providers import get_provider_manifest
from src.shared.model_catalog import upscale_model_id
from src.backend_v2.content.translation_constraints import (
    validate_translation_constraints,
)
from src.backend_v2.settings.validation import (
    compose_editable_settings,
    insight_model_options,
    validate_book_setting_payload,
    validate_provider_setting_payload,
    validate_setting_payload,
)
from src.backend_v2.settings import online_models
from src.backend_v2.storage.database import read_transaction
from src.backend_v2.storage.defaults import image_translation_options
from src.shared.prompt_defaults import resolve_image_translation_prompt
from src.backend_v2.storage.schema import (
    app_settings,
    book_settings,
    books,
    chapters,
    browser_sessions,
    pages,
    prompts,
    provider_settings,
    translation_constraints,
)


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return dict(value)


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge(current, value)
        else:
            result[key] = deepcopy(value)
    return result


def _translation_app_row(connection: Connection) -> Mapping[str, Any]:
    row = connection.execute(
        select(app_settings.c.payload_json, app_settings.c.revision).where(
            app_settings.c.domain == "translation",
            app_settings.c.owner_user_id == effective_owner_id(),
        )
    ).mappings().one_or_none()
    if row is None:
        raise ValueError("translation settings are missing")
    return row


def _effective_translation_settings(
    app_row: Mapping[str, Any],
    chapter_row: Mapping[str, Any],
) -> dict[str, Any]:
    global_settings = compose_editable_settings("translation", json.loads(app_row["payload_json"]))
    chapter_memory_value = json.loads(chapter_row["settings_memory_json"])
    if not isinstance(chapter_memory_value, Mapping):
        raise ValueError("chapter settings memory must be an object")
    return validate_setting_payload(
        "translation",
        _deep_merge(global_settings, dict(chapter_memory_value)),
    )


def _detector_section(effective: Mapping[str, Any]) -> dict[str, Any]:
    box_expand = dict(effective["boxExpand"])
    return {
        "detector_type": effective["textDetector"],
        "min_text_block_area_percent": effective["minTextBlockAreaPercent"],
        "enable_aux_yolo_detection": effective["enableAuxYoloDetection"],
        "aux_yolo_conf_threshold": effective["auxYoloConfThreshold"],
        "aux_yolo_overlap_threshold": effective["auxYoloOverlapThreshold"],
        "enable_saber_yolo_refine": effective["enableSaberYoloRefine"],
        "saber_yolo_refine_overlap_threshold": (
            effective["saberYoloRefineOverlapThreshold"] / 100.0
        ),
        "expand_ratio": box_expand["ratio"],
        "expand_top": box_expand["top"],
        "expand_bottom": box_expand["bottom"],
        "expand_left": box_expand["left"],
        "expand_right": box_expand["right"],
    }


def _validated_provider_row(row: Mapping[str, Any]) -> dict[str, Any]:
    domain = str(row["domain"])
    provider = str(row["provider"])
    payload = validate_provider_setting_payload(
        domain,
        provider,
        json.loads(row["payload_json"]),
    )
    return {
        "payload": payload,
        "credentialVersionId": row["credential_version_id"],
        "revision": row["revision"],
    }


def _resolved_provider_rows(
    connection: Connection, rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    catalog = None
    for row in rows:
        domain, provider = str(row["domain"]), str(row["provider"])
        resolved = _validated_provider_row(row)
        model_id = resolved["payload"].pop(online_models.REFERENCE, None)
        if model_id:
            if catalog is None:
                catalog = online_models.OnlineModels(connection)
            resolved["runtimeProvider"], resolved["payload"], resolved["credentialVersionId"] = catalog.materialize(
                domain, model_id, resolved["payload"], runtime=True,
            )
            resolved["providerDisplayName"] = catalog.models[model_id].get("providerDisplayName")
        result[(domain, provider)] = resolved
    return result


def _selected_provider_row(
    connection: Connection, key: tuple[str, str],
) -> dict[tuple[str, str], dict[str, Any]]:
    rows = connection.execute(
        select(
            provider_settings.c.domain,
            provider_settings.c.provider,
            provider_settings.c.payload_json,
            provider_settings.c.credential_version_id,
            provider_settings.c.revision,
        ).where(
            provider_settings.c.domain == key[0],
            provider_settings.c.provider == key[1],
            provider_settings.c.owner_user_id == effective_owner_id(),
        )
    ).mappings()
    return _resolved_provider_rows(connection, rows)


def _frozen_openai_options(
    value: object,
    *,
    wire_format: bool,
) -> dict[str, Any]:
    options = _object(value, "OpenAI options")
    request = _object(options["request"], "OpenAI request options")
    execution = _object(options["execution"], "OpenAI execution options")
    if wire_format:
        return {
            "request": {
                "force_json_output": request["force_json_output"],
                "temperature": request["temperature"],
                "extra_body": deepcopy(request["extra_body"]),
            },
            "execution": {
                "use_stream": execution["use_stream"],
                "rpm_limit": execution["rpm_limit"],
                "transport_retries": execution["transport_retries"],
                "business_retries": execution["business_retries"],
            },
        }
    return {
        "request": {
            "force_json_output": request["forceJsonOutput"],
            "temperature": request.get("temperature"),
            "extra_body": deepcopy(dict(request.get("extraBody", {}))),
        },
        "execution": {
            "use_stream": execution["useStream"],
            "rpm_limit": execution["rpmLimit"],
            "transport_retries": execution["transportRetries"],
            "business_retries": execution["businessRetries"],
        },
    }


def _provider_payload(
    *,
    domain: str,
    selected: Mapping[str, Any],
    provider_rows: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    provider = selected["provider"]
    row = provider_rows.get((domain, provider), {})
    return _deep_merge(selected, dict(row["payload"]) if row else {})


def _browser_credential_reference(domain: str, provider: str) -> str | None:
    if not resolve_runtime_profile().browser_credentials:
        return None
    if domain == "ocr" and provider == "baidu":
        return credential_reference(domain, provider)
    try:
        requires_api_key = get_provider_manifest(provider).requires_api_key
    except ValueError:
        requires_api_key = False
    return credential_reference(domain, provider) if requires_api_key else None


def _provider_section(
    *,
    domain: str,
    payload: Mapping[str, Any],
    provider_rows: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    selector = payload["provider"]
    row = provider_rows.get((domain, selector), {})
    provider = row.get("runtimeProvider", selector)
    if provider == online_models.SLOT or online_models.is_card_id(provider):
        provider = ""
    section = {
        "provider": provider,
        "model_name": payload["modelName"],
        "custom_base_url": payload["customBaseUrl"],
    }
    if "openaiOptions" in payload:
        section["openai_options"] = _frozen_openai_options(
            payload["openaiOptions"],
            wire_format=domain in {"insight_vlm", "insight_chat"},
        )
    for source_key, target_key in {
        "translationMode": "translation_mode",
        "promptMode": "prompt_mode",
        "batchSize": "batch_size",
        "minImageSize": "min_image_size",
        "imageMaxSize": "image_max_size",
        "rpmLimit": "rpm_limit",
        "transportRetries": "transport_retries",
        "businessRetries": "business_retries",
        "timeoutSeconds": "timeout_seconds",
        "version": "version",
        "sourceLanguage": "source_language",
    }.items():
        if source_key in payload:
            section[target_key] = payload[source_key]
    prompt = payload.get("prompt")
    if prompt is not None:
        section["prompt_content"] = prompt
    credential_version_id = row.get("credentialVersionId") or (
        _browser_credential_reference(domain, str(provider))
    )
    if credential_version_id:
        section["credentialVersionId"] = credential_version_id
    return section


def _insight_provider_factory_payload(
    domain: str,
    provider: str,
) -> dict[str, Any]:
    model_type = {
        "insight_vlm": "vlm",
        "insight_chat": "chat",
        "insight_embedding": "embedding",
        "insight_reranker": "reranker",
        "insight_image_gen": "image_gen",
        "insight_image_edit": "image_gen",
    }[domain]
    model = "" if provider in {"", online_models.SLOT} else get_provider_manifest(provider).default_models.get(model_type, "")
    return {
        "modelName": model,
        "customBaseUrl": "",
        **insight_model_options(domain),
    }


_INSIGHT_LAYER_PRESETS: dict[str, tuple[dict[str, Any], ...]] = {
    "simple": (
        {"name": "批量分析", "unitsPerGroup": 5, "alignToChapter": False},
        {"name": "全书总结", "unitsPerGroup": 0, "alignToChapter": False},
    ),
    "standard": (
        {"name": "批量分析", "unitsPerGroup": 5, "alignToChapter": False},
        {"name": "段落总结", "unitsPerGroup": 5, "alignToChapter": False},
        {"name": "全书总结", "unitsPerGroup": 0, "alignToChapter": False},
    ),
    "chapter_based": (
        {"name": "批量分析", "unitsPerGroup": 5, "alignToChapter": True},
        {"name": "章节总结", "unitsPerGroup": 0, "alignToChapter": True},
        {"name": "全书总结", "unitsPerGroup": 0, "alignToChapter": False},
    ),
    "full": (
        {"name": "批量分析", "unitsPerGroup": 5, "alignToChapter": False},
        {"name": "小总结", "unitsPerGroup": 5, "alignToChapter": False},
        {"name": "章节总结", "unitsPerGroup": 0, "alignToChapter": True},
        {"name": "全书总结", "unitsPerGroup": 0, "alignToChapter": False},
    ),
}


def _insight_layers(
    preset: str,
    custom_layers: object,
) -> list[dict[str, Any]]:
    if preset == "custom":
        if not isinstance(custom_layers, list):
            raise ValueError("Insight custom layers must be an array")
        raw_layers: object = custom_layers
    else:
        try:
            raw_layers = _INSIGHT_LAYER_PRESETS[preset]
        except KeyError as exc:
            raise ValueError("Insight architecture preset is invalid") from exc
    result: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_layers):
        if not isinstance(raw, Mapping):
            raise ValueError("Insight layer definitions must be objects")
        if set(raw) != {"name", "unitsPerGroup", "alignToChapter"}:
            raise ValueError("Insight layer definition fields are invalid")
        name_value = raw["name"]
        if not isinstance(name_value, str) or not name_value.strip():
            raise ValueError("Insight layer name is required")
        name = name_value.strip()
        units = raw["unitsPerGroup"]
        if isinstance(units, bool) or not isinstance(units, int) or units < 0:
            raise ValueError("Insight layer unitsPerGroup must be a nonnegative integer")
        align = raw["alignToChapter"]
        if not isinstance(align, bool):
            raise ValueError("Insight layer alignToChapter must be boolean")
        result.append(
            {
                "index": index,
                "name": name,
                "unitsPerGroup": units,
                "alignToChapter": align,
            }
        )
    if len(result) < 2:
        raise ValueError("Insight architecture must contain at least 2 layers")
    return result


class SettingsResolver:
    """Read current backend facts once and freeze the effective task config."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def resolve_translation(
        self,
        *,
        chapter_id: str,
        command: Mapping[str, Any],
    ) -> dict[str, Any]:
        with read_transaction(self.engine) as connection:
            chapter_row = connection.execute(
                select(
                    chapters.c.book_id,
                    chapters.c.settings_memory_json,
                    chapters.c.settings_memory_revision,
                )
                .join(books, books.c.id == chapters.c.book_id)
                .where(
                    chapters.c.id == chapter_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if chapter_row is None:
                raise ValueError("chapter not found")
            if command["mode"] == "image":
                app_row = _translation_app_row(connection)
                effective = _effective_translation_settings(app_row, chapter_row)
                return self._resolve_image_translation(connection, effective, command)
            constraint_row = connection.execute(
                select(
                    translation_constraints.c.payload_json,
                    translation_constraints.c.revision,
                ).where(
                    translation_constraints.c.book_id == chapter_row["book_id"]
                )
            ).mappings().one_or_none()
            browser_book = connection.execute(select(browser_sessions.c.book_id).where(
                browser_sessions.c.chapter_id == chapter_id,
            )).scalar_one_or_none()
            if browser_book is not None:
                from src.backend_v2.browser_extension.settings import session_settings

                snapshot = session_settings(connection, str(browser_book))
                selected = next(row for row in snapshot["settings"] if row["domain"] == "translation")
                app_row = {
                    "payload_json": json.dumps(selected["payload"]),
                    "revision": selected["revision"],
                }
                chapter_row = {**chapter_row, "settings_memory_json": "{}"}
                provider_rows = {
                    (row["domain"], row["provider"]): {
                        **row,
                        "payload": validate_provider_setting_payload(
                            row["domain"], row.get("runtimeProvider", row["provider"]), row["payload"],
                        ),
                    }
                    for row in snapshot["providerSettings"]
                }
                effective_settings = selected["payload"]
                command = {**command, "executionMode": (
                    "parallel" if effective_settings["parallel"]["enabled"] else "sequential"
                )}
            else:
                app_row = _translation_app_row(connection)
                raw_provider_rows = connection.execute(
                    select(
                        provider_settings.c.domain,
                        provider_settings.c.provider,
                        provider_settings.c.payload_json,
                        provider_settings.c.credential_version_id,
                        provider_settings.c.revision,
                    ).where(
                        provider_settings.c.owner_user_id == effective_owner_id(),
                        or_(
                            provider_settings.c.domain.in_(
                                ("translation", "hq", "ai_vision_ocr", "ocr")
                            ),
                            provider_settings.c.domain.like("proofreading_%"),
                        )
                    )
                ).mappings()
                provider_rows = _resolved_provider_rows(connection, raw_provider_rows)

        if constraint_row is None:
            raise ValueError("translation constraints are missing")
        effective = _effective_translation_settings(app_row, chapter_row)
        constraints = validate_translation_constraints(
            json.loads(constraint_row["payload_json"])
        )
        mode = command["mode"]

        proofreading = dict(effective["proofreading"])
        raw_rounds = proofreading["rounds"]
        proofreading_rounds: list[dict[str, Any]] = []
        provider_revision_keys: list[tuple[str, str]] = []
        if mode == "proofread":
            if not proofreading["enabled"]:
                raise ValueError("请在设置 → 翻译服务 → AI 校对中启用校对")
            if not isinstance(raw_rounds, list) or not raw_rounds:
                raise ValueError("AI 校对至少需要一轮已保存的校对配置")
            for index, raw_round in enumerate(raw_rounds):
                selected_round = dict(raw_round)
                domain = f"proofreading_{selected_round['id']}"
                selected_round = _provider_payload(
                    domain=domain,
                    selected=selected_round,
                    provider_rows=provider_rows,
                )
                section = _provider_section(
                    domain=domain,
                    payload=selected_round,
                    provider_rows=provider_rows,
                )
                section.update(
                    {
                        "roundIndex": index,
                        "name": selected_round["name"],
                        "batchSize": selected_round["batchSize"],
                        "compress_vision_images": effective[
                            "compressVisionImages"
                        ],
                        "prompt_content": self._translation_prompt(
                            selected_round,
                            mode=mode,
                        ),
                    }
                )
                proofreading_rounds.append(section)
                provider_revision_keys.append(
                    (domain, selected_round["provider"])
                )
            translation = proofreading_rounds[0]
        else:
            domain, selected = self._translation_selection(effective, mode)
            translation = self._translation_channel(
                domain, selected, provider_rows,
                mode=mode,
            )
            if mode == "hq":
                translation["batchSize"] = translation["batch_size"]
                translation["compress_vision_images"] = effective[
                    "compressVisionImages"
                ]
            else:
                translation.update(
                    {
                        "use_textbox_prompt": effective["useTextboxPrompt"],
                        "textbox_prompt_content": effective["textboxPrompt"],
                    }
                )
            provider_revision_keys.append((domain, selected["provider"]))

        detector = _detector_section(effective)

        ocr = self._ocr_section(effective, provider_rows)
        precise_mask = dict(effective["preciseMask"])
        parallel = dict(effective["parallel"])
        inpainting = {
            "mask_dilate_size": precise_mask["dilateSize"],
            "mask_box_expand_ratio": precise_mask["boxExpandRatio"],
            "disable_resize": effective["lamaDisableResize"],
            "regional_inpainting": effective["lamaRegionalInpainting"],
        }

        provider_revisions = {
            domain: int(provider_rows.get((domain, provider), {}).get("revision", 0))
            for domain, provider in provider_revision_keys
        }
        return {
            "mode": mode,
            "executionMode": command["executionMode"],
            "deepLearningConcurrency": parallel["deepLearningLockSize"],
            "maxActiveStages": parallel["maxActiveStages"],
            "stageConcurrency": parallel["stageConcurrency"],
            "targetLanguage": effective["targetLanguage"],
            "detector": detector,
            "ocr": ocr,
            "translation": translation,
            "proofreadingRounds": proofreading_rounds,
            "removeTextWithOcr": effective["removeTextWithOcr"],
            **(
                {"upscale2x": True, "upscaleModel": effective["upscaleModel"]}
                if command.get("upscale2x") else {}
            ),
            "inpainting": inpainting,
            "render": {},
            "translationConstraints": constraints,
            "translationConstraintRevision": (
                int(constraint_row["revision"])
            ),
            "skipCompleted": command["skipCompleted"],
            "settingsSnapshot": {
                "appRevision": int(app_row["revision"]),
                "chapterMemoryRevision": int(
                    chapter_row["settings_memory_revision"]
                ),
                "translationConstraintRevision": (
                    int(constraint_row["revision"])
                ),
                "providerRevisions": provider_revisions,
            },
        }

    def resolve_current_translation_channel(
        self, connection: Connection, *, mode: str,
    ) -> dict[str, Any]:
        row = _translation_app_row(connection)
        effective = compose_editable_settings("translation", json.loads(row["payload_json"]))
        domain, selected = self._translation_selection(effective, mode)
        provider_rows = _selected_provider_row(connection, (domain, selected["provider"]))
        return self._translation_channel(domain, selected, provider_rows, mode=mode)

    @staticmethod
    def _translation_selection(
        settings: Mapping[str, Any], mode: str,
    ) -> tuple[str, Mapping[str, Any]]:
        if mode == "hq":
            return "hq", settings["hqTranslation"]
        return "translation", settings["translation"]

    def _translation_channel(
        self,
        domain: str,
        selected: Mapping[str, Any],
        provider_rows: Mapping[tuple[str, str], Mapping[str, Any]],
        *,
        mode: str,
    ) -> dict[str, Any]:
        payload = _provider_payload(domain=domain, selected=selected, provider_rows=provider_rows)
        section = _provider_section(domain=domain, payload=payload, provider_rows=provider_rows)
        if name := provider_rows.get((domain, selected["provider"]), {}).get("providerDisplayName"):
            section["providerDisplayName"] = name
        section["prompt_content"] = self._translation_prompt(payload, mode=mode)
        return section

    @staticmethod
    def _resolve_image_translation(
        connection: Connection, effective: Mapping[str, Any], command: Mapping[str, Any],
    ) -> dict[str, Any]:
        image = effective["imageTranslation"]
        selector = image["provider"]
        if not online_models.is_card_id(selector):
            raise ValueError("请在设置 → 翻译服务 → 生图翻译中选择图生图模型")
        provider, payload, version = online_models.OnlineModels(connection).materialize(
            "image_translation", selector, {}, runtime=True,
        )
        return {
            "mode": command["mode"],
            "executionMode": command["executionMode"],
            "skipCompleted": command["skipCompleted"],
            "imageTranslation": {
                "provider": provider,
                "model_name": payload["modelName"],
                "custom_base_url": payload["customBaseUrl"],
                **image_translation_options(image),
                "prompt": resolve_image_translation_prompt(image["prompt"], effective["targetLanguage"]),
                **({"credentialVersionId": version} if version else {}),
            },
        }

    def resolve_upscale_model(self) -> str:
        with self.engine.connect() as connection:
            row = _translation_app_row(connection)
        return upscale_model_id(json.loads(row["payload_json"]))

    def resolve_page_repair(self, *, page_id: str) -> dict[str, object]:
        """Freeze the chapter's LaMA resize setting for one repair operation."""

        with self.engine.connect() as connection:
            row = connection.execute(
                select(
                    app_settings.c.payload_json,
                    app_settings.c.revision,
                    chapters.c.settings_memory_json,
                    chapters.c.settings_memory_revision,
                )
                .select_from(pages)
                .join(chapters, chapters.c.id == pages.c.chapter_id)
                .join(
                    app_settings,
                    (app_settings.c.domain == "translation")
                    & (app_settings.c.owner_user_id == effective_owner_id()),
                )
                .join(books, books.c.id == chapters.c.book_id)
                .where(
                    pages.c.id == page_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
        if row is None:
            raise ValueError("page or translation settings not found")
        global_settings = compose_editable_settings(
            "translation",
            json.loads(row["payload_json"]),
        )
        chapter_memory = json.loads(row["settings_memory_json"])
        if not isinstance(chapter_memory, Mapping):
            raise ValueError("chapter settings memory must be an object")
        effective = validate_setting_payload(
            "translation",
            _deep_merge(global_settings, chapter_memory),
        )
        return {
            "disableResize": effective["lamaDisableResize"],
            "regionalInpainting": effective["lamaRegionalInpainting"],
            "maskDilateSize": effective["preciseMask"]["dilateSize"],
            "maskBoxExpandRatio": effective["preciseMask"]["boxExpandRatio"],
            "settingsSnapshot": {
                "appRevision": int(row["revision"]),
                "chapterMemoryRevision": int(
                    row["settings_memory_revision"]
                ),
            },
        }

    def resolve_page_operation(
        self,
        *,
        page_id: str,
        kind: str,
    ) -> dict[str, Any]:
        """Freeze the backend-owned settings needed by an editor operation."""

        if kind not in {
            "bubble_ocr",
            "bubble_color",
            "page_detect",
            "bubble_translate",
        }:
            raise ValueError(f"unsupported page operation kind: {kind}")
        if kind == "bubble_color":
            return {}

        with read_transaction(self.engine) as connection:
            row = connection.execute(
                select(
                    app_settings.c.payload_json,
                    app_settings.c.revision,
                    chapters.c.settings_memory_json,
                    chapters.c.settings_memory_revision,
                )
                .select_from(pages)
                .join(chapters, chapters.c.id == pages.c.chapter_id)
                .join(
                    app_settings,
                    (app_settings.c.domain == "translation")
                    & (app_settings.c.owner_user_id == effective_owner_id()),
                )
                .join(books, books.c.id == chapters.c.book_id)
                .where(
                    pages.c.id == page_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if row is None:
                raise ValueError("page or translation settings not found")
            effective = _effective_translation_settings(row, row)

            provider_key: tuple[str, str] | None = None
            if kind == "bubble_translate":
                provider_key = (
                    "translation",
                    str(dict(effective["translation"])["provider"]),
                )
            elif kind == "bubble_ocr":
                engine = effective["ocrEngine"]
                if engine == "baidu_ocr":
                    provider_key = ("ocr", effective["baiduOcr"]["provider"])
                elif engine == "ai_vision":
                    provider_key = (
                        "ai_vision_ocr",
                        str(dict(effective["aiVisionOcr"])["provider"]),
                    )

            provider_rows: dict[tuple[str, str], Mapping[str, Any]] = {}
            if provider_key is not None:
                provider_rows = _selected_provider_row(connection, provider_key)

        settings_snapshot: dict[str, Any] = {
            "appRevision": int(row["revision"]),
            "chapterMemoryRevision": int(row["settings_memory_revision"]),
        }
        if provider_key is not None:
            settings_snapshot["providerRevisions"] = {
                provider_key[0]: int(
                    provider_rows.get(provider_key, {}).get("revision", 0)
                )
            }
        if kind == "page_detect":
            return {
                **_detector_section(effective),
                "settingsSnapshot": settings_snapshot,
            }
        if kind == "bubble_ocr":
            return {
                **self._ocr_section(effective, provider_rows),
                "settingsSnapshot": settings_snapshot,
            }
        selected_translation = _provider_payload(
            domain="translation",
            selected=dict(effective["translation"]),
            provider_rows=provider_rows,
        )
        translation = _provider_section(
            domain="translation",
            payload=selected_translation,
            provider_rows=provider_rows,
        )
        translation.update(
            {
                "prompt_content": self._translation_prompt(
                    selected_translation,
                    mode="standard",
                ),
                "translation_mode": selected_translation["translationMode"],
                "use_textbox_prompt": effective["useTextboxPrompt"],
                "textbox_prompt_content": effective["textboxPrompt"],
                "target_language": effective["targetLanguage"],
                "settingsSnapshot": settings_snapshot,
            }
        )
        return translation

    def resolve_web_import(
        self,
        *,
        source_url: str,
    ) -> dict[str, Any]:
        with read_transaction(self.engine) as connection:
            app_row = connection.execute(
                select(
                    app_settings.c.payload_json,
                    app_settings.c.revision,
                ).where(
                    app_settings.c.domain == "web_import",
                    app_settings.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            raw_provider_rows = connection.execute(
                select(
                    provider_settings.c.domain,
                    provider_settings.c.provider,
                    provider_settings.c.payload_json,
                    provider_settings.c.credential_version_id,
                    provider_settings.c.revision,
                ).where(
                    provider_settings.c.owner_user_id == effective_owner_id(),
                    provider_settings.c.domain.in_(
                        (
                            "web_import_agent",
                            "web_import_firecrawl",
                            "web_import_http",
                        )
                    )
                )
            ).mappings()
            provider_rows = _resolved_provider_rows(connection, raw_provider_rows)

        if app_row is None:
            raise ValueError("web_import settings are missing")
        effective = compose_editable_settings(
            "web_import",
            json.loads(app_row["payload_json"]),
        )
        download = dict(effective["download"])
        extraction = dict(effective["extraction"])
        agent_selected = _provider_payload(
            domain="web_import_agent",
            selected=dict(effective["agent"]),
            provider_rows=provider_rows,
        )
        agent = _provider_section(
            domain="web_import_agent",
            payload=agent_selected,
            provider_rows=provider_rows,
        )
        agent.update(
            {
                "useStream": agent_selected["useStream"],
                "forceJsonOutput": agent_selected["forceJsonOutput"],
                "maxRetries": agent_selected["maxRetries"],
                "timeout": agent_selected["timeout"],
            }
        )
        if "extraBody" in agent_selected:
            agent["extraBody"] = agent_selected["extraBody"]
        firecrawl_row = provider_rows.get(
            ("web_import_firecrawl", "firecrawl"),
            {},
        )
        http_row = provider_rows.get(("web_import_http", "headers"), {})
        options: dict[str, Any] = {
            "concurrency": download["concurrency"],
            "timeout": download["timeout"],
            "retries": download["retries"],
            "delay": download["delay"],
            "referer": source_url if download["useReferer"] else None,
            "agent": agent,
            "extraction": {
                "prompt": extraction["prompt"],
                "maxIterations": extraction["maxIterations"],
            },
            "imagePreprocess": dict(effective["imagePreprocess"]),
            "bypassProxy": dict(effective["advanced"])["bypassProxy"],
            "autoImport": dict(effective["ui"])["autoImport"],
            "settingsSnapshot": {
                "appRevision": int(app_row["revision"]),
                "agentProviderRevision": int(
                    provider_rows.get(
                        (
                            "web_import_agent",
                            agent_selected["provider"],
                        ),
                        {},
                    ).get("revision", 0)
                ),
            },
        }
        if firecrawl_row.get("credentialVersionId"):
            options["firecrawl"] = {
                "credentialVersionId": firecrawl_row["credentialVersionId"]
            }
        if http_row.get("credentialVersionId"):
            options["http"] = {
                "credentialVersionId": http_row["credentialVersionId"]
            }
        return options

    def resolve_insight(
        self,
        *,
        book_id: str,
        scope: str,
    ) -> dict[str, Any]:
        """Freeze the complete, secret-free configuration for one Insight run."""

        prompt_types = (
            "batch_analysis",
            "segment_summary",
            "chapter_summary",
            "book_overview",
            "group_summary",
            "qa_response",
            "question_decompose",
            "analysis_system",
        )
        provider_domains = tuple(online_models.INSIGHT_ROLES.values())
        with read_transaction(self.engine) as connection:
            app_row = connection.execute(
                select(
                    app_settings.c.payload_json,
                    app_settings.c.revision,
                ).where(
                    app_settings.c.domain == "insight",
                    app_settings.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            book_row = connection.execute(
                select(
                    book_settings.c.payload_json,
                    book_settings.c.revision,
                ).where(
                    book_settings.c.book_id == book_id,
                    book_settings.c.domain == "insight",
                    select(books.c.id)
                    .where(
                        books.c.id == book_id,
                        books.c.owner_user_id == effective_owner_id(),
                    )
                    .exists(),
                )
            ).mappings().one_or_none()
            raw_provider_rows = connection.execute(
                select(
                    provider_settings.c.domain,
                    provider_settings.c.provider,
                    provider_settings.c.payload_json,
                    provider_settings.c.credential_version_id,
                    provider_settings.c.revision,
                ).where(
                    provider_settings.c.domain.in_(provider_domains),
                    provider_settings.c.owner_user_id == effective_owner_id(),
                )
            ).mappings()
            provider_rows = _resolved_provider_rows(connection, raw_provider_rows)
            prompt_rows = list(
                connection.execute(
                    select(
                        prompts.c.id,
                        prompts.c.type,
                        prompts.c.content,
                        prompts.c.revision,
                        prompts.c.is_factory_default,
                    ).where(
                        prompts.c.type.in_(prompt_types),
                        prompts.c.owner_user_id == effective_owner_id(),
                    )
                ).mappings()
            )

        if app_row is None:
            raise ValueError("insight settings are missing")
        global_settings = compose_editable_settings(
            "insight",
            json.loads(app_row["payload_json"]),
        )
        per_book = (
            validate_book_setting_payload(
                "insight",
                json.loads(book_row["payload_json"]),
            )
            if book_row
            else {}
        )
        # Book settings are a complete current profile, not a sparse patch.
        effective = per_book if book_row is not None else global_settings
        factory_by_type: dict[str, Mapping[str, Any]] = {}
        for row in prompt_rows:
            if not row["is_factory_default"]:
                continue
            prompt_type = str(row["type"])
            if prompt_type in factory_by_type:
                raise ValueError(
                    f"multiple Insight factory prompts exist for type {prompt_type}"
                )
            factory_by_type[prompt_type] = row
        frozen_prompts: dict[str, dict[str, Any]] = {}
        for prompt_type in prompt_types:
            row = factory_by_type.get(prompt_type)
            if row is None:
                raise ValueError(
                    f"Insight prompt is missing for type {prompt_type}"
                )
            frozen_prompts[prompt_type] = {
                "promptId": str(row["id"]),
                "revision": int(row["revision"]),
                "content": str(row["content"]),
            }

        def provider(domain: str, key: str) -> dict[str, Any]:
            selected = dict(effective[key])
            selected_provider = selected["provider"]
            row_key = (domain, selected_provider)
            effective_rows = provider_rows
            if row_key not in provider_rows:
                effective_rows = {
                    **provider_rows,
                    row_key: {
                        "payload": _insight_provider_factory_payload(
                            domain,
                            selected_provider,
                        ),
                        "credentialVersionId": None,
                        "revision": 0,
                    },
                }
            payload = _provider_payload(
                domain=domain,
                selected=selected,
                provider_rows=effective_rows,
            )
            return _provider_section(
                domain=domain,
                payload=payload,
                provider_rows=effective_rows,
            )

        analysis = dict(effective["analysis"])
        batch = dict(analysis["batch"])
        architecture_preset = batch["architecturePreset"]
        layers = _insight_layers(
            architecture_preset,
            batch["customLayers"],
        )
        pages_per_batch = batch["pagesPerBatch"]
        context_batch_count = batch["contextBatchCount"]

        sections = {key: provider(domain, key) for key, domain in online_models.INSIGHT_ROLES.items()}
        provider_revisions: dict[str, int] = {}
        for key, domain in online_models.INSIGHT_ROLES.items():
            selected = dict(effective[key])
            provider_revisions[domain] = int(
                provider_rows.get(
                    (domain, selected["provider"]),
                    {},
                ).get("revision", 0)
            )

        return {
            "executionMode": "sequential",
            "scope": scope,
            "analysis": {
                "pagesPerBatch": pages_per_batch,
                "contextBatchCount": context_batch_count,
                "architecturePreset": architecture_preset,
                "layers": layers,
            },
            **sections,
            "prompts": frozen_prompts,
            "settingsSnapshot": {
                "appRevision": int(app_row["revision"]),
                "bookRevision": int(book_row["revision"]) if book_row else 0,
                "providerRevisions": provider_revisions,
            },
        }

    @staticmethod
    def _translation_prompt(
        selected: Mapping[str, Any],
        *,
        mode: str,
    ) -> str:
        if mode in {"hq", "proofread"}:
            return selected["prompt"]
        translation_mode = selected["translationMode"]
        options = dict(selected["openaiOptions"])
        request_options = dict(options["request"])
        json_mode = request_options["forceJsonOutput"]
        key = (
            "singleJsonPrompt"
            if translation_mode == "single" and json_mode
            else "singleNormalPrompt"
            if translation_mode == "single"
            else "batchJsonPrompt"
            if json_mode
            else "batchNormalPrompt"
        )
        return selected[key]

    @staticmethod
    def _ocr_section(
        effective: Mapping[str, Any],
        provider_rows: Mapping[tuple[str, str], Mapping[str, Any]],
    ) -> dict[str, Any]:
        engine = effective["ocrEngine"]
        hybrid = dict(effective["hybridOcr"])
        result: dict[str, Any] = {
            "ocr_engine": engine,
            "enable_hybrid_ocr": hybrid["enabled"],
            "secondary_ocr_engine": hybrid["secondaryEngine"],
            "hybrid_ocr_threshold": hybrid["confidenceThreshold"],
        }
        if engine == "paddleocr_vl":
            result["paddleocr_vl_source_language"] = effective[
                "paddleOcrVl"
            ]["sourceLanguage"]
        elif engine == "baidu_ocr":
            selected = dict(effective["baiduOcr"])
            selector = selected["provider"]
            row = provider_rows.get(("ocr", selector), {})
            payload = _deep_merge(selected, dict(row["payload"]) if row else {})
            result.update(
                {
                    "baidu_version": payload["version"],
                    "baidu_ocr_language": payload["sourceLanguage"],
                }
            )
            credential_version_id = row.get("credentialVersionId")
            if credential_version_id:
                result["credentialVersionId"] = credential_version_id
        elif engine == "ai_vision":
            selected = dict(effective["aiVisionOcr"])
            selected = _provider_payload(
                domain="ai_vision_ocr",
                selected=selected,
                provider_rows=provider_rows,
            )
            provider_section = _provider_section(
                domain="ai_vision_ocr",
                payload=selected,
                provider_rows=provider_rows,
            )
            result.update(
                {
                    "ai_vision_provider": provider_section["provider"],
                    "ai_vision_model_name": provider_section["model_name"],
                    "custom_ai_vision_base_url": provider_section[
                        "custom_base_url"
                    ],
                    "ai_vision_openai_options": provider_section[
                        "openai_options"
                    ],
                    "ai_vision_ocr_prompt": selected["prompt"],
                    "ai_vision_prompt_mode": selected["promptMode"],
                    "ai_vision_min_image_size": selected["minImageSize"],
                    "compress_vision_images": effective[
                        "compressVisionImages"
                    ],
                }
            )
            if provider_section.get("credentialVersionId"):
                result["credentialVersionId"] = provider_section[
                    "credentialVersionId"
                ]
        return result
