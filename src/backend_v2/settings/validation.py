"""Closed backend validation for persisted settings and provider facts."""

from __future__ import annotations

from copy import deepcopy
import math
import re
from typing import Any, Mapping

from src.backend_v2.content.page_style import validate_text_style_payload
from src.backend_v2.font_matching.config import (
    DOMAIN as FONT_MATCHING,
    MAX_PREFERRED_FONT_IDS,
    OCR_ASSIST_ENGINES,
    ONLINE_PROVIDERS,
    PROVIDERS,
    VALEN_IDS,
)
from src.backend_v2.settings.online_models import (
    CREDENTIAL_DOMAIN as ONLINE_CONNECTION,
    DOMAIN as ONLINE_MODELS,
    INSIGHT_ROLES,
    REFERENCE as ONLINE_MODEL_ID,
    SLOT as ONLINE_SLOT,
    identifier as online_model_identifier,
    is_card_id,
    role_operations,
    validate_catalog,
)
from src.backend_v2.jobs import MAX_DEEP_LEARNING_CONCURRENCY, parallel_stage_limits
from src.backend_v2.storage.defaults import (
    DEFAULT_BROWSER_DOM_AGENT,
    DEFAULT_INSIGHT_SETTINGS,
    DEFAULT_WEB_IMPORT_SETTINGS,
    default_translation_settings,
    image_translation_options,
)
from src.shared.ai_providers import (
    CHAT_CAPABILITY,
    EMBEDDING_CAPABILITY,
    HQ_TRANSLATION_CAPABILITY,
    IMAGE_GEN_CAPABILITY,
    IMAGE_TO_IMAGE_CAPABILITY,
    PLUGIN_AGENT_CAPABILITY,
    RERANK_CAPABILITY,
    TRANSLATION_CAPABILITY,
    VISION_OCR_CAPABILITY,
    VLM_CAPABILITY,
    WEB_IMPORT_AGENT_CAPABILITY,
    get_provider_manifest,
    provider_supports_capability,
)
from src.shared.model_catalog import upscale_model_id
from src.shared.paddleocr_vl import PADDLEOCR_VL_LANGUAGE_NAMES


APP_SETTING_DOMAINS = frozenset({
    "browser_dom_agent", "translation", "text_style_defaults",
    "workflow_preferences", "export_preferences",
    "web_import", "insight", FONT_MATCHING, ONLINE_MODELS,
})
PROVIDER_CAPABILITIES = {
    "translation": TRANSLATION_CAPABILITY,
    "image_translation": IMAGE_TO_IMAGE_CAPABILITY,
    "hq": HQ_TRANSLATION_CAPABILITY,
    "plugin_agent": PLUGIN_AGENT_CAPABILITY,
    "browser_dom_agent": PLUGIN_AGENT_CAPABILITY,
    "ai_vision_ocr": VISION_OCR_CAPABILITY,
    "web_import_agent": WEB_IMPORT_AGENT_CAPABILITY,
    "insight_vlm": VLM_CAPABILITY,
    "insight_chat": CHAT_CAPABILITY,
    "insight_embedding": EMBEDDING_CAPABILITY,
    "insight_reranker": RERANK_CAPABILITY,
    "insight_image_gen": IMAGE_GEN_CAPABILITY,
    "insight_image_edit": IMAGE_TO_IMAGE_CAPABILITY,
}
_UUID_ID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
_PROOFREADING_DOMAIN = re.compile(
    r"^proofreading_[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
_SECRET_KEYS = frozenset(
    {
        "apikey",
        "apikeys",
        "secretkey",
        "secret",
        "token",
        "password",
        "cookie",
        "headers",
        "credentialversionid",
    }
)
_WORKFLOW_MODES = frozenset(
    {
        "translate-current",
        "translate-batch",
        "hq-batch",
        "image-translate-batch",
        "proofread-batch",
        "remove-current",
        "remove-batch",
        "upscale-batch",
        "retry-failed",
        "delete-current",
        "clear-all",
    }
)
_PROVIDER_PAYLOAD_FIELDS_BY_DOMAIN = {
    "ocr": frozenset({"version", "sourceLanguage"}),
    "image_translation": frozenset({"modelName", "customBaseUrl"}),
    "translation": frozenset(
        {"modelName", "customBaseUrl", "openaiOptions", "translationMode"}
    ),
    "hq": frozenset(
        {"modelName", "customBaseUrl", "openaiOptions", "batchSize", "prompt"}
    ),
    "plugin_agent": frozenset(
        {"modelName", "customBaseUrl", "openaiOptions"}
    ),
    "browser_dom_agent": frozenset(
        {"modelName", "customBaseUrl", "openaiOptions"}
    ),
    "ai_vision_ocr": frozenset(
        {
            "modelName",
            "customBaseUrl",
            "openaiOptions",
            "prompt",
            "promptMode",
            "minImageSize",
        }
    ),
}
_PROOFREADING_PROVIDER_PAYLOAD_FIELDS = frozenset(
    {"modelName", "customBaseUrl", "openaiOptions", "batchSize", "prompt"}
)
TRANSLATION_PROVIDER_SECTIONS = {
    "translation": "translation",
    "imageTranslation": "image_translation",
    "hqTranslation": "hq",
    "pluginAgent": "plugin_agent",
    "aiVisionOcr": "ai_vision_ocr",
    "baiduOcr": "ocr",
}


_INSIGHT_PROVIDER_PAYLOAD_FIELDS = {
    "insight_vlm": frozenset(
        {"modelName", "customBaseUrl", "openaiOptions", "imageMaxSize"}
    ),
    "insight_chat": frozenset(
        {"modelName", "customBaseUrl", "openaiOptions"}
    ),
    "insight_embedding": frozenset(
        {
            "modelName",
            "customBaseUrl",
            "rpmLimit",
            "transportRetries",
            "businessRetries",
            "timeoutSeconds",
        }
    ),
    "insight_reranker": frozenset(
        {
            "modelName",
            "customBaseUrl",
            "transportRetries",
            "businessRetries",
            "timeoutSeconds",
        }
    ),
    "insight_image_gen": frozenset(
        {
            "modelName",
            "customBaseUrl",
            "transportRetries",
            "businessRetries",
            "timeoutSeconds",
        }
    ),
}
_INSIGHT_PROVIDER_PAYLOAD_FIELDS["insight_image_edit"] = _INSIGHT_PROVIDER_PAYLOAD_FIELDS["insight_image_gen"]
_WEB_IMPORT_AGENT_PROVIDER_PAYLOAD_FIELDS = frozenset(
    {"modelName", "customBaseUrl"}
)


def is_proofreading_provider_domain(value: object) -> bool:
    return isinstance(value, str) and _PROOFREADING_DOMAIN.fullmatch(value) is not None


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return deepcopy(dict(value))


def _reject_secret_fields(value: object, path: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", str(key).casefold())
            if normalized in _SECRET_KEYS:
                raise ValueError(f"{path} must not contain secret field {key}")
            _reject_secret_fields(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secret_fields(child, f"{path}[{index}]")


def _exact_keys(
    value: Mapping[str, object],
    expected: set[str] | frozenset[str],
    path: str,
) -> None:
    actual = set(value)
    if actual != set(expected):
        unknown = sorted(actual - set(expected))
        missing = sorted(set(expected) - actual)
        detail = []
        if unknown:
            detail.append("unknown=" + ",".join(unknown))
        if missing:
            detail.append("missing=" + ",".join(missing))
        raise ValueError(f"{path} has invalid fields ({'; '.join(detail)})")


def _finite_number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    return result


def _integer(
    value: object,
    path: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        if maximum is None:
            raise ValueError(f"{path} must be an integer of at least {minimum}")
        raise ValueError(f"{path} must be an integer from {minimum} to {maximum}")
    return value


def _validate_openai_options(
    value: object,
    path: str,
    *,
    wire_format: bool = False,
) -> None:
    options = _object(value, path)
    _exact_keys(options, {"request", "execution"}, path)
    request = _object(options["request"], f"{path}.request")
    force_json_key = "force_json_output" if wire_format else "forceJsonOutput"
    extra_body_key = "extra_body" if wire_format else "extraBody"
    allowed_request = {force_json_key, "temperature", extra_body_key}
    unknown = set(request) - allowed_request
    required_request = (
        allowed_request if wire_format else {force_json_key}
    )
    if unknown or not required_request.issubset(request):
        raise ValueError(f"{path}.request has invalid fields")
    if not isinstance(request[force_json_key], bool):
        raise ValueError(f"{path}.request.{force_json_key} must be boolean")
    if "temperature" in request:
        if request["temperature"] is None:
            if not wire_format:
                raise ValueError(f"{path}.request.temperature must be from 0 to 2")
        else:
            temperature = _finite_number(
                request["temperature"],
                f"{path}.request.temperature",
            )
            if not 0 <= temperature <= 2:
                raise ValueError(f"{path}.request.temperature must be from 0 to 2")
    if extra_body_key in request and not isinstance(request[extra_body_key], Mapping):
        raise ValueError(f"{path}.request.{extra_body_key} must be an object")
    execution = _object(options["execution"], f"{path}.execution")
    use_stream_key = "use_stream" if wire_format else "useStream"
    rpm_limit_key = "rpm_limit" if wire_format else "rpmLimit"
    transport_retries_key = (
        "transport_retries" if wire_format else "transportRetries"
    )
    business_retries_key = (
        "business_retries" if wire_format else "businessRetries"
    )
    _exact_keys(
        execution,
        {
            use_stream_key,
            rpm_limit_key,
            transport_retries_key,
            business_retries_key,
        },
        f"{path}.execution",
    )
    if not isinstance(execution[use_stream_key], bool):
        raise ValueError(f"{path}.execution.{use_stream_key} must be boolean")
    _integer(
        execution[rpm_limit_key],
        f"{path}.execution.{rpm_limit_key}",
        minimum=0,
        maximum=100_000,
    )
    _integer(
        execution[transport_retries_key],
        f"{path}.execution.{transport_retries_key}",
        minimum=0,
        maximum=100,
    )
    _integer(
        execution[business_retries_key],
        f"{path}.execution.{business_retries_key}",
        minimum=0,
        maximum=100,
    )


def _validate_shape(value: object, template: object, path: str) -> None:
    if path.endswith("openaiOptions"):
        _validate_openai_options(value, path)
        return
    if isinstance(template, Mapping):
        current = _object(value, path)
        _exact_keys(current, set(template), path)
        for key, child_template in template.items():
            _validate_shape(current[key], child_template, f"{path}.{key}")
        return
    if isinstance(template, list):
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")
        return
    if isinstance(template, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{path} must be boolean")
        return
    if isinstance(template, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path} must be an integer")
        return
    if isinstance(template, float):
        _finite_number(value, path)
        return
    if isinstance(template, str) and not isinstance(value, str):
        raise ValueError(f"{path} must be a string")


def _require_provider(value: object, capability: str, path: str, *, model_selection: bool = True) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path} must be a provider ID")
    if model_selection and (value == ONLINE_SLOT or is_card_id(value)):
        return value
    manifest = get_provider_manifest(value)
    if not provider_supports_capability(manifest.id, capability):
        raise ValueError(f"{path} provider does not support {capability}")
    return manifest.id


def _validate_proofreading_rounds(payload: dict[str, Any], model_defaults: Mapping[str, Any]) -> None:
    proofreading = _object(payload["proofreading"], "translation.proofreading")
    rounds = proofreading["rounds"]
    if not isinstance(rounds, list):
        raise ValueError("translation.proofreading.rounds must be an array")
    expected = {
        "id",
        "name",
        "provider",
        "modelName",
        "customBaseUrl",
        "openaiOptions",
        "batchSize",
        "prompt",
    }
    round_ids: set[str] = set()
    for index, value in enumerate(rounds):
        path = f"translation.proofreading.rounds[{index}]"
        # Chapter memory stores the card reference without its model name or URL.
        round_config = {
            "modelName": model_defaults["modelName"],
            "customBaseUrl": model_defaults["customBaseUrl"],
            **_object(value, path),
        }
        _exact_keys(round_config, expected, path)
        round_id = round_config["id"]
        if not isinstance(round_id, str) or not _UUID_ID.fullmatch(round_id):
            raise ValueError(f"{path}.id must be a UUID")
        if round_id in round_ids:
            raise ValueError("translation.proofreading.rounds must use unique IDs")
        round_ids.add(round_id)
        _require_provider(
            round_config["provider"],
            HQ_TRANSLATION_CAPABILITY,
            f"{path}.provider",
        )
        for key in ("name", "modelName", "customBaseUrl", "prompt"):
            if not isinstance(round_config[key], str):
                raise ValueError(f"{path}.{key} must be a string")
        _validate_openai_options(round_config["openaiOptions"], f"{path}.openaiOptions")
        _integer(round_config["batchSize"], f"{path}.batchSize", minimum=1)
        rounds[index] = round_config
    payload["proofreading"] = proofreading


def _validate_translation(payload: dict[str, Any]) -> None:
    payload["upscaleModel"] = upscale_model_id(payload)
    defaults = default_translation_settings()
    payload.setdefault("aiLineBreaks", defaults["aiLineBreaks"])
    image = _object(payload.get("imageTranslation", defaults["imageTranslation"]), "translation.imageTranslation")
    image.update(image_translation_options(image))
    payload["imageTranslation"] = image
    parallel = _object(payload.get("parallel"), "translation.parallel")
    stage_limit, concurrency = parallel_stage_limits(parallel)
    parallel["maxActiveStages"] = stage_limit
    parallel["stageConcurrency"] = {**defaults["parallel"]["stageConcurrency"], **concurrency}
    payload["parallel"] = parallel
    _validate_shape(payload, defaults, "translation")
    for key, maximum in (("rpmLimit", 100_000), ("businessRetries", 100), ("transportRetries", 100)):
        _integer(image[key], f"translation.imageTranslation.{key}", minimum=0, maximum=maximum)
    if image["timeoutSeconds"] < 0:
        raise ValueError("translation.imageTranslation.timeoutSeconds must be at least 0")
    _validate_proofreading_rounds(payload, defaults["hqTranslation"])
    if payload["ocrEngine"] not in {
        "manga_ocr",
        "paddle_ocr",
        "paddleocr_vl",
        "baidu_ocr",
        "ai_vision",
        "48px_ocr",
    }:
        raise ValueError("translation.ocrEngine is invalid")
    if payload["textDetector"] not in {"ctd", "yolo", "default"}:
        raise ValueError("translation.textDetector is invalid")
    if payload["translation"]["translationMode"] not in {"batch", "single"}:
        raise ValueError("translation.translationMode is invalid")
    if payload["aiVisionOcr"]["promptMode"] not in {
        "normal",
        "json",
        "paddleocr_vl",
    }:
        raise ValueError("translation.aiVisionOcr.promptMode is invalid")
    if payload["baiduOcr"]["version"] not in {"standard", "high_precision"}:
        raise ValueError("translation.baiduOcr.version is invalid")
    if payload["baiduOcr"]["sourceLanguage"] not in {
        "auto_detect",
        "CHN_ENG",
        "ENG",
        "JAP",
        "KOR",
        "FRE",
        "GER",
        "RUS",
    }:
        raise ValueError("translation.baiduOcr.sourceLanguage is invalid")
    paddleocr_vl_source_language = payload["paddleOcrVl"]["sourceLanguage"]
    if (
        not isinstance(paddleocr_vl_source_language, str)
        or paddleocr_vl_source_language not in PADDLEOCR_VL_LANGUAGE_NAMES
    ):
        raise ValueError("translation.paddleOcrVl.sourceLanguage is invalid")
    hybrid = payload["hybridOcr"]
    if hybrid["secondaryEngine"] not in {"manga_ocr", "48px_ocr"}:
        raise ValueError("translation.hybridOcr.secondaryEngine is invalid")
    if hybrid["enabled"] and (
        payload["ocrEngine"] not in {"manga_ocr", "48px_ocr"}
        or hybrid["secondaryEngine"] == payload["ocrEngine"]
    ):
        raise ValueError("translation hybrid OCR engine pair is invalid")
    for key in ("auxYoloConfThreshold", "auxYoloOverlapThreshold"):
        value = _finite_number(payload[key], f"translation.{key}")
        if not 0 <= value <= 1:
            raise ValueError(f"translation.{key} must be from 0 to 1")
    refine_threshold = _finite_number(
        payload["saberYoloRefineOverlapThreshold"],
        "translation.saberYoloRefineOverlapThreshold",
    )
    if not 0 <= refine_threshold <= 100:
        raise ValueError(
            "translation.saberYoloRefineOverlapThreshold must be from 0 to 100"
        )
    min_area = _finite_number(
        payload["minTextBlockAreaPercent"],
        "translation.minTextBlockAreaPercent",
    )
    if not 0 <= min_area <= 100:
        raise ValueError("translation.minTextBlockAreaPercent must be from 0 to 100")
    confidence = _finite_number(
        hybrid["confidenceThreshold"],
        "translation.hybridOcr.confidenceThreshold",
    )
    if not 0 <= confidence <= 1:
        raise ValueError(
            "translation.hybridOcr.confidenceThreshold must be from 0 to 1"
        )
    box_expand = payload["boxExpand"]
    for key in ("ratio", "top", "bottom", "left", "right"):
        value = _finite_number(box_expand[key], f"translation.boxExpand.{key}")
        if not 0 <= value <= 50:
            raise ValueError(f"translation.boxExpand.{key} must be from 0 to 50")
    precise_mask = payload["preciseMask"]
    _integer(
        precise_mask["dilateSize"],
        "translation.preciseMask.dilateSize",
        minimum=0,
    )
    mask_expand = _finite_number(
        precise_mask["boxExpandRatio"],
        "translation.preciseMask.boxExpandRatio",
    )
    if not 0 <= mask_expand <= 100:
        raise ValueError(
            "translation.preciseMask.boxExpandRatio must be from 0 to 100"
        )
    _integer(
        payload["aiVisionOcr"]["minImageSize"],
        "translation.aiVisionOcr.minImageSize",
        minimum=0,
    )
    _require_provider(
        payload["translation"]["provider"],
        TRANSLATION_CAPABILITY,
        "translation.translation.provider",
    )
    _require_provider(
        payload["imageTranslation"]["provider"],
        IMAGE_TO_IMAGE_CAPABILITY,
        "translation.imageTranslation.provider",
    )
    _require_provider(
        payload["hqTranslation"]["provider"],
        HQ_TRANSLATION_CAPABILITY,
        "translation.hqTranslation.provider",
    )
    _require_provider(
        payload["pluginAgent"]["provider"],
        PLUGIN_AGENT_CAPABILITY,
        "translation.pluginAgent.provider",
    )
    _require_provider(
        payload["aiVisionOcr"]["provider"],
        VISION_OCR_CAPABILITY,
        "translation.aiVisionOcr.provider",
    )
    payload["parallel"]["deepLearningLockSize"] = min(
        _integer(
            payload["parallel"]["deepLearningLockSize"],
            "translation.parallel.deepLearningLockSize",
            minimum=1,
        ),
        MAX_DEEP_LEARNING_CONCURRENCY,
    )
    _integer(
        payload["hqTranslation"]["batchSize"],
        "translation.hqTranslation.batchSize",
        minimum=1,
    )


def _validate_workflow_preferences(payload: dict[str, Any]) -> None:
    _exact_keys(
        payload,
        {"rememberWorkflowModeEnabled", "lastWorkflowMode"},
        "workflow_preferences",
    )
    if not isinstance(payload["rememberWorkflowModeEnabled"], bool):
        raise ValueError("rememberWorkflowModeEnabled must be boolean")
    if payload["lastWorkflowMode"] not in _WORKFLOW_MODES:
        raise ValueError("lastWorkflowMode is invalid")


def _validate_export_preferences(payload: dict[str, Any]) -> None:
    _exact_keys(
        payload,
        {"preserveOriginalFilenames"} | ({"imageFormat"} if "imageFormat" in payload else set()),
        "export_preferences",
    )
    if not isinstance(payload["preserveOriginalFilenames"], bool):
        raise ValueError("preserveOriginalFilenames must be boolean")
    if "imageFormat" in payload:
        from src.backend_v2.transfer.images import validate_image_format

        validate_image_format(payload["imageFormat"])


def _validate_web_import(payload: dict[str, Any]) -> None:
    expected = {
        "firecrawl",
        "agent",
        "extraction",
        "download",
        "imagePreprocess",
        "advanced",
        "ui",
    }
    _exact_keys(payload, expected, "web_import")
    nested_fields = {
        "firecrawl": set(),
        "agent": {
            "provider",
            "customBaseUrl",
            "modelName",
            "useStream",
            "forceJsonOutput",
            "maxRetries",
            "timeout",
        },
        "extraction": {"prompt", "maxIterations"},
        "download": {"concurrency", "timeout", "retries", "delay", "useReferer"},
        "advanced": {"bypassProxy"},
        "ui": {"showAgentLogs", "autoImport"},
    }
    sections: dict[str, dict[str, Any]] = {}
    for key, fields in nested_fields.items():
        section = _object(payload[key], f"web_import.{key}")
        _exact_keys(section, fields, f"web_import.{key}")
        sections[key] = section
    preprocess = _object(payload["imagePreprocess"], "web_import.imagePreprocess")
    _exact_keys(
        preprocess,
        {"enabled", "autoRotate", "compression", "formatConvert"},
        "web_import.imagePreprocess",
    )
    compression = _object(
        preprocess["compression"],
        "web_import.imagePreprocess.compression",
    )
    _exact_keys(
        compression,
        {"enabled", "quality", "maxWidth", "maxHeight"},
        "web_import.imagePreprocess.compression",
    )
    conversion = _object(
        preprocess["formatConvert"],
        "web_import.imagePreprocess.formatConvert",
    )
    _exact_keys(
        conversion,
        {"enabled", "targetFormat"},
        "web_import.imagePreprocess.formatConvert",
    )
    agent = sections["agent"]
    _require_provider(
        agent["provider"],
        WEB_IMPORT_AGENT_CAPABILITY,
        "web_import.agent.provider",
    )
    for path, value in (
        ("agent.customBaseUrl", agent["customBaseUrl"]),
        ("agent.modelName", agent["modelName"]),
        ("extraction.prompt", payload["extraction"]["prompt"]),
    ):
        if not isinstance(value, str):
            raise ValueError(f"web_import.{path} must be a string")
    for path, value in (
        ("agent.useStream", agent["useStream"]),
        ("agent.forceJsonOutput", agent["forceJsonOutput"]),
        ("download.useReferer", payload["download"]["useReferer"]),
        ("imagePreprocess.enabled", preprocess["enabled"]),
        ("imagePreprocess.autoRotate", preprocess["autoRotate"]),
        ("imagePreprocess.compression.enabled", compression["enabled"]),
        ("imagePreprocess.formatConvert.enabled", conversion["enabled"]),
        ("advanced.bypassProxy", payload["advanced"]["bypassProxy"]),
        ("ui.showAgentLogs", payload["ui"]["showAgentLogs"]),
        ("ui.autoImport", payload["ui"]["autoImport"]),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"web_import.{path} must be boolean")
    if not isinstance(conversion["targetFormat"], str):
        raise ValueError("web_import targetFormat must be a string")
    if conversion["targetFormat"] not in {"jpeg", "png", "webp", "original"}:
        raise ValueError("web_import targetFormat is invalid")
    for path, value, minimum in (
        ("agent.maxRetries", agent["maxRetries"], 0),
        ("extraction.maxIterations", payload["extraction"]["maxIterations"], 1),
        ("download.concurrency", payload["download"]["concurrency"], 1),
        ("download.retries", payload["download"]["retries"], 0),
        ("download.delay", payload["download"]["delay"], 0),
        ("compression.maxWidth", compression["maxWidth"], 0),
        ("compression.maxHeight", compression["maxHeight"], 0),
    ):
        _integer(value, f"web_import.{path}", minimum=minimum)
    for path, value in (
        ("agent.timeout", agent["timeout"]),
        ("download.timeout", payload["download"]["timeout"]),
    ):
        timeout = _finite_number(value, f"web_import.{path}")
        if timeout < 1:
            raise ValueError(f"web_import.{path} must be at least 1")
    _integer(
        compression["quality"],
        "web_import.compression.quality",
        minimum=1,
        maximum=100,
    )


def _legacy_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Read earlier app and book profiles. The next settings save writes only layers."""
    _exact_keys(batch, {"architecturePreset", "customLayers", "pagesPerBatch", "contextBatchCount"},
                "insight.analysis.batch")
    preset = batch["architecturePreset"]
    if preset == "custom":
        previous = batch["customLayers"]
        if not isinstance(previous, list) or len(previous) < 2:
            raise ValueError("Insight architecture must contain at least 2 layers")
        layers = []
        for item in previous:
            layer = _object(item, "insight custom layer")
            layer.pop("alignToChapter", None)
            if layer.get("unitsPerGroup") == 0:
                layer["unitsPerGroup"] = 5
            layers.append(layer)
    elif preset in {"simple", "standard", "chapter_based", "full"}:
        layers = deepcopy(DEFAULT_INSIGHT_SETTINGS["analysis"]["batch"]["layers"])
        if preset == "simple":
            del layers[1]
        elif preset == "full":
            layers.insert(1, {"name": "小总结", "unitsPerGroup": 5})
    else:
        raise ValueError("insight architecturePreset is invalid")
    layers[0]["unitsPerGroup"] = batch["pagesPerBatch"]
    layers[-1]["unitsPerGroup"] = 0
    return {"contextBatchCount": batch["contextBatchCount"], "layers": layers}


def _validate_insight(payload: dict[str, Any]) -> None:
    _exact_keys(
        payload,
        {"analysis", *INSIGHT_ROLES},
        "insight",
    )
    analysis = _object(payload["analysis"], "insight.analysis")
    _exact_keys(analysis, {"batch"}, "insight.analysis")
    batch = _object(analysis["batch"], "insight.analysis.batch")
    if "architecturePreset" in batch:
        batch = _legacy_batch(batch)
    _exact_keys(batch, {"contextBatchCount", "layers"}, "insight.analysis.batch")
    _integer(batch["contextBatchCount"], "insight.analysis.batch.contextBatchCount", minimum=0)
    layers = batch["layers"]
    if not isinstance(layers, list) or len(layers) < 2:
        raise ValueError("Insight architecture must contain at least 2 layers")
    for index, layer in enumerate(layers):
        label = f"insight.analysis.batch.layers[{index}]"
        if not isinstance(layer, dict):
            raise ValueError(f"{label} must be an object")
        _exact_keys(layer, {"name", "unitsPerGroup"}, label)
        if not isinstance(layer["name"], str) or not layer["name"].strip():
            raise ValueError("insight layer name is required")
        layer["name"] = layer["name"].strip()
        last = index == len(layers) - 1
        _integer(layer["unitsPerGroup"], f"{label}.unitsPerGroup", minimum=0 if last else 1)
        if last and layer["unitsPerGroup"] != 0:
            raise ValueError("全书总结必须汇总全部单元")
    payload["analysis"] = {"batch": batch}
    capability_by_key = {
        "vlm": VLM_CAPABILITY,
        "chat": CHAT_CAPABILITY,
        "embedding": EMBEDDING_CAPABILITY,
        "reranker": RERANK_CAPABILITY,
        "imageGen": IMAGE_GEN_CAPABILITY,
        "imageEdit": IMAGE_TO_IMAGE_CAPABILITY,
    }
    for key, capability in capability_by_key.items():
        section = _object(payload[key], f"insight.{key}")
        expected = {"provider"}
        _exact_keys(section, expected, f"insight.{key}")
        provider = section["provider"]
        if provider:
            _require_provider(provider, capability, f"insight.{key}.provider")
        elif not isinstance(provider, str):
            raise ValueError(f"insight.{key}.provider must be a string")
def validate_setting_payload(
    domain: str,
    payload: object,
) -> dict[str, Any]:
    if domain not in APP_SETTING_DOMAINS:
        raise ValueError(f"unsupported setting domain: {domain}")
    result = _object(payload, f"{domain} setting")
    _reject_secret_fields(result, domain)
    normalize_model_references(domain, result)
    if domain == "translation":
        result["baiduOcr"] = _object(result.get("baiduOcr"), "translation.baiduOcr")
        result["baiduOcr"].setdefault("provider", "baidu")
        _validate_translation(result)
    elif domain == "browser_dom_agent":
        provider = result.get("provider")
        _require_provider(provider, PLUGIN_AGENT_CAPABILITY, "browser_dom_agent.provider")
        validate_provider_setting_payload(
            domain, provider, {key: value for key, value in result.items() if key != "provider"},
        )
    elif domain == "workflow_preferences":
        _validate_workflow_preferences(result)
    elif domain == "export_preferences":
        _validate_export_preferences(result)
    elif domain == ONLINE_MODELS:
        return validate_catalog(result)
    elif domain == "web_import":
        _validate_web_import(result)
    elif domain == "insight":
        _validate_insight(result)
    elif domain == FONT_MATCHING:
        if "provider" not in result:
            raise ValueError("缺少字体匹配服务商")
        extra_keys = set(result) - {"provider", "ocrEngine", "preferredFontIds"}
        if extra_keys:
            raise ValueError(f"unsupported keys in {domain}: {sorted(extra_keys)}")
        if not isinstance(result["provider"], str) or (
            result["provider"] not in {*PROVIDERS, ONLINE_SLOT} and not is_card_id(result["provider"])
        ):
            raise ValueError("无效的字体匹配服务商")
        if "ocrEngine" in result and (
            not isinstance(result["ocrEngine"], str) or result["ocrEngine"] not in OCR_ASSIST_ENGINES
        ):
            raise ValueError("无效的字体匹配 OCR 引擎")
        if "preferredFontIds" in result:
            raw_ids = result["preferredFontIds"]
            if not isinstance(raw_ids, list) or len(raw_ids) > MAX_PREFERRED_FONT_IDS:
                raise ValueError("首选主力字族设置格式无效")
            normalized_ids: list[str] = []
            seen_ids: set[str] = set()
            for item in raw_ids:
                if not isinstance(item, str):
                    raise ValueError("首选主力字族设置格式无效")
                fid = item.strip()
                if not (1 <= len(fid) <= 128):
                    raise ValueError("首选主力字族设置格式无效")
                if fid not in seen_ids:
                    seen_ids.add(fid)
                    normalized_ids.append(fid)
            result["preferredFontIds"] = normalized_ids
    elif domain == "text_style_defaults":
        font_id, style = validate_text_style_payload(result)
        result = {**style, "fontFamily": font_id}
    return result


def validate_provider_setting_payload(
    domain: str,
    provider: str,
    payload: object,
) -> dict[str, Any]:
    result = _object(payload, "provider setting payload")
    if ONLINE_MODEL_ID not in result and not is_card_id(provider):
        return _validate_provider_parameters(domain, provider, result)
    model_id = online_model_identifier(result.pop(ONLINE_MODEL_ID, provider))
    if not role_operations(domain) or (is_card_id(provider) and provider != model_id):
        raise ValueError("功能的模型卡引用无效")
    model_fields = {"version": "standard"} if domain == "ocr" else {
        "modelName": "", "customBaseUrl": "",
    }
    result = _validate_provider_parameters(domain, ONLINE_SLOT, {**result, **model_fields})
    return {**{key: value for key, value in result.items() if key not in model_fields},
            ONLINE_MODEL_ID: model_id}


def _validate_provider_parameters(
    domain: str,
    provider: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    _reject_secret_fields(result, f"provider_settings.{domain}.{provider}")
    if domain == FONT_MATCHING:
        _exact_keys(result, {"modelName", "customBaseUrl"}, domain)
        if provider not in {*PROVIDERS, ONLINE_SLOT} or not all(isinstance(value, str) for value in result.values()):
            raise ValueError("无效的字体匹配配置")
        if provider == "valen":
            if result["customBaseUrl"] or result["modelName"] not in {"", *VALEN_IDS}:
                raise ValueError("请选择旧 Valen-0.8B 或 Valen-2B")
        return result
    if domain in {"web_import_firecrawl", "web_import_http"}:
        expected_provider = "firecrawl" if domain == "web_import_firecrawl" else "headers"
        if provider != expected_provider or result:
            raise ValueError(f"{domain} provider setting is invalid")
        return result
    capability = PROVIDER_CAPABILITIES.get(domain)
    if capability is None and is_proofreading_provider_domain(domain):
        capability = HQ_TRANSLATION_CAPABILITY
    if capability is None:
        if domain == "ocr" and provider in {"baidu", ONLINE_SLOT}:
            _exact_keys(
                result,
                {"version", "sourceLanguage"},
                "provider_settings.ocr",
            )
            if result["version"] not in {"standard", "high_precision"}:
                raise ValueError("provider_settings.ocr.version is invalid")
            if result["sourceLanguage"] not in {
                "auto_detect",
                "CHN_ENG",
                "ENG",
                "JAP",
                "KOR",
                "FRE",
                "GER",
                "RUS",
            }:
                raise ValueError("provider_settings.ocr.sourceLanguage is invalid")
            return result
        raise ValueError(f"unsupported provider setting domain: {domain}")
    _require_provider(provider, capability, f"provider_settings.{domain}.provider")
    expected_insight_fields = _INSIGHT_PROVIDER_PAYLOAD_FIELDS.get(domain)
    if domain == "web_import_agent":
        _exact_keys(
            result,
            _WEB_IMPORT_AGENT_PROVIDER_PAYLOAD_FIELDS,
            "provider_settings.web_import_agent",
        )
    elif expected_insight_fields is not None:
        _exact_keys(
            result,
            expected_insight_fields,
            f"provider_settings.{domain}",
        )
    if is_proofreading_provider_domain(domain):
        allowed_fields = _PROOFREADING_PROVIDER_PAYLOAD_FIELDS
    elif domain in _PROVIDER_PAYLOAD_FIELDS_BY_DOMAIN:
        allowed_fields = _PROVIDER_PAYLOAD_FIELDS_BY_DOMAIN[domain]
    elif expected_insight_fields is not None:
        allowed_fields = expected_insight_fields
    elif domain == "web_import_agent":
        allowed_fields = _WEB_IMPORT_AGENT_PROVIDER_PAYLOAD_FIELDS
    else:
        raise ValueError(f"unsupported provider setting domain: {domain}")
    unknown = set(result) - allowed_fields
    if unknown:
        raise ValueError(
            "provider setting has unknown fields: " + ", ".join(sorted(unknown))
        )
    if "openaiOptions" in result:
        _validate_openai_options(
            result["openaiOptions"],
            f"provider_settings.{domain}.openaiOptions",
            wire_format=domain in {"insight_vlm", "insight_chat"},
        )
    if "translationMode" in result and result["translationMode"] not in {
        "batch",
        "single",
    }:
        raise ValueError("provider_settings.translation.translationMode is invalid")
    if "promptMode" in result and result["promptMode"] not in {
        "normal",
        "json",
        "paddleocr_vl",
    }:
        raise ValueError("provider_settings.ai_vision_ocr.promptMode is invalid")
    for key, value in result.items():
        if key == "openaiOptions":
            continue
        if key == "batchSize":
            _integer(
                value,
                f"provider_settings.{domain}.{key}",
                minimum=1,
            )
        elif key == "rpmLimit":
            _integer(
                value,
                f"provider_settings.{domain}.{key}",
                minimum=0,
                maximum=100_000,
            )
        elif key in {"transportRetries", "businessRetries"}:
            _integer(
                value,
                f"provider_settings.{domain}.{key}",
                minimum=0,
                maximum=100,
            )
        elif key in {"minImageSize", "imageMaxSize"}:
            _integer(
                value,
                f"provider_settings.{domain}.{key}",
                minimum=0,
            )
        elif key == "timeoutSeconds":
            number = _finite_number(
                value,
                f"provider_settings.{domain}.{key}",
            )
            if number < 0:
                raise ValueError(
                    f"provider_settings.{domain}.{key} must be at least 0"
                )
        elif not isinstance(value, str):
            raise ValueError(f"provider_settings.{domain}.{key} must be a string")
    return result


def validate_credential_secret(
    domain: str,
    provider: str,
    secret: object,
) -> dict[str, Any]:
    result = _object(secret, "credential secret")
    if domain == "ocr" and provider == "baidu":
        allowed = {"baidu_api_key", "baidu_secret_key"}
    elif domain == FONT_MATCHING and provider in ONLINE_PROVIDERS:
        allowed = {"api_key"}
    elif domain == "ai_vision_ocr":
        _require_provider(
            provider,
            VISION_OCR_CAPABILITY,
            "credential.ai_vision_ocr.provider",
            model_selection=False,
        )
        allowed = {"ai_vision_api_key"}
    elif domain == "web_import_http" and provider == "headers":
        allowed = {"cookie", "headers"}
    elif domain == "web_import_firecrawl" and provider == "firecrawl":
        allowed = {"api_key"}
    elif domain == ONLINE_CONNECTION:
        online_model_identifier(provider)
        allowed = set(result)
        if allowed not in (
            {"api_key"}, {"api_key", "app_secret"}, {"baidu_api_key", "baidu_secret_key"},
        ):
            raise ValueError("在线连接的凭据字段无效")
    elif domain in PROVIDER_CAPABILITIES:
        _require_provider(
            provider,
            PROVIDER_CAPABILITIES[domain],
            f"credential.{domain}.provider",
            model_selection=False,
        )
        allowed = {"api_key"}
    elif is_proofreading_provider_domain(domain):
        _require_provider(
            provider,
            HQ_TRANSLATION_CAPABILITY,
            f"credential.{domain}.provider",
            model_selection=False,
        )
        allowed = {"api_key"}
    else:
        raise ValueError(f"unsupported credential domain/provider: {domain}/{provider}")
    if domain == "web_import_http":
        if set(result) - allowed:
            raise ValueError(
                "web import HTTP credential must contain cookie and/or headers"
            )
    elif set(result) != allowed:
        raise ValueError(
            "credential secret fields must be exactly: "
            + ", ".join(sorted(allowed))
        )
    if domain == "web_import_http":
        cookie = result.get("cookie")
        headers = result.get("headers")
        if cookie is not None and not isinstance(cookie, str):
            raise ValueError("web import HTTP credential is invalid")
        if headers is not None and (
            not isinstance(headers, Mapping)
            or any(
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(value, str)
                or not value.strip()
                for key, value in headers.items()
            )
        ):
            raise ValueError("web import HTTP credential is invalid")
    elif any(
        not isinstance(value, str)
        for value in result.values()
    ):
        raise ValueError("credential secret values must be strings")
    return {key: value.strip() if isinstance(value, str) else value for key, value in result.items()}


def validate_book_setting_payload(
    domain: str,
    payload: object,
) -> dict[str, Any]:
    if domain != "insight":
        raise ValueError(f"unsupported book setting domain: {domain}")
    result = _object(payload, "book setting payload")
    _reject_secret_fields(result, f"book_settings.{domain}")
    normalize_model_references(domain, result)
    _validate_insight(result)
    return result


def model_selections(domain: str, payload: Mapping[str, Any]):
    """Yield the model selectors owned by a workflow setting."""
    if domain == "translation":
        for section, role in TRANSLATION_PROVIDER_SECTIONS.items():
            if isinstance(payload.get(section), dict):
                yield role, payload[section]
        proofreading = payload.get("proofreading")
        if isinstance(proofreading, dict) and isinstance(proofreading.get("rounds"), list):
            for row in proofreading["rounds"]:
                if isinstance(row, dict) and "id" in row:
                    yield f"proofreading_{row['id']}", row
    elif domain == "insight":
        for section, role in INSIGHT_ROLES.items():
            if isinstance(payload.get(section), dict):
                yield role, payload[section]
    elif domain == "web_import":
        if isinstance(payload.get("agent"), dict):
            yield "web_import_agent", payload["agent"]
    elif domain in {"browser_dom_agent", FONT_MATCHING}:
        yield domain, payload


def normalize_model_references(domain: str, payload: dict[str, Any]) -> None:
    for _, selection in model_selections(domain, payload):
        if ONLINE_MODEL_ID in selection:
            model_id = online_model_identifier(selection.pop(ONLINE_MODEL_ID))
            previous = selection.get("provider")
            if is_card_id(previous) and previous != model_id:
                raise ValueError("功能的模型卡引用不一致")
            selection["provider"] = model_id


def default_model_provider(role: str) -> str:
    if role == "ocr":
        return ONLINE_SLOT
    for section, domain in INSIGHT_ROLES.items():
        if domain == role:
            return DEFAULT_INSIGHT_SETTINGS[section]["provider"]
    for section, domain in TRANSLATION_PROVIDER_SECTIONS.items():
        if domain == role and role != "ocr":
            return default_translation_settings()[section]["provider"]
    if is_proofreading_provider_domain(role):
        return default_translation_settings()["hqTranslation"]["provider"]
    if role == "web_import_agent":
        return DEFAULT_WEB_IMPORT_SETTINGS["agent"]["provider"]
    if role == "browser_dom_agent":
        return DEFAULT_BROWSER_DOM_AGENT["provider"]
    return "openai" if role == FONT_MATCHING else ""


def project_model_selections(
    domain: str, payload: dict[str, Any], providers: Mapping[str, str],
) -> dict[str, Any]:
    for role, selected in model_selections(domain, payload):
        reference = selected["provider"]
        if reference in providers:
            selected[ONLINE_MODEL_ID] = reference
            selected["provider"] = providers[reference]
        elif reference == ONLINE_SLOT or is_card_id(reference):
            selected["provider"] = default_model_provider(role)
    return payload


def setting_storage_payload(domain: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Store the card reference or local engine as the existing selection scalar."""
    result = deepcopy(dict(payload))
    for _, selection in model_selections(domain, result):
        selection["provider"] = stored_model_selection(selection["provider"])
    if domain == "browser_dom_agent":
        return {"provider": result["provider"]}
    if domain == "web_import":
        result["agent"] = {
            k: v for k, v in result["agent"].items()
            if k not in {"modelName", "customBaseUrl"}
        }
    if domain == "translation":
        for section, provider_domain in TRANSLATION_PROVIDER_SECTIONS.items():
            fields = _PROVIDER_PAYLOAD_FIELDS_BY_DOMAIN[provider_domain]
            result[section] = {k: v for k, v in result[section].items() if k not in fields}
        result["proofreading"]["rounds"] = [
            {k: v for k, v in row.items() if k not in _PROOFREADING_PROVIDER_PAYLOAD_FIELDS}
            for row in result["proofreading"]["rounds"]
        ]
    return result


def stored_model_selection(provider: str) -> str:
    if is_card_id(provider) or provider in {ONLINE_SLOT, "valen"}:
        return provider
    if provider and provider not in {"baidu", *ONLINE_PROVIDERS} and get_provider_manifest(provider).is_local:
        return provider
    return ONLINE_SLOT


def insight_model_options(domain: str) -> dict[str, Any]:
    if domain in {"insight_vlm", "insight_chat"}:
        options = {"openaiOptions": {
            "request": {
                "force_json_output": False,
                "temperature": 0.3 if domain == "insight_vlm" else None,
                "extra_body": {},
            },
            "execution": {"use_stream": True, "rpm_limit": 0, "transport_retries": 3, "business_retries": 3},
        }}
        if domain == "insight_vlm":
            options["imageMaxSize"] = 0
        return options
    options = {"transportRetries": 3, "businessRetries": 3, "timeoutSeconds": 0}
    if domain == "insight_embedding":
        options["rpmLimit"] = 0
    return options


def model_option_defaults(domain: str) -> dict[str, Any]:
    if domain in INSIGHT_ROLES.values():
        return insight_model_options(domain)
    if domain == "ocr":
        return {"sourceLanguage": default_translation_settings()["baiduOcr"]["sourceLanguage"]}
    if domain == "browser_dom_agent":
        return {"openaiOptions": deepcopy(DEFAULT_BROWSER_DOM_AGENT["openaiOptions"])}
    return {}


def compose_editable_settings(
    domain: str, payload: object, providers: Mapping | None = None,
) -> dict[str, Any]:
    """Compose the UI document from stored selections and provider parameters."""
    result = deepcopy(_object(payload, "setting payload"))
    providers = {
        key: {field: value for field, value in row.items() if field != ONLINE_MODEL_ID}
        for key, row in (providers or {}).items()
    }
    if domain == "browser_dom_agent":
        _exact_keys(result, {"provider"}, "browser_dom_agent")
        result = {
            **deepcopy(DEFAULT_BROWSER_DOM_AGENT), **result,
            **deepcopy(dict(providers.get((domain, result["provider"]), {}))),
        }
    if domain == "web_import":
        agent = _object(result["agent"], "web_import.agent")
        _exact_keys(
            agent,
            set(DEFAULT_WEB_IMPORT_SETTINGS["agent"]) - {"modelName", "customBaseUrl"},
            "web_import.agent",
        )
        result["agent"] = {
            **{key: DEFAULT_WEB_IMPORT_SETTINGS["agent"][key]
               for key in ("modelName", "customBaseUrl")},
            **agent,
            **deepcopy(dict(providers.get(("web_import_agent", agent["provider"]), {}))),
        }
    if domain == "translation":
        defaults = default_translation_settings()
        result.setdefault("imageTranslation", {"provider": ONLINE_SLOT})
        for section, provider_domain in TRANSLATION_PROVIDER_SECTIONS.items():
            selected = _object(result[section], f"translation.{section}")
            if provider_domain == "ocr":
                selected.setdefault("provider", ONLINE_SLOT)
            if provider_domain == "image_translation":
                selected.update(image_translation_options(selected))
            fields = _PROVIDER_PAYLOAD_FIELDS_BY_DOMAIN[provider_domain]
            _exact_keys(selected, set(defaults[section]) - fields, f"translation.{section}")
            provider = selected["provider"]
            result[section] = {
                **{key: deepcopy(defaults[section][key]) for key in fields},
                **selected,
                **deepcopy(dict(providers.get((provider_domain, provider), {}))),
            }
        rounds = result["proofreading"]["rounds"]
        for row in rounds:
            _exact_keys(_object(row, "proofreading round"), {"id", "name", "provider"}, "proofreading round")
        result["proofreading"]["rounds"] = [
            {
                **{key: deepcopy(defaults["hqTranslation"][key])
                   for key in _PROOFREADING_PROVIDER_PAYLOAD_FIELDS},
                **row,
                **deepcopy(dict(providers.get((f"proofreading_{row['id']}", row["provider"]), {}))),
            }
            for row in rounds
        ]
    return validate_setting_payload(domain, result)
