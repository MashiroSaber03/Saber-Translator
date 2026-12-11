"""Non-persistent provider diagnostics used by the v2 settings UI."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

import httpx
from PIL import Image, ImageDraw

from src.backend_v2.font_matching.config import DOMAIN as FONT_MATCHING, ONLINE_PROVIDERS, model_supported
from src.backend_v2.font_matching.decisions import DecisionError, OnlineDecisions
from src.backend_v2.settings import online_models
from src.backend_v2.paths import project_root
from src.backend_v2.redaction import redact_sensitive_text
from src.backend_v2.storage.platform_repositories import SettingsRepository
from src.shared.ai_adapters import translate_with_baidu, translate_with_caiyun, translate_with_youdao
from src.shared.baidu_ocr import recognize_text_with_baidu_ocr
from src.shared.ai_image_transport import ImageGenClient
from src.shared.ai_providers import (
    CHAT_CAPABILITY,
    CONNECTION_TEST_CAPABILITY,
    EMBEDDING_CAPABILITY,
    HQ_TRANSLATION_CAPABILITY,
    IMAGE_GEN_CAPABILITY,
    MODEL_FETCH_CAPABILITY,
    PLUGIN_AGENT_CAPABILITY,
    RERANK_CAPABILITY,
    TRANSLATION_CAPABILITY,
    VLM_CAPABILITY,
    VISION_OCR_CAPABILITY,
    WEB_IMPORT_AGENT_CAPABILITY,
    get_provider_manifest,
    normalize_provider_id,
    provider_requires_api_key,
    provider_supports_capability,
    resolve_provider_base_url_for_capability,
)
from src.backend_v2.settings.validation import is_proofreading_provider_domain
from src.shared.ai_transport import (
    AsyncOpenAICompatibleTransport,
    OpenAICompatibleChatTransport,
    ProviderConnectionTestRequest,
    ProviderModelListRequest,
    UnifiedChatRequest,
    UnifiedEmbeddingRequest,
    UnifiedRerankRequest,
    UnifiedVisionRequest,
)
from src.shared.openai_helpers import create_openai_client
from src.shared.openai_options import create_openai_compatible_options, validate_and_clone_openai_extra_body
from src.shared.memory_errors import is_memory_allocation_error
from src.shared.user_logging import log_result, user_log


CONNECTION_TEST_KINDS = frozenset(
    {
        "ollama",
        "sakura",
        "lama_repair",
        "baidu_ocr",
        "ai_vision_ocr",
        "baidu_translate",
        "youdao_translate",
        "ai_translate",
        "firecrawl",
        "web_import_agent",
        "vlm",
        "llm",
        "embedding",
        "reranker",
        "online_model",
        FONT_MATCHING,
    }
)

_CONNECTION_TEST_LABELS = {
    "ollama": "Ollama 翻译",
    "sakura": "Sakura 翻译",
    "lama_repair": "LaMA 文字修复",
    "baidu_ocr": "百度 OCR",
    "ai_vision_ocr": "视觉 OCR",
    "baidu_translate": "百度翻译",
    "youdao_translate": "有道翻译",
    "ai_translate": "AI 翻译",
    "firecrawl": "Firecrawl 网页提取",
    "web_import_agent": "网页导入助手",
    "vlm": "漫画视觉分析",
    "llm": "对话模型",
    "embedding": "文本向量模型",
    "reranker": "重排模型",
    "online_model": "在线模型",
    FONT_MATCHING: "字体匹配",
}

_MODEL_CATALOG_FIELDS = frozenset(
    {"provider", "domain", "baseUrl", "secret"}
)
_CONNECTION_TEST_FIELDS = {
    "ollama": frozenset({"domain", "baseUrl", "model"}),
    "sakura": frozenset({"domain", "baseUrl"}),
    "lama_repair": frozenset(),
    "baidu_ocr": frozenset({"domain", "secret"}),
    "ai_vision_ocr": frozenset(
        {"provider", "domain", "baseUrl", "model", "prompt", "secret"}
    ),
    "baidu_translate": frozenset({"domain", "secret"}),
    "youdao_translate": frozenset({"domain", "secret"}),
    "ai_translate": frozenset(
        {"provider", "domain", "baseUrl", "model", "secret"}
    ),
    "firecrawl": frozenset({"domain", "secret"}),
    "web_import_agent": frozenset(
        {"provider", "domain", "baseUrl", "model", "secret"}
    ),
    "vlm": frozenset({"provider", "domain", "baseUrl", "model", "secret"}),
    "llm": frozenset({"provider", "domain", "baseUrl", "model", "secret"}),
    "embedding": frozenset(
        {"provider", "domain", "baseUrl", "model", "secret"}
    ),
    "reranker": frozenset(
        {"provider", "domain", "baseUrl", "model", "secret"}
    ),
    "online_model": frozenset({"provider", "operation", "baseUrl", "model", "secret", "extraBody"}),
    FONT_MATCHING: frozenset({"provider", "domain", "baseUrl", "model", "secret"}),
}


class DiagnosticRequestError(ValueError):
    """The diagnostic request or selected provider configuration is invalid."""


class ProviderDiagnosticUnavailable(RuntimeError):
    """The selected external provider could not complete a diagnostic request."""


class ProviderDiagnostics:
    """Runs short, connection-bound checks without persisting their results."""

    def __init__(self, settings: SettingsRepository) -> None:
        self.settings = settings
        self.chat = OpenAICompatibleChatTransport()

    def model_catalog(self, body: Mapping[str, object]) -> dict[str, object]:
        self._validate_fields(body, _MODEL_CATALOG_FIELDS)
        if body.get("domain") == FONT_MATCHING:
            adapter = self._font_matching_adapter(body)
            try:
                return {"models": [{"id": name, "name": name} for name in adapter.models()]}
            except DecisionError as exc:
                raise ProviderDiagnosticUnavailable(str(exc)) from exc
        provider = self._provider(body)
        if not provider_supports_capability(provider, MODEL_FETCH_CAPABILITY):
            raise DiagnosticRequestError(f"provider does not support model discovery: {provider}")
        domain = self._optional_string(body, "domain")
        required_capability = self._domain_capability(domain)
        if required_capability and not provider_supports_capability(
            provider,
            required_capability,
        ):
            raise DiagnosticRequestError(f"provider does not support {domain}: {provider}")
        secret = self._secret(body, provider=provider)
        manifest = get_provider_manifest(provider)
        api_key = self._api_key(
            secret,
            field=(
                "ai_vision_api_key"
                if self._optional_string(body, "domain") == "ai_vision_ocr"
                else "api_key"
            ),
        )
        base_url = self._optional_string(body, "baseUrl")
        if provider_requires_api_key(provider, base_url) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if manifest.requires_base_url and not base_url:
            raise DiagnosticRequestError("baseUrl is required")
        try:
            models = self.chat.list_models(
                ProviderModelListRequest(
                    provider=provider,
                    api_key=api_key,
                    base_url=base_url,
                )
            )
        except Exception as exc:
            if is_memory_allocation_error(exc):
                raise
            raise ProviderDiagnosticUnavailable(self._friendly_error(exc)) from exc
        if provider == "openai" and required_capability == IMAGE_GEN_CAPABILITY:
            models = [
                model for model in models
                if model["id"].startswith("gpt-image-") or model["id"] == "chatgpt-image-latest"
            ]
        return {"models": models}

    def connection_test(
        self,
        kind: str,
        body: Mapping[str, object],
    ) -> dict[str, object]:
        if kind not in CONNECTION_TEST_KINDS:
            raise DiagnosticRequestError("unsupported connection test kind")
        self._validate_fields(body, _CONNECTION_TEST_FIELDS[kind])
        label = _CONNECTION_TEST_LABELS[kind]
        user_log("system", f"开始测试「{label}」连接")
        try:
            message = self._run_test(kind, body)
        except (DiagnosticRequestError, LookupError) as exc:
            user_log(
                "warning",
                f"「{label}」连接测试无法执行｜{self._friendly_error(exc)}",
            )
            raise
        except Exception as exc:
            message = self._friendly_error(exc)
            if is_memory_allocation_error(exc):
                user_log("error", f"「{label}」连接测试失败｜{message}")
                raise
            user_log("warning", f"「{label}」连接测试失败｜{message}")
            return {"success": False, "message": message}
        log_result(f"「{label}」连接测试完成", details=(message,))
        return {"success": True, "message": message}

    def _run_test(self, kind: str, body: Mapping[str, object]) -> str:
        if kind == FONT_MATCHING:
            adapter = self._font_matching_adapter(body, require_model=True)
            adapter.test()
            return "已收到图片的原生 Score"
        if kind == "lama_repair":
            return self._test_lama_assets()
        if kind == "firecrawl":
            return self._test_firecrawl(body)
        if kind == "baidu_ocr":
            return self._test_baidu_ocr(body)
        if kind == "baidu_translate":
            return self._test_baidu_translate(body)
        if kind == "youdao_translate":
            return self._test_youdao_translate(body)
        if kind == "embedding":
            return self._test_embedding(body)
        if kind == "reranker":
            return self._test_reranker(body)
        if kind == "online_model":
            return self._test_online_model(body)
        if kind == "ai_vision_ocr":
            return self._test_vision(
                body,
                api_key_field="ai_vision_api_key",
                capability=VISION_OCR_CAPABILITY,
            )
        if kind == "vlm":
            return self._test_vision(
                body,
                api_key_field="api_key",
                capability=VLM_CAPABILITY,
            )

        provider = (
            kind
            if kind in {"ollama", "sakura"}
            else self._provider(body)
        )
        if kind == "ai_translate" and provider == "caiyun":
            secret = self._secret(body, provider=provider)
            api_key = self._api_key(secret)
            if not api_key:
                raise DiagnosticRequestError("API key is required")
            translated = translate_with_caiyun("Hello", "zh", api_key)
            return f"连接成功：{translated}"
        required_capability = {
            "ollama": TRANSLATION_CAPABILITY,
            "sakura": TRANSLATION_CAPABILITY,
            "web_import_agent": WEB_IMPORT_AGENT_CAPABILITY,
            "llm": CHAT_CAPABILITY,
        }.get(kind)
        if kind == "ai_translate":
            required_capability = self._domain_capability(
                self._optional_string(body, "domain") or "translation"
            )
        if required_capability and not provider_supports_capability(
            provider,
            required_capability,
        ):
            raise DiagnosticRequestError(
                f"provider does not support {required_capability}: {provider}"
            )
        if not provider_supports_capability(provider, CONNECTION_TEST_CAPABILITY):
            raise DiagnosticRequestError(f"provider does not support connection tests: {provider}")
        secret = self._secret(body, provider=provider)
        manifest = get_provider_manifest(provider)
        api_key = self._api_key(secret)
        base_url = self._optional_string(body, "baseUrl")
        if provider_requires_api_key(provider, base_url) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if manifest.requires_base_url and not base_url:
            raise DiagnosticRequestError("baseUrl is required")
        model = self._optional_string(body, "model")
        if not model:
            catalog = self.model_catalog(
                {
                    **dict(body),
                    "provider": provider,
                    "secret": secret,
                }
            )
            models = catalog["models"]
            if not isinstance(models, list) or not models:
                raise RuntimeError("no model is available for the connection test")
            first_model = models[0]
            if not isinstance(first_model, Mapping):
                raise RuntimeError("model catalog returned an invalid model")
            model = self._required_string(first_model, "id")
        success, result = self.chat.test_connection(
            ProviderConnectionTestRequest(
                provider=provider,
                api_key=api_key,
                model=model,
                base_url=base_url,
                system_prompt=(
                    "You are a web import assistant."
                    if kind == "web_import_agent"
                    else "Reply briefly."
                ),
            )
        )
        if not success:
            raise RuntimeError(result)
        return f"连接成功：{result}"

    def _test_online_model(self, body: Mapping[str, object]) -> str:
        supplier = self._required_string(body, "provider")
        try:
            operation = online_models.require_operation(supplier, body.get("operation"))
            model = online_models.model_name(supplier, body.get("model"))
            address = online_models.base_url(supplier, body.get("baseUrl", ""))
            extra = validate_and_clone_openai_extra_body(body.get("extraBody", {}))
        except ValueError as exc:
            raise DiagnosticRequestError(str(exc)) from exc
        if extra and not online_models.supports_extra_body(operation):
            raise DiagnosticRequestError("当前模型能力不使用附加请求字段")
        provider = online_models.runtime_provider(supplier)
        secret = self._secret(body, provider=provider)
        self._require_secret_fields(secret, online_models.secret_fields(supplier))
        request = {"provider": provider, "model": model, "baseUrl": address, "secret": secret}
        if operation == "decision":
            return self._run_test(FONT_MATCHING, {**request, "domain": FONT_MATCHING})
        if operation == "ocr":
            return self._test_baidu_ocr(request, model=model)
        if operation == "translation":
            if provider == "caiyun":
                return self._run_test("ai_translate", request)
            key, app_secret = secret.get("api_key", ""), secret.get("app_secret", "")
            return self._run_test(provider, {"secret": (
                {"app_id": key, "app_key": app_secret} if provider == "baidu_translate"
                else {"app_key": key, "app_secret": app_secret}
            )})
        if operation == "embedding":
            return self._test_embedding(request)
        if operation == "rerank":
            return self._test_reranker(request)
        if operation in {"textToImage", "imageToImage"}:
            return self._test_image_gen(request, edit=operation == "imageToImage")
        options = create_openai_compatible_options(extra_body=extra, transport_retries=0, business_retries=0)
        if operation == "vision":
            return self._test_vision(request, api_key_field="api_key", capability=VLM_CAPABILITY, options=options)
        api_key = self._api_key(secret)
        if provider_requires_api_key(provider, address) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if operation == "tools":
            # Use the same Chat Completions tool protocol as the import agent. No tool is executed.
            with create_openai_client(
                api_key=api_key, timeout=30, bypass_proxy=False,
                base_url=resolve_provider_base_url_for_capability(provider, WEB_IMPORT_AGENT_CAPABILITY, address),
            ) as client:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "Call the check tool once before responding."}],
                    tools=[{"type": "function", "function": {"name": "check", "parameters": {"type": "object"}}}],
                    tool_choice="auto",
                    extra_body=extra or None,
                )
            if not response.choices or not response.choices[0].message.tool_calls:
                raise RuntimeError("模型未返回原生工具调用")
            return "已收到原生工具调用"
        result = self.chat.complete(UnifiedChatRequest(
            provider=provider, api_key=api_key, model=model, base_url=address or None,
            messages=[{"role": "user", "content": "Reply with OK."}], openai_options=options,
        ))
        return f"连接成功：{result}"

    def _test_image_gen(self, body: Mapping[str, object], *, edit: bool) -> str:
        provider = self._provider(body)
        api_key = self._api_key(self._secret(body, provider=provider))
        base_url = self._optional_string(body, "baseUrl")
        if provider_requires_api_key(provider, base_url) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if get_provider_manifest(provider).requires_base_url and not base_url:
            raise DiagnosticRequestError("baseUrl is required")
        model = self._required_string(body, "model")

        async def infer() -> bytes:
            async with ImageGenClient(
                provider=provider, api_key=api_key, model=model, base_url=base_url,
                timeout_seconds=120, transport_retries=0, business_retries=0,
            ) as client:
                quality = "low" if provider == "openai" else None
                if not edit:
                    return await client.generate("Draw a blue circle on a plain white background.", quality=quality)
                with TemporaryDirectory(prefix="saber-image-edit-test-") as directory:
                    path = Path(directory) / "test.png"
                    with Image.new("RGB", (256, 256), "white") as image:
                        ImageDraw.Draw(image).ellipse((64, 64, 192, 192), fill="red")
                        image.save(path)
                    return await client.edit(
                        "Change the red circle to blue. Keep the white background.",
                        [path], quality=quality,
                    )

        with Image.open(BytesIO(asyncio.run(infer()))) as result:
            result.load()
            operation = "图生图" if edit else "文生图"
            return f"{operation}成功（{result.width} × {result.height}）"

    def _test_vision(
        self,
        body: Mapping[str, object],
        *,
        api_key_field: str,
        capability: str,
        options=None,
    ) -> str:
        provider = self._provider(body)
        if not provider_supports_capability(provider, capability):
            raise DiagnosticRequestError(f"provider does not support vision: {provider}")
        secret = self._secret(body, provider=provider)
        api_key = self._api_key(secret, field=api_key_field)
        manifest = get_provider_manifest(provider)
        model = self._required_string(body, "model")
        base_url = self._optional_string(body, "baseUrl")
        if provider_requires_api_key(provider, base_url) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if manifest.requires_base_url and not base_url:
            raise DiagnosticRequestError("baseUrl is required")
        with Image.new("RGB", (320, 96), "white") as image:
            ImageDraw.Draw(image).text((16, 32), "Saber OCR test 123", fill="black")
            with BytesIO() as buffer:
                image.save(buffer, "PNG")
                image_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        result = self.chat.complete_vision(
            UnifiedVisionRequest(
                provider=provider,
                api_key=api_key,
                model=model,
                prompt=self._optional_string(body, "prompt")
                or "Read the text in this image.",
                image_base64=image_base64,
                base_url=base_url,
                capability=capability,
                **({"openai_options": options} if options is not None else {}),
            )
        )
        if not isinstance(result, str) or not result.strip():
            raise RuntimeError("vision provider returned no result")
        return f"连接成功：{result}"

    def _test_embedding(self, body: Mapping[str, object]) -> str:
        provider = self._provider(body)
        if not provider_supports_capability(provider, EMBEDDING_CAPABILITY):
            raise DiagnosticRequestError(f"provider does not support embedding: {provider}")
        secret = self._secret(body, provider=provider)
        manifest = get_provider_manifest(provider)
        api_key = self._api_key(secret)
        base_url = self._optional_string(body, "baseUrl")
        if provider_requires_api_key(provider, base_url) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if manifest.requires_base_url and not base_url:
            raise DiagnosticRequestError("baseUrl is required")
        result = asyncio.run(
            AsyncOpenAICompatibleTransport().embed(
                UnifiedEmbeddingRequest(
                    provider=provider,
                    api_key=api_key,
                    model=self._required_string(body, "model"),
                    inputs=["Saber connection test"],
                    base_url=base_url,
                    timeout=30,
                )
            )
        )
        if not result or not result[0]:
            raise RuntimeError("embedding provider returned no vector")
        return f"连接成功：向量维度 {len(result[0])}"

    def _test_reranker(self, body: Mapping[str, object]) -> str:
        provider = self._provider(body)
        if not provider_supports_capability(provider, RERANK_CAPABILITY):
            raise DiagnosticRequestError(f"provider does not support reranking: {provider}")
        secret = self._secret(body, provider=provider)
        manifest = get_provider_manifest(provider)
        api_key = self._api_key(secret)
        base_url = self._optional_string(body, "baseUrl")
        if provider_requires_api_key(provider, base_url) and not api_key:
            raise DiagnosticRequestError("API key is required")
        if manifest.requires_base_url and not base_url:
            raise DiagnosticRequestError("baseUrl is required")
        result = asyncio.run(
            AsyncOpenAICompatibleTransport().rerank(
                UnifiedRerankRequest(
                    provider=provider,
                    api_key=api_key,
                    model=self._required_string(body, "model"),
                    query="manga",
                    documents=["manga translation", "weather report"],
                    top_n=1,
                    base_url=base_url,
                    timeout=30,
                )
            )
        )
        if not result.get("results"):
            raise RuntimeError("reranker returned no results")
        return "连接成功"

    def _test_firecrawl(self, body: Mapping[str, object]) -> str:
        secret = self._secret(body, provider="firecrawl")
        api_key = self._api_key(secret)
        if not api_key:
            raise DiagnosticRequestError("API key is required")
        response = httpx.get(
            "https://api.firecrawl.dev/v2/team/credit-usage",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        response.raise_for_status()
        payload = self._response_object(response, "Firecrawl")
        if payload.get("success") is not True:
            raise RuntimeError("Firecrawl returned an invalid response")
        return "连接成功"

    def _test_baidu_ocr(self, body: Mapping[str, object], *, model: str = "standard") -> str:
        secret = self._secret(body, provider="baidu")
        self._require_secret_fields(secret, {"baidu_api_key", "baidu_secret_key"})
        api_key = self._secret_string(secret, "baidu_api_key")
        secret_key = self._secret_string(secret, "baidu_secret_key")
        if not api_key or not secret_key:
            raise DiagnosticRequestError("Baidu OCR API key and secret key are required")
        with Image.new("RGB", (320, 96), "white") as image, BytesIO() as buffer:
            ImageDraw.Draw(image).text((16, 32), "Saber OCR test 123", fill="black")
            image.save(buffer, "PNG")
            result = recognize_text_with_baidu_ocr(buffer.getvalue(), api_key=api_key, secret_key=secret_key, version=model)
        if not result:
            raise RuntimeError("百度 OCR 未返回识别文字")
        return "连接成功"

    def _test_baidu_translate(self, body: Mapping[str, object]) -> str:
        secret = self._secret(body, provider="baidu_translate")
        self._require_secret_fields(secret, {"app_id", "app_key"})
        app_id = self._secret_string(secret, "app_id")
        app_key = self._secret_string(secret, "app_key")
        if not app_id or not app_key:
            raise DiagnosticRequestError("Baidu Translate app ID and app key are required")
        return f"连接成功：{translate_with_baidu('Hello', 'zh', app_id, app_key)}"

    def _test_youdao_translate(self, body: Mapping[str, object]) -> str:
        secret = self._secret(body, provider="youdao_translate")
        self._require_secret_fields(secret, {"app_key", "app_secret"})
        app_key = self._secret_string(secret, "app_key")
        app_secret = self._secret_string(secret, "app_secret")
        if not app_key or not app_secret:
            raise DiagnosticRequestError("Youdao app key and app secret are required")
        return f"连接成功：{translate_with_youdao('Hello', 'zh', app_key, app_secret)}"

    @staticmethod
    def _test_lama_assets() -> str:
        model_root = project_root() / "models" / "lama"
        candidates = (
            model_root / "inpainting_lama_mpe.ckpt",
            model_root / "big-lama.safetensors",
            model_root.parent / "lama-manga" / "lama-manga.safetensors",
        )
        available = [path.name for path in candidates if path.is_file()]
        if not available:
            raise RuntimeError("LaMA model files are not installed")
        return f"Worker 模型资源可用：{', '.join(available)}"

    def _font_matching_adapter(self, body: Mapping[str, object], *, require_model: bool = False) -> OnlineDecisions:
        provider = self._optional_string(body, "provider")
        if provider not in ONLINE_PROVIDERS or body.get("domain") != FONT_MATCHING:
            raise DiagnosticRequestError("无效的字体匹配服务商")
        model = self._optional_string(body, "model")
        if require_model and not model_supported(provider, model or ""):
            raise DiagnosticRequestError("请选择支持图片和原生 Score 的模型")
        try:
            key = self._api_key(self._secret(body, provider=provider))
        except LookupError:
            key = ""
        if not key:
            raise DiagnosticRequestError("请先填写 API Key")
        try:
            return OnlineDecisions(provider, model or ONLINE_PROVIDERS[provider][1],
                                   self._optional_string(body, "baseUrl") or "", key)
        except ValueError as exc:
            raise DiagnosticRequestError(str(exc)) from exc

    def _secret(
        self,
        body: Mapping[str, object],
        *,
        provider: str,
    ) -> dict[str, Any]:
        raw = body.get("secret")
        if raw is not None:
            if not isinstance(raw, dict):
                raise DiagnosticRequestError("secret must be an object")
            return dict(raw)
        domain = self._optional_string(body, "domain")
        if domain:
            try:
                secret = self.settings.resolve_provider_secret(
                    domain=domain,
                    provider=provider,
                )
                if "app_secret" in secret:
                    if provider == "baidu_translate":
                        return {"app_id": secret["api_key"], "app_key": secret["app_secret"]}
                    if provider == "youdao_translate":
                        return {"app_key": secret["api_key"], "app_secret": secret["app_secret"]}
                return secret
            except LookupError:
                if domain != FONT_MATCHING and not provider_requires_api_key(
                    provider,
                    self._optional_string(body, "baseUrl"),
                ):
                    return {}
                raise
        return {}

    @staticmethod
    def _api_key(
        secret: Mapping[str, object],
        *,
        field: str = "api_key",
    ) -> str:
        ProviderDiagnostics._require_secret_fields(secret, {field})
        return ProviderDiagnostics._secret_string(secret, field)

    @staticmethod
    def _require_secret_fields(
        secret: Mapping[str, object],
        expected: set[str],
    ) -> None:
        if secret and set(secret) != expected:
            raise DiagnosticRequestError(
                "diagnostic secret fields must be exactly: "
                + ", ".join(sorted(expected))
            )

    @staticmethod
    def _secret_string(secret: Mapping[str, object], key: str) -> str:
        value = secret.get(key)
        return value.strip() if isinstance(value, str) else ""

    @staticmethod
    def _provider(body: Mapping[str, object]) -> str:
        provider = normalize_provider_id(
            ProviderDiagnostics._required_string(body, "provider")
        )
        try:
            get_provider_manifest(provider)
        except ValueError as exc:
            raise DiagnosticRequestError(str(exc)) from exc
        return provider

    @staticmethod
    def _required_string(body: Mapping[str, object], key: str) -> str:
        value = body.get(key)
        if not isinstance(value, str) or not value.strip():
            raise DiagnosticRequestError(f"{key} is required")
        return value.strip()

    @staticmethod
    def _optional_string(body: Mapping[str, object], key: str) -> str | None:
        value = body.get(key)
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise DiagnosticRequestError(f"{key} must be a string")
        return value.strip() or None

    @staticmethod
    def _validate_fields(
        body: Mapping[str, object],
        allowed: frozenset[str],
    ) -> None:
        unknown = set(body) - allowed
        if unknown:
            raise DiagnosticRequestError(
                "diagnostic request contains unknown fields: "
                + ", ".join(sorted(unknown))
            )

    @staticmethod
    def _response_object(
        response: httpx.Response,
        provider: str,
    ) -> Mapping[str, object]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"{provider} returned invalid JSON") from exc
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"{provider} returned an invalid response")
        return payload

    @staticmethod
    def _domain_capability(domain: str | None) -> str | None:
        if domain is None:
            return None
        if domain == "translation":
            return TRANSLATION_CAPABILITY
        if domain == "hq" or is_proofreading_provider_domain(domain):
            return HQ_TRANSLATION_CAPABILITY
        capability = {
            "ai_vision_ocr": VISION_OCR_CAPABILITY,
            "plugin_agent": PLUGIN_AGENT_CAPABILITY,
            "browser_dom_agent": PLUGIN_AGENT_CAPABILITY,
            "web_import_agent": WEB_IMPORT_AGENT_CAPABILITY,
            "insight_vlm": VLM_CAPABILITY,
            "insight_chat": CHAT_CAPABILITY,
            "insight_embedding": EMBEDDING_CAPABILITY,
            "insight_reranker": RERANK_CAPABILITY,
            "insight_image_gen": IMAGE_GEN_CAPABILITY,
            "insight_image_edit": IMAGE_GEN_CAPABILITY,
        }.get(domain)
        if capability is None:
            raise DiagnosticRequestError(f"unsupported diagnostic domain: {domain}")
        return capability

    @staticmethod
    def _friendly_error(error: Exception) -> str:
        if isinstance(error, httpx.TimeoutException):
            return "连接超时，请检查网络"
        if isinstance(error, httpx.ConnectError):
            return "无法连接到服务"
        message = redact_sensitive_text(error)
        lowered = message.lower()
        if "429" in lowered or "rate limit" in lowered or "too many requests" in lowered:
            return "服务请求过于频繁，请稍后重试"
        if (
            "401" in lowered
            or "403" in lowered
            or "authentication" in lowered
            or "unauthorized" in lowered
            or "invalid api key" in lowered
        ):
            return "API Key 无效或已过期"
        if "timeout" in lowered:
            return "连接超时，请检查网络"
        if "connect" in lowered or "connection reset" in lowered:
            return "无法连接到服务"
        if any(code in lowered for code in ("500", "502", "503", "504")):
            return "服务暂时不可用，请稍后重试"
        return message
