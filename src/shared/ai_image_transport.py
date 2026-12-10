"""OpenAI Images API and compatible gateway client."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
import io
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
from PIL import Image, ImageOps

from src.shared.ai_providers import (
    IMAGE_GEN_CAPABILITY,
    IMAGE_TO_IMAGE_CAPABILITY,
    TEXT_TO_IMAGE_CAPABILITY,
    get_provider_manifest,
    normalize_provider_id,
    provider_requires_api_key,
    provider_requires_model,
    resolve_provider_base_url_for_capability,
    resolve_provider_endpoint_for_capability,
)
from src.shared.ai_transport import RETRYABLE_EXCEPTIONS, RETRYABLE_STATUS_CODES
from src.shared.http_config import build_httpx_kwargs, is_local_service
from src.shared.openai_rate_limits import SharedRPMLimiter
from src.shared.user_logging import (
    log_model_input,
    log_model_request,
    log_retry,
    user_log,
)

logger = logging.getLogger(__name__)

_ImageUpload = tuple[str, tuple[str, bytes, str]]


class ImageGenBusinessRetryableError(ValueError):
    """仅用于生图结果级别的可重试错误。"""


class ImageGenClient:
    """Return the image bytes from a generation or a reference-image edit."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout_seconds: float = 0,
        transport_retries: int = 3,
        business_retries: int = 3,
        rpm_limit: int = 0,
        credential_version_id: str | None = None,
        stream: bool = False,
    ):
        self.provider = normalize_provider_id(provider)
        self.api_key = api_key.strip()
        self.model = model
        self._base_url = base_url or (
            resolve_provider_base_url_for_capability(
                self.provider,
                IMAGE_GEN_CAPABILITY,
            )
            or ""
        )
        self._timeout = None if timeout_seconds == 0 else timeout_seconds
        self._stream = (
            stream
            and self.provider == "openai"
            and urlparse(self._base_url).hostname == "api.openai.com"
            and self.model.startswith("gpt-image-")
        )
        self._transport_retries = transport_retries
        self._business_retries = business_retries
        self._limiter = SharedRPMLimiter(
            rpm_limit, provider=self.provider, credential_version_id=credential_version_id,
        )
        if is_local_service(self._base_url):
            logger.debug("检测到本地生图服务 (%s)，禁用代理", self._base_url)
        self.client = httpx.AsyncClient(
            **build_httpx_kwargs(self._base_url, self._timeout)
        )
        logger.debug(
            "ImageGenClient 初始化: provider=%s, base_url=%s",
            self.provider,
            self._base_url,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    async def close(self) -> None:
        await self.client.aclose()

    async def __aenter__(self) -> "ImageGenClient":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    def _get_headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", **self._build_multipart_headers()}

    async def generate(
        self,
        prompt: str,
        *,
        quality: str | None = None,
        size: str | None = None,
    ) -> bytes:
        return await self._run(TEXT_TO_IMAGE_CAPABILITY, prompt, (), quality, size)

    async def edit(
        self,
        prompt: str,
        reference_images: Sequence[Path],
        *,
        quality: str | None = None,
        size: str | None = None,
    ) -> bytes:
        if not reference_images:
            raise ValueError("图生图需要至少一张参考图")
        return await self._run(IMAGE_TO_IMAGE_CAPABILITY, prompt, reference_images, quality, size)

    async def _run(
        self,
        operation: str,
        prompt: str,
        reference_images: Sequence[Path],
        quality: str | None,
        size: str | None,
    ) -> bytes:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("image generation prompt must be a non-empty string")
        provider = self.provider
        endpoint = resolve_provider_endpoint_for_capability(provider, operation)
        if not endpoint:
            raise ValueError(f"服务商 '{provider}' 不支持此图像调用")
        if not self.base_url:
            raise ValueError(f"{provider} 生图服务商需要设置 base_url")
        if provider_requires_api_key(provider, self.base_url) and not self.api_key:
            raise ValueError(f"{provider} 生图服务商需要设置 api_key")
        if provider_requires_model(provider) and not self.model.strip():
            raise ValueError(f"{provider} 生图服务商需要设置 model")

        image_field = "image[]" if provider == "openai" else "image"
        uploads = [(image_field, self._image_upload(path)) for path in reference_images]
        request_url = self._build_api_url(endpoint)
        body: dict[str, object] = {"model": self.model, "prompt": prompt, "n": 1}
        if provider != "openai":
            body["response_format"] = "b64_json"
        if self._stream:
            body.update(stream=True, partial_images=1)
        if quality is not None:
            body["quality"] = quality
        if size is not None:
            body["size"] = size

        log_model_input(
            "图像生成",
            (
                f"提示词：{prompt}",
                f"参考图：{len(uploads)} 张",
            ),
        )
        return await self._request_image_bytes(request_url, body, uploads)

    async def _request_image_bytes(
        self,
        request_url: str,
        body: dict[str, object],
        uploads: list[_ImageUpload],
    ) -> bytes:
        last_error: Exception | None = None
        total_attempts = self._business_retries + 1

        for attempt in range(total_attempts):
            log_model_request(
                provider=get_provider_manifest(self.provider).display_name,
                model=self.model,
                stream=self._stream,
                attempt=attempt + 1,
                total_attempts=total_attempts,
            )
            try:
                payload = await self._request_generation_payload(request_url, body, uploads)
                if not self._payload_has_result(payload):
                    raise ImageGenBusinessRetryableError(f"{self.provider} 返回中没有图片结果")
                try:
                    image_bytes = await self._extract_image_bytes_from_payload(payload)
                    user_log(
                        "model",
                        f"生图模型返回图片｜{len(image_bytes) / 1024:.1f} KiB",
                    )
                    if isinstance(payload.get("usage"), dict):
                        user_log("model", "生图用量｜" + json.dumps(payload["usage"], ensure_ascii=False))
                    return image_bytes
                except ValueError as exc:
                    raise ImageGenBusinessRetryableError(str(exc)) from exc
            except ImageGenBusinessRetryableError as exc:
                last_error = exc
                if attempt >= total_attempts - 1:
                    break
                logger.debug("生图结果校验失败：%s", exc)
                log_retry("图像生成", attempt + 2, total_attempts, exc)
                await asyncio.sleep(1)

        if last_error:
            raise last_error
        raise RuntimeError("生图响应为空")

    async def _request_generation_payload(
        self,
        request_url: str,
        body: dict[str, object],
        uploads: list[_ImageUpload],
    ) -> dict[str, Any]:

        for attempt in range(self._transport_retries + 1):
            await self._limiter.wait()
            try:
                streamed_payload = None
                if self._stream:
                    response, streamed_payload = await self._request_stream(request_url, body, uploads)
                elif uploads:
                    response = await self.client.post(
                        request_url,
                        headers=self._build_multipart_headers(),
                        data=body,
                        files=uploads,
                    )
                else:
                    response = await self.client.post(
                        request_url,
                        headers=self._get_headers(),
                        json=body,
                    )

                if (
                    response.status_code in RETRYABLE_STATUS_CODES
                    and attempt < self._transport_retries
                ):
                    user_log(
                        "warning",
                        f"生图服务暂时返回 HTTP {response.status_code}｜"
                        f"{2 ** attempt} 秒后重试｜第 {attempt + 1}/{self._transport_retries} 次重试",
                    )
                    await asyncio.sleep(2 ** attempt)
                    continue

                payload = (
                    streamed_payload
                    if streamed_payload is not None
                    else self._decode_response_payload(response)
                )
                self._raise_api_error_if_needed(response, payload)
                return payload
            except RETRYABLE_EXCEPTIONS as exc:
                if attempt < self._transport_retries:
                    user_log(
                        "warning",
                        f"生图网络请求失败（{type(exc).__name__}）｜"
                        f"{2 ** attempt} 秒后重试｜第 {attempt + 1}/{self._transport_retries} 次重试",
                    )
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError("生图传输重试耗尽")

    async def _request_stream(
        self,
        request_url: str,
        body: dict[str, object],
        uploads: list[_ImageUpload],
    ) -> tuple[httpx.Response, dict[str, Any] | None]:
        request = (
            {"headers": self._build_multipart_headers(), "data": body, "files": uploads}
            if uploads else {"headers": self._get_headers(), "json": body}
        )
        async with self.client.stream("POST", request_url, **request) as response:
            if not response.is_success or "text/event-stream" not in response.headers.get("content-type", ""):
                await response.aread()
                return response, None
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("type") in {"image_edit.completed", "image_generation.completed"}:
                    return response, {
                        "data": [{"b64_json": event.get("b64_json")}],
                        "usage": event.get("usage"),
                    }
                if event.get("type") == "error":
                    return response, {
                        "error": event.get("error") or {"message": event.get("message", "生图失败")},
                    }
            raise httpx.RemoteProtocolError("生图流在返回完整图像前结束")

    def _build_multipart_headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def _image_upload(self, image_path: Path) -> tuple[str, bytes, str]:
        image_bytes, media_type = self._read_image_bytes(image_path)
        extensions, preferred_extension = {
            "image/png": ({".png"}, ".png"),
            "image/jpeg": ({".jpg", ".jpeg"}, ".jpg"),
            "image/webp": ({".webp"}, ".webp"),
        }[media_type]
        filename = image_path.name
        if image_path.suffix.lower() not in extensions:
            filename = f"{image_path.stem}{preferred_extension}"
        return filename, image_bytes, media_type

    def _read_image_bytes(self, image_path: Path) -> tuple[bytes, str]:
        data = image_path.read_bytes()
        if not data:
            raise ValueError("reference image is empty")
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return data, "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return data, "image/jpeg"
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            return data, "image/webp"
        try:
            with Image.open(io.BytesIO(data)) as image:
                normalized = ImageOps.exif_transpose(image)
                normalized.load()
                normalized = normalized.convert("RGBA" if normalized.has_transparency_data else "RGB")
                output = io.BytesIO()
                normalized.save(output, format="PNG")
        except (OSError, ValueError) as exc:
            raise ValueError("reference image format is unsupported") from exc
        converted = output.getvalue()
        if not converted:
            raise ValueError("reference image conversion produced an empty image")
        return converted, "image/png"

    def _build_api_url(self, route: str) -> str:
        parsed = urlparse(self.base_url.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("image generation base_url must be an absolute HTTP URL")
        if parsed.params or parsed.query or parsed.fragment:
            raise ValueError(
                "image generation base_url must not contain params, query, "
                "or fragment"
            )
        path = parsed.path.rstrip("/")
        route_path = route.lstrip("/")
        new_path = f"{path}/{route_path}" if path else f"/{route_path}"
        return urlunparse(parsed._replace(path=new_path, params="", query="", fragment=""))

    def _payload_has_result(self, payload: dict[str, Any]) -> bool:
        return bool(self._extract_result_items(payload))

    def _extract_result_items(
        self,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        data = payload.get("data")
        if data is None:
            return []
        if not isinstance(data, list):
            raise ValueError("image generation response data must be an array")
        if not data:
            return []
        if len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError("image generation response must contain one image object")
        return data

    def _extract_error_message(self, payload: dict[str, Any]) -> str:
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            return message.strip() if isinstance(message, str) else ""
        if isinstance(error, str):
            return error.strip()
        return ""

    def _raise_api_error_if_needed(
        self,
        response: httpx.Response,
        payload: dict[str, Any],
    ) -> None:
        error_message = self._extract_error_message(payload)
        if len(self.api_key) >= 4:
            error_message = error_message.replace(self.api_key, "[REDACTED]")
        if response.status_code >= 400:
            if error_message:
                raise ValueError(error_message)
            raise ValueError(f"{self.provider} 请求失败: HTTP {response.status_code}")
        if error_message and not self._payload_has_result(payload):
            raise ValueError(error_message)

    def _decode_response_payload(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError(f"{self.provider} 返回了非 JSON 响应") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{self.provider} 响应必须是 JSON 对象")
        return payload

    async def _extract_image_bytes_from_payload(
        self,
        payload: dict[str, Any],
    ) -> bytes:
        items = self._extract_result_items(payload)
        if not items:
            raise ValueError(f"{self.provider} 返回中没有图片数据")

        image_item = items[0]
        keys = {key for key in ("b64_json", "url") if key in image_item}
        if len(keys) != 1:
            raise ValueError("image result must contain exactly one of b64_json or url")
        if "b64_json" in keys:
            encoded = image_item["b64_json"]
            if not isinstance(encoded, str) or not encoded:
                raise ValueError("image b64_json must be a non-empty string")
            try:
                result = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError("image b64_json is invalid") from exc
            if not result:
                raise ValueError("image b64_json decoded to empty bytes")
            return result

        image_url = image_item["url"]
        if not isinstance(image_url, str) or not image_url.strip():
            raise ValueError("image url must be a non-empty string")
        return await self._download_image_asset(image_url)

    async def _download_image_asset(self, asset_value: str) -> bytes:
        asset_value = asset_value.strip()
        if not asset_value:
            raise ValueError("图片资源为空")

        if asset_value.startswith("data:image/"):
            header, separator, encoded = asset_value.partition(",")
            if not separator or not header.endswith(";base64") or not encoded:
                raise ValueError("image data URL is invalid")
            try:
                result = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError("image data URL contains invalid base64") from exc
            if not result:
                raise ValueError("image data URL decoded to empty bytes")
            return result

        parsed = urlparse(asset_value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("image URL must be an absolute HTTP URL")
        async with httpx.AsyncClient(
            **build_httpx_kwargs(asset_value, self._timeout)
        ) as http_client:
            response = await http_client.get(asset_value)
            response.raise_for_status()
            if not response.content:
                raise ValueError("downloaded image is empty")
            return response.content
