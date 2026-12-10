import base64
import json
from dataclasses import replace
from io import BytesIO
import unittest
from unittest import mock
from pathlib import Path
import tempfile

import httpx
from PIL import Image

from src.shared import ai_providers
from src.shared.ai_image_transport import ImageGenClient


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class SharedProviderRegistryImageGenTests(unittest.TestCase):
    def test_shared_registry_exposes_openai_compatible_image_gen_providers(self) -> None:
        from src.shared.ai_providers import (
            IMAGE_GEN_CAPABILITY,
            get_provider_manifest,
            provider_supports_capability,
            resolve_provider_base_url_for_capability,
        )

        self.assertTrue(provider_supports_capability("gpt2api", IMAGE_GEN_CAPABILITY))
        self.assertTrue(provider_supports_capability("newapi", IMAGE_GEN_CAPABILITY))
        self.assertTrue(provider_supports_capability("custom", IMAGE_GEN_CAPABILITY))
        self.assertTrue(provider_supports_capability("openai", IMAGE_GEN_CAPABILITY))
        self.assertFalse(provider_supports_capability("qwen", IMAGE_GEN_CAPABILITY))
        self.assertEqual(
            resolve_provider_base_url_for_capability("openai", IMAGE_GEN_CAPABILITY),
            "https://api.openai.com/v1",
        )
        self.assertEqual(
            get_provider_manifest("gpt2api").default_models.get("image_gen", ""),
            "gpt-image-2",
        )
        self.assertEqual(
            get_provider_manifest("newapi").default_models.get("image_gen", ""),
            "",
        )
        self.assertIsNone(resolve_provider_base_url_for_capability("gpt2api", IMAGE_GEN_CAPABILITY))
        self.assertIsNone(resolve_provider_base_url_for_capability("newapi", IMAGE_GEN_CAPABILITY))


class MangaInsightImageGenClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_openai_stream_waits_for_completed_image(self) -> None:
        async with ImageGenClient(
            provider="openai", api_key="test-key", model="gpt-image-2.6-sunburst",
            stream=True, transport_retries=0,
        ) as client:
            events = [
                {"type": "image_edit.partial_image", "b64_json": base64.b64encode(b"partial").decode()},
                {"type": "image_edit.completed", "b64_json": base64.b64encode(b"full image").decode()},
            ]
            def respond(request):
                self.assertEqual(request.url.path, "/v1/images/edits")
                self.assertIn(b'name="stream"\r\n\r\ntrue', request.content)
                self.assertIn(b'name="partial_images"\r\n\r\n1', request.content)
                self.assertIn(b'name="size"\r\n\r\n1024x1536', request.content)
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"},
                    text="".join("data: " + json.dumps(event) + "\n\n" for event in events),
                )
            await client.client.aclose()
            client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "page.png"
                with Image.new("RGB", (32, 48)) as page:
                    page.save(path)
                self.assertEqual(await client.edit("画一页漫画", [path], size="1024x1536"), b"full image")
                events.pop()
                with self.assertRaisesRegex(httpx.RemoteProtocolError, "完整图像前结束"):
                    await client.edit("画一页漫画", [path], size="1024x1536")

    async def test_gif_upload_uses_a_single_png_frame_with_transparency(self) -> None:
        async with ImageGenClient(provider="openai", api_key="test-key", model="gpt-image-2") as client:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "reference.gif"
                with Image.new("RGBA", (16, 16)) as first, Image.new("RGBA", (16, 16), "blue") as second:
                    first.putpixel((5, 5), (255, 0, 0, 255))
                    first.save(path, save_all=True, append_images=[second], duration=100)
                with Image.open(path) as animated:
                    self.assertEqual(animated.n_frames, 2)
                filename, data, content_type = client._image_upload(path)
                self.assertEqual((filename, content_type), ("reference.png", "image/png"))
                with Image.open(BytesIO(data)) as uploaded:
                    self.assertEqual(uploaded.n_frames, 1)
                    self.assertEqual(uploaded.getpixel((0, 0))[3], 0)
                    self.assertEqual(uploaded.getpixel((5, 5)), (255, 0, 0, 255))

    async def test_local_custom_provider_omits_empty_authorization_header(self) -> None:
        client = ImageGenClient(
            provider="custom",
            api_key="",
            model="local-image-model",
            base_url="http://127.0.0.1:5300/v1",
        )
        try:
            self.assertEqual(client._get_headers(), {"Content-Type": "application/json"})
            self.assertEqual(client._build_multipart_headers(), {})
        finally:
            await client.close()

    async def test_reference_images_normalize_tiff_and_bmp_to_png(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
        )
        try:
            with tempfile.TemporaryDirectory() as directory:
                for filename, image_format in (
                    ("reference.tiff", "TIFF"),
                    ("reference.bmp", "BMP"),
                ):
                    with self.subTest(image_format=image_format):
                        path = Path(directory, filename)
                        with Image.new("RGB", (12, 8), (20, 40, 60)) as image:
                            image.save(path, format=image_format)
                        name, data, mime = client._image_upload(path)
                        self.assertEqual(mime, "image/png")
                        self.assertTrue(name.endswith(".png"))
                        self.assertTrue(data.startswith(b"\x89PNG"))
        finally:
            await client.close()

    async def test_reference_image_rejects_non_image_data(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
        )
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory, "invalid.tiff")
                path.write_bytes(b"not an image")
                with self.assertRaisesRegex(ValueError, "format is unsupported"):
                    client._read_image_bytes(path)
        finally:
            await client.close()

    async def test_image_gen_client_uses_configured_unlimited_timeout(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
            transport_retries=10,
            business_retries=10,
            timeout_seconds=0,
        )
        try:
            self.assertIsNone(client._timeout)
            self.assertEqual(client._transport_retries, 10)
            self.assertEqual(client._business_retries, 10)
            self.assertEqual(client.base_url, "https://gateway.example.com")
        finally:
            await client.close()

    async def test_image_gen_client_uses_generations_route_without_references(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
        )
        try:
            post_mock = mock.AsyncMock(
                return_value=FakeResponse(
                    200,
                    {"data": [{"url": "data:image/png;base64,aGVsbG8="}]},
                )
            )
            client.client.post = post_mock

            result = await client.generate("draw something")
        finally:
            await client.close()

        self.assertEqual(result, b"hello")
        post_mock.assert_awaited_once()
        self.assertEqual(post_mock.await_args.args[0], "https://gateway.example.com/images/generations")
        self.assertEqual(post_mock.await_args.kwargs["json"]["model"], "gpt-image-2")
        self.assertEqual(post_mock.await_args.kwargs["json"]["prompt"], "draw something")
        self.assertNotIn("images", post_mock.await_args.kwargs["json"])

    async def test_image_gen_client_uses_edits_route_with_references(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "reference.png")
            with Image.new("RGB", (32, 32), "white") as reference:
                reference.save(path)
            reference_bytes = path.read_bytes()

            for provider, base_url, expected_url, field in (
                ("gpt2api", "https://gateway.example.com/v1", "https://gateway.example.com/v1", "image"),
                ("openai", None, "https://api.openai.com/v1", "image[]"),
            ):
                with self.subTest(provider=provider):
                    async with ImageGenClient(
                        provider=provider, api_key="test-key", model="gpt-image-2", base_url=base_url,
                    ) as client:
                        post = mock.AsyncMock(return_value=FakeResponse(
                            200, {"data": [{"b64_json": base64.b64encode(reference_bytes).decode()}]},
                        ))
                        client.client.post = post
                        result = await client.edit("draw something", [path])

                    self.assertEqual(result, reference_bytes)
                    post.assert_awaited_once()
                    self.assertEqual(post.await_args.args[0], f"{expected_url}/images/edits")
                    kwargs = post.await_args.kwargs
                    self.assertEqual(kwargs["headers"], {"Authorization": "Bearer test-key"})
                    self.assertEqual(kwargs["data"]["prompt"], "draw something")
                    self.assertEqual(
                        kwargs["data"].get("response_format"), None if provider == "openai" else "b64_json",
                    )
                    self.assertEqual(kwargs["files"], [(field, ("reference.png", reference_bytes, "image/png"))])

    async def test_image_generation_uses_the_endpoint_declared_for_the_operation(self) -> None:
        manifest = ai_providers.get_provider_manifest("custom")
        endpoints = {**manifest.capability_endpoints, ai_providers.TEXT_TO_IMAGE_CAPABILITY: "/create-art"}
        with mock.patch.dict(ai_providers._PROVIDERS, {"custom": replace(manifest, capability_endpoints=endpoints)}):
            async with ImageGenClient(
                provider="custom", api_key="test-key", model="illustrator", base_url="https://gateway.example.com/v1",
            ) as client:
                post = mock.AsyncMock(return_value=FakeResponse(200, {"data": [{"b64_json": "aGVsbG8="}]}))
                client.client.post = post
                self.assertEqual(await client.generate("draw something"), b"hello")
                self.assertEqual(post.await_args.args[0], "https://gateway.example.com/v1/create-art")

    async def test_openai_generation_uses_native_image_response(self) -> None:
        async with ImageGenClient(
            provider="openai", api_key="test-key", model="gpt-image-2.6-sunburst",
        ) as client:
            post = mock.AsyncMock(return_value=FakeResponse(200, {"data": [{"b64_json": "aGVsbG8="}]}))
            client.client.post = post
            self.assertEqual(await client.generate("draw something"), b"hello")
        self.assertEqual(post.await_args.args[0], "https://api.openai.com/v1/images/generations")
        self.assertNotIn("response_format", post.await_args.kwargs["json"])

    async def test_image_gen_client_retries_empty_business_result_only(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
            transport_retries=0,
            business_retries=1,
            timeout_seconds=0,
        )
        try:
            post_mock = mock.AsyncMock(
                side_effect=[
                    FakeResponse(200, {"data": []}),
                    FakeResponse(200, {"data": [{"url": "data:image/png;base64,aGVsbG8="}]}),
                ]
            )
            client.client.post = post_mock

            result = await client.generate("draw something")
        finally:
            await client.close()

        self.assertEqual(result, b"hello")
        self.assertEqual(post_mock.await_count, 2)

    async def test_image_gen_client_retries_transport_failures_without_spending_business_retry(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
            transport_retries=1,
            business_retries=0,
            timeout_seconds=0,
        )
        try:
            post_mock = mock.AsyncMock(
                side_effect=[
                    httpx.ReadTimeout("timeout"),
                    FakeResponse(200, {"data": [{"url": "data:image/png;base64,aGVsbG8="}]}),
                ]
            )
            client.client.post = post_mock

            result = await client.generate("draw something")
        finally:
            await client.close()

        self.assertEqual(result, b"hello")
        self.assertEqual(post_mock.await_count, 2)

    async def test_image_gen_client_does_not_business_retry_non_retryable_api_errors(self) -> None:
        client = ImageGenClient(
            provider="gpt2api",
            api_key="test-key",
            model="gpt-image-2",
            base_url="https://gateway.example.com",
            transport_retries=0,
            business_retries=10,
            timeout_seconds=0,
        )
        try:
            post_mock = mock.AsyncMock(return_value=FakeResponse(
                401, {"error": {"message": "unauthorized: test-key"}},
            ))
            client.client.post = post_mock

            with self.assertRaisesRegex(ValueError, r"unauthorized: \[REDACTED\]"):
                await client.generate("draw something")
        finally:
            await client.close()

        self.assertEqual(post_mock.await_count, 1)
        self.assertEqual(client._transport_retries, 0)

    async def test_image_gen_client_supports_newapi_with_same_openai_compatible_routes(self) -> None:
        client = ImageGenClient(
            provider="newapi",
            api_key="test-key",
            model="flux-dev",
            base_url="https://newapi.example.com/v1",
        )
        try:
            post_mock = mock.AsyncMock(
                return_value=FakeResponse(
                    200,
                    {"data": [{"url": "data:image/png;base64,aGVsbG8="}]},
                )
            )
            client.client.post = post_mock

            result = await client.generate("draw something")
        finally:
            await client.close()

        self.assertEqual(result, b"hello")
        post_mock.assert_awaited_once()
        self.assertEqual(post_mock.await_args.args[0], "https://newapi.example.com/v1/images/generations")
        self.assertEqual(post_mock.await_args.kwargs["json"]["model"], "flux-dev")
        self.assertEqual(post_mock.await_args.kwargs["json"]["prompt"], "draw something")

    async def test_image_gen_client_requires_model_before_request(self) -> None:
        async with ImageGenClient(
            provider="newapi",
            api_key="test-key",
            model="",
            base_url="https://newapi.example.com",
        ) as client:
            with self.assertRaisesRegex(ValueError, "需要设置 model"):
                await client.generate("draw something")


class ImageGenDiagnosticsTests(unittest.TestCase):
    def test_openai_image_model_catalog_filters_chat_models(self) -> None:
        from src.backend_v2.settings.diagnostics import ProviderDiagnostics

        diagnostics = ProviderDiagnostics(mock.Mock())
        models = [
            {"id": "gpt-4o", "name": "gpt-4o"},
            {"id": "gpt-image-2.6-sunburst", "name": "gpt-image-2.6-sunburst"},
        ]
        with mock.patch.object(diagnostics.chat, "list_models", return_value=models):
            request = {"provider": "openai", "secret": {"api_key": "test-key"}}
            self.assertEqual(diagnostics.model_catalog(request)["models"], models)
            self.assertEqual(
                diagnostics.model_catalog({**request, "domain": "insight_image_gen"})["models"], models[1:],
            )

    def test_image_diagnostic_edits_a_real_upload_and_uses_no_retries(self) -> None:
        from src.backend_v2.settings.diagnostics import ProviderDiagnostics

        async def edit(client, prompt, reference_images, *, quality):
            self.assertEqual(client._transport_retries, 0)
            self.assertEqual(client._business_retries, 0)
            self.assertEqual(quality, "low")
            with Image.open(reference_images[0]) as source, BytesIO() as output:
                self.assertEqual(source.getpixel((128, 128)), (255, 0, 0))
                source.save(output, format="PNG")
                return output.getvalue()

        diagnostics = ProviderDiagnostics(mock.Mock())
        with mock.patch(
            "src.shared.ai_image_transport.ImageGenClient.edit",
            autospec=True, side_effect=edit,
        ) as edit_call:
            result = diagnostics.connection_test("online_model", {
                "provider": "openai", "model": "gpt-image-2.6-sunburst", "operation": "imageToImage",
                "secret": {"api_key": "test-key"},
            })
        self.assertTrue(result["success"])
        edit_call.assert_awaited_once()

    def test_text_to_image_diagnostic_uses_generation_on_the_same_model(self) -> None:
        from src.backend_v2.settings.diagnostics import ProviderDiagnostics

        with Image.new("RGB", (256, 256), "blue") as image, BytesIO() as buffer:
            image.save(buffer, format="PNG")
            png = buffer.getvalue()
        with mock.patch.object(ImageGenClient, "generate", autospec=True, return_value=png) as generate, \
             mock.patch.object(ImageGenClient, "edit", autospec=True) as edit:
            result = ProviderDiagnostics(mock.Mock()).connection_test("online_model", {
                "provider": "openai", "model": "gpt-image-2.6-sunburst", "operation": "textToImage",
                "secret": {"api_key": "test-key"},
            })
        self.assertTrue(result["success"])
        generate.assert_awaited_once()
        edit.assert_not_called()

    def test_continuation_uses_the_matching_frozen_card_and_credential(self) -> None:
        from src.backend_v2.insight.continuation import DefaultContinuationAlgorithms

        fields = {
            "provider": "openai", "model_name": "same-image-model", "custom_base_url": "",
            "transport_retries": 0, "business_retries": 0, "timeout_seconds": 30,
        }
        algorithm = DefaultContinuationAlgorithms()
        reference = Path("reference.png")
        with mock.patch.object(ImageGenClient, "generate", autospec=True, return_value=b"generated") as generate, \
             mock.patch.object(ImageGenClient, "edit", autospec=True, return_value=b"edited") as edit:
            assert algorithm.generate_image(
                prompt="Draw a circle", reference_paths=[], config={"imageGen": {**fields, "api_key": "generate-key"}},
            ) == b"generated"
            assert algorithm.generate_image(
                prompt="Change the circle", reference_paths=[reference],
                config={"imageEdit": {**fields, "api_key": "edit-key"}},
            ) == b"edited"
        assert generate.await_args.args[0].api_key == "generate-key"
        assert edit.await_args.args[0].api_key == "edit-key"
