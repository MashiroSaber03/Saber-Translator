from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest import mock

from PIL import Image
import pytest
import requests

from src.core import translation
from src.shared.baidu_ocr import BaiduOCRInterface
from src.shared.baidu_translate import BaiduTranslateInterface
from src.interfaces.ocr_48px.interface import Model48pxOCR
from src.shared.youdao_translate import YoudaoTranslateInterface
from src.interfaces.paddle_ocr_onnx_interface import PaddleOCRHandlerONNX
from src.interfaces.paddleocr_vl_interface import PaddleOCRVLHandler
from src.shared import ai_adapters, constants
from src.shared.ai_providers import TRANSLATION_CAPABILITY
from src.shared.ai_transport import UnifiedChatRequest
from src.shared.openai_execution import (
    OpenAICompatibleBusinessRetryableError,
    OpenAICompatibleSyncExecutor,
)
from src.shared.openai_options import create_openai_compatible_options


def test_batch_parser_rejects_missing_translation_items() -> None:
    with pytest.raises(
        OpenAICompatibleBusinessRetryableError,
        match="翻译数量不匹配",
    ):
        translation._parse_batch_translation_response(
            "<|1|>第一条",
            texts=["一", "二"],
            use_json_format=False,
        )


def test_paddle_ocr_strict_mode_propagates_per_bubble_failure() -> None:
    handler = PaddleOCRHandlerONNX()
    handler.initialized = True
    handler.text_recognizer = mock.Mock(side_effect=RuntimeError("rapidocr failed"))
    handler._global_config = SimpleNamespace(use_preprocess_img=False)
    image = Image.new("RGB", (16, 16), "white")
    try:
        with pytest.raises(RuntimeError, match="rapidocr failed"):
            handler.recognize_text_with_details(
                image,
                [(0, 0, 16, 16)],
                [[{
                    "polygon": [[1, 1], [15, 1], [15, 15], [1, 15]],
                    "direction": "h",
                }]],
            )
    finally:
        image.close()


def test_48px_ocr_strict_mode_propagates_model_failure() -> None:
    handler = Model48pxOCR()
    handler.initialized = True
    handler.device = "cpu"
    handler.model = mock.Mock()
    handler.model.infer_beam_batch_tensor.side_effect = RuntimeError(
        "48px inference failed"
    )
    image = Image.new("RGB", (16, 16), "white")
    try:
        with pytest.raises(RuntimeError, match="48px inference failed"):
            handler.recognize_text_with_details(
                image,
                [(0, 0, 16, 16)],
            )
    finally:
        image.close()


def test_paddleocr_vl_strict_mode_propagates_per_bubble_failure() -> None:
    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.model = mock.Mock()
    handler._recognize_single = mock.Mock(
        side_effect=RuntimeError("paddleocr-vl failed")
    )
    image = Image.new("RGB", (16, 16), "white")
    try:
        with pytest.raises(RuntimeError, match="paddleocr-vl failed"):
            handler.recognize_text(
                image,
                [(0, 0, 16, 16)],
                "japanese",
            )
    finally:
        image.close()


def test_baidu_ocr_provider_error_is_not_reported_as_empty_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = mock.Mock()
    response.json.return_value = {
        "error_code": 216100,
        "error_msg": "invalid language",
    }
    response.raise_for_status.return_value = None
    monkeypatch.setattr(
        "src.shared.baidu_ocr.requests.post",
        mock.Mock(return_value=response),
    )
    interface = BaiduOCRInterface("api-key", "secret-key")
    interface.access_token = "token"

    with pytest.raises(RuntimeError, match="216100"):
        interface.recognize_text(b"image")


def test_ai_vision_provider_failure_is_not_reported_as_empty_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.interfaces.vision_interface import call_ai_vision_ocr_service

    monkeypatch.setattr(
        "src.interfaces.vision_interface._transport.complete_vision",
        mock.Mock(side_effect=RuntimeError("vision provider failed")),
    )
    image = Image.new("RGB", (16, 16), "white")
    try:
        with pytest.raises(RuntimeError, match="vision provider failed"):
            call_ai_vision_ocr_service(
                image,
                provider="custom",
                api_key="key",
                model_name="model",
                prompt="OCR",
                custom_base_url="https://example.com/v1",
                openai_options=create_openai_compatible_options(
                    business_retries=0,
                    transport_retries=0,
                ),
            )
    finally:
        image.close()


@pytest.mark.parametrize(
    ("output", "json_mode"), [("<NO_TEXT>", False), ('{"extracted_text": ""}', True)],
)
def test_ai_vision_accepts_explicit_no_text_without_retrying(monkeypatch, output, json_mode):
    from src.interfaces.vision_interface import call_ai_vision_ocr_service

    complete = mock.Mock(return_value=output)
    monkeypatch.setattr("src.interfaces.vision_interface._transport.complete_vision", complete)
    with Image.new("RGB", (16, 16), "white") as image:
        assert call_ai_vision_ocr_service(
            image,
            provider="openai",
            api_key="key",
            model_name="model",
            prompt="Only visible text",
            openai_options=create_openai_compatible_options(force_json_output=json_mode),
        ) == ""
    assert complete.call_count == 1
    prompt = complete.call_args.args[0].prompt
    assert prompt.startswith("Only visible text")
    assert "不要纠正、补全或续写" in prompt
    assert output in prompt


@pytest.mark.parametrize("mode", ["RGB", "L", "P", "LA", "RGBA"])
def test_ai_vision_checks_source_pixels_before_submitting_manual_boxes(monkeypatch, mode):
    from src.core.ocr import recognize_ocr_results_in_bubbles

    def read(image, **_kwargs):
        assert image.mode == "RGB"
        return "a"

    recognize = mock.Mock(side_effect=read)
    monkeypatch.setattr("src.core.ocr.call_ai_vision_ocr_service", recognize)
    with Image.new("RGB", (144, 64), "white") as image:
        image.paste("black", (0, 16, 144, 18))
        image.paste("black", (0, 46, 144, 48))
        image.putpixel((90, 44), (0, 0, 0))
        with image.convert(mode) as source:
            results = recognize_ocr_results_in_bubbles(
                source,
                [(12, 8, 132, 26), (12, 38, 132, 56)],
                ocr_engine="ai_vision",
                ai_vision_provider="openai",
                ai_vision_api_key="key",
                ai_vision_model_name="model",
                ai_vision_ocr_prompt="Only visible text",
            )
    assert [result.text for result in results] == ["", "a"]
    assert recognize.call_count == 1


@pytest.mark.parametrize(
    ("crop_size", "minimum", "expected_size", "margin"),
    [
        ((16, 80), 32, (48, 176), 8),
        ((80, 16), 32, (176, 48), 8),
        ((100, 40), 32, (100, 40), 0),
        ((40, 100), 32, (40, 100), 0),
        ((24, 24), 32, (32, 32), 0),
        ((16, 80), 0, (16, 80), 0),
        ((16, 80), 96, (96, 480), 0),
    ],
)
def test_ai_vision_pads_only_thin_text_regions(monkeypatch, crop_size, minimum, expected_size, margin):
    from src.core.ocr import recognize_ocr_results_in_bubbles

    background = (26, 44, 65)
    width, height = crop_size
    with Image.new("RGB", crop_size, background) as source:
        source.paste("white", (4, 4, 8, 8))
        scale = max(1, minimum / min(crop_size))
        content_size = (int(width * scale), int(height * scale))
        with source.resize(content_size, Image.Resampling.LANCZOS) as resized:
            expected_pixels = resized.tobytes()

        def recognize(image, **_kwargs):
            assert image.size == expected_size
            assert image.getpixel((0, 0)) == background
            with image.crop((margin, margin, image.width - margin, image.height - margin)) as content:
                assert content.tobytes() == expected_pixels
            return "text"

        monkeypatch.setattr("src.core.ocr.call_ai_vision_ocr_service", recognize)
        result = recognize_ocr_results_in_bubbles(
            source, [(0, 0, width, height)],
            ocr_engine="ai_vision", ai_vision_provider="openai", ai_vision_api_key="key",
            ai_vision_model_name="model", ai_vision_ocr_prompt="Only visible text",
            ai_vision_min_image_size=minimum,
        )
    assert result[0].text == "text"


def test_batch_parser_accepts_unambiguous_short_number_prefixes() -> None:
    assert translation._parse_batch_translation_response(
        "<1>第一条\n<2>第二条",
        texts=["一", "二"],
        use_json_format=False,
    ) == ["第一条", "第二条"]


@pytest.mark.parametrize(
    "response",
    [
        "<|1|>第一条\n<|1|>重复编号",
        "<|2|>第二条\n<|1|>第一条",
        "<|1|>第一条\n<|3|>越界编号",
    ],
)
def test_batch_parser_rejects_non_sequential_ids(response: str) -> None:
    with pytest.raises(OpenAICompatibleBusinessRetryableError):
        translation._parse_batch_translation_response(
            response,
            texts=["一", "二"],
            use_json_format=False,
        )


def test_single_item_batch_parser_does_not_merge_multiple_ids() -> None:
    with pytest.raises(OpenAICompatibleBusinessRetryableError, match="编号错误"):
        translation._parse_batch_translation_response(
            "<|1|>第一段\n<|2|>第二段",
            texts=["一"],
            use_json_format=False,
        )


@pytest.mark.parametrize(
    "response",
    [
        '[{"id": 1, "text": "译文"}]',
        '{"translations": [{"id": 2, "text": "二"}, {"id": 1, "text": "一"}]}',
        '{"translations": [{"id": 1, "text": 7}]}',
        '{"translations": [{"id": 1, "text": "译文", "legacy": true}]}',
    ],
)
def test_batch_json_parser_rejects_malformed_contract(response: str) -> None:
    texts = ["一", "二"] if '"id": 2' in response else ["一"]
    with pytest.raises(OpenAICompatibleBusinessRetryableError):
        translation._parse_batch_translation_response(
            response,
            texts=texts,
            use_json_format=True,
        )


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("json_format", [False, True])
def test_translation_parsers_remove_complete_reasoning_and_retry_incomplete_tags(
    batch: bool, json_format: bool,
) -> None:
    if batch:
        output = '{"translations":[{"id":1,"text":"我是梅。"}]}' if json_format else '<|1|>我是梅。'
        parse = lambda text: translation._parse_batch_translation_response(
            text, texts=["I AM MAY."], use_json_format=json_format,
        )
        expected = ["我是梅。"]
    else:
        output = '{"translated_text":"我是梅。"}' if json_format else '我是梅。'
        parse = lambda text: translation._parse_single_translation_response(text, use_json_format=json_format)
        expected = "我是梅。"
    assert parse('<think>分析文字</think>' + output) == expected
    for broken in ['思考文字</think>' + output, '<think>' + output]:
        with pytest.raises(OpenAICompatibleBusinessRetryableError, match="不完整的思考标签"):
            parse(broken)


def test_single_json_parser_rejects_non_string_translation() -> None:
    with pytest.raises(OpenAICompatibleBusinessRetryableError, match="必须是字符串"):
        translation._parse_single_translation_response(
            '{"translated_text": 7}',
            use_json_format=True,
        )


def test_batch_parser_protocol_failure_is_business_retryable() -> None:
    with pytest.raises(
        OpenAICompatibleBusinessRetryableError,
        match=r"编号格式 <\|n\|>",
    ):
        translation._parse_batch_translation_response(
            "第一条\n第二条",
            texts=["一", "二"],
            use_json_format=False,
        )


def test_adapter_translation_failure_propagates_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        translation,
        "translate_with_baidu",
        mock.Mock(side_effect=RuntimeError("provider failed")),
    )
    options = create_openai_compatible_options(business_retries=0)

    with pytest.raises(RuntimeError, match="provider failed"):
        translation.translate_single_text(
            "原文",
            "zh",
            constants.BAIDU_TRANSLATE_ENGINE_ID,
            api_key="appid",
            model_name="appkey",
            openai_options=options,
        )


def test_adapter_memory_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translate = mock.Mock(side_effect=MemoryError("native allocation failed"))
    monkeypatch.setattr(translation, "translate_with_baidu", translate)
    options = create_openai_compatible_options(business_retries=3)

    with pytest.raises(MemoryError, match="allocation failed"):
        translation.translate_single_text(
            "原文",
            "zh",
            constants.BAIDU_TRANSLATE_ENGINE_ID,
            api_key="appid",
            model_name="appkey",
            openai_options=options,
        )
    assert translate.call_count == 1


def test_adapter_non_string_result_is_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        translation,
        "translate_with_baidu",
        mock.Mock(return_value={"translated": "译文"}),
    )
    with pytest.raises(OpenAICompatibleBusinessRetryableError, match="必须是字符串"):
        translation.translate_single_text(
            "原文",
            "zh",
            constants.BAIDU_TRANSLATE_ENGINE_ID,
            api_key="appid",
            model_name="appkey",
            openai_options=create_openai_compatible_options(business_retries=0),
        )


def test_shared_business_retry_does_not_hide_nested_memory_failure() -> None:
    class FakeTransport:
        calls = 0

        def complete(self, _request, **_kwargs):
            self.calls += 1
            return "response"

    transport = FakeTransport()
    executor = OpenAICompatibleSyncExecutor(transport)

    def parse(_content: str):
        try:
            raise MemoryError("native allocation failed")
        except MemoryError as cause:
            raise OpenAICompatibleBusinessRetryableError(
                "解析失败"
            ) from cause

    request = UnifiedChatRequest(
        provider="deepseek",
        api_key="key",
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        openai_options=create_openai_compatible_options(business_retries=3),
    )
    with pytest.raises(OpenAICompatibleBusinessRetryableError, match="解析失败"):
        executor.execute(
            request,
            capability=TRANSLATION_CAPABILITY,
            parser=parse,
        )
    assert transport.calls == 1


def test_youdao_provider_error_is_not_reported_as_original_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = mock.Mock()
    response.json.return_value = {"errorCode": "108"}
    monkeypatch.setattr(
        "src.shared.youdao_translate.requests.post",
        mock.Mock(return_value=response),
    )
    interface = YoudaoTranslateInterface("app-key", "app-secret")

    with pytest.raises(RuntimeError, match="108"):
        interface.translate("原文")


def test_baidu_translation_uses_one_https_request_with_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = mock.Mock()
    response.json.return_value = {"trans_result": [{"dst": "译文"}]}
    post = mock.Mock(return_value=response)
    monkeypatch.setattr(
        "src.shared.baidu_translate.requests.post",
        post,
    )

    assert BaiduTranslateInterface("appid", "appkey").translate("原文") == "译文"
    assert post.call_count == 1
    _, kwargs = post.call_args
    assert post.call_args.args[0].startswith("https://")
    assert kwargs["timeout"] == 30.0
    assert "data" in kwargs
    assert "params" not in kwargs
    response.raise_for_status.assert_called_once_with()


def test_youdao_translation_uses_form_request_with_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = mock.Mock()
    response.json.return_value = {"errorCode": "0", "translation": ["译文"]}
    post = mock.Mock(return_value=response)
    monkeypatch.setattr(
        "src.shared.youdao_translate.requests.post",
        post,
    )

    assert YoudaoTranslateInterface("key", "secret").translate("原文") == "译文"
    _, kwargs = post.call_args
    assert post.call_args.args[0].startswith("https://")
    assert kwargs["timeout"] == 30.0
    assert "data" in kwargs
    assert "params" not in kwargs
    response.raise_for_status.assert_called_once_with()


def test_baidu_adapter_credentials_are_isolated_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = mock.Mock()
    first.translate.return_value = "译文1"
    second = mock.Mock()
    second.translate.return_value = "译文2"
    factory = mock.Mock(side_effect=[first, second])
    monkeypatch.setattr(ai_adapters, "BaiduTranslateInterface", factory)

    assert ai_adapters.translate_with_baidu("原文1", "zh", "id1", "key1") == "译文1"
    assert ai_adapters.translate_with_baidu("原文2", "zh", "id2", "key2") == "译文2"
    assert factory.call_args_list == [mock.call("id1", "key1"), mock.call("id2", "key2")]


def test_adapter_rejects_unknown_target_language() -> None:
    with pytest.raises(ValueError, match="不支持目标语言"):
        ai_adapters.translate_with_baidu("原文", "unknown", "id", "key")


def test_sakura_batch_failure_propagates_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = mock.Mock(side_effect=RuntimeError("sakura failed"))
    monkeypatch.setattr(translation._sync_executor, "execute", execute)
    options = create_openai_compatible_options(business_retries=0)

    with pytest.raises(RuntimeError, match="sakura failed"):
        translation._translate_batch_with_llm(
            ["原文"],
            "sakura",
            "",
            "local-model",
            openai_options=options,
        )
    assert execute.call_count == 1


def test_sakura_memory_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = mock.Mock(side_effect=MemoryError("native allocation failed"))
    monkeypatch.setattr(translation._sync_executor, "execute", execute)
    options = create_openai_compatible_options(business_retries=3)

    with pytest.raises(MemoryError, match="allocation failed"):
        translation._translate_batch_with_llm(
            ["原文"],
            "sakura",
            "",
            "local-model",
            openai_options=options,
        )
    assert execute.call_count == 1


@pytest.mark.parametrize("json_mode", [False, True])
@pytest.mark.parametrize("with_hints", [False, True])
def test_batch_request_respects_the_language_in_the_prompt(json_mode, with_hints):
    prompt = "Translate the following dialogue into French."
    hints = [{"textDirection": "vertical", "lineCount": 2}] if with_hints else None
    messages, count = translation._assemble_batch_prompt(["明天见。"], prompt, json_mode, hints)
    assert count == 1 and messages[0]["content"].startswith(prompt)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert ("【译文断句】" in messages[0]["content"]) == with_hints
    request = messages[-1]["content"]
    assert "明天见。" in request and "中文" not in request
    assert ("translations" if json_mode else "<|1|>") in request


@pytest.mark.parametrize("json_mode", [False, True])
@pytest.mark.parametrize("formula", [r"\(x^2\)", r"\[x+y\]", r"$x + \alpha$"])
def test_batch_requests_printable_math_only_when_source_contains_markup(json_mode, formula):
    plain, _ = translation._assemble_batch_prompt(["A + B", "$4 + $7"], use_json_format=json_mode)
    assert "LaTeX" not in plain[-1]["content"]
    texts = ["Cost", formula]
    messages, count = translation._assemble_batch_prompt(texts, use_json_format=json_mode)
    request = messages[-1]["content"]
    assert count == 2 and request.count("LaTeX") == 1
    if json_mode:
        assert json.loads(request[request.index("{"):])["texts"] == [
            {"id": 1, "text": texts[0]}, {"id": 2, "text": texts[1]},
        ]
    else:
        assert request.endswith(f"<|1|>{texts[0]}\n<|2|>{texts[1]}")


@pytest.mark.parametrize("json_mode", [False, True])
def test_line_break_hints_follow_filtered_ids_and_keep_real_breaks(monkeypatch, json_mode):
    hints = [{"textDirection": "vertical", "lineCount": 3}, {}, {"textDirection": "horizontal", "lineCount": 2}]
    executor = mock.Mock(return_value=mock.Mock(parsed=["上午\n去了\n书店", "还有\n公园"]))
    monkeypatch.setattr(translation._sync_executor, "execute", executor)
    options = translation._build_translation_openai_options(
        openai_options=None, default_force_json_output=json_mode,
    )
    result = translation.translate_text_list(
        ["a", "", "b"], "zh", "siliconflow", api_key="test", model_name="model",
        line_hints=hints, openai_options=options, prompt_content="保留语气",
    )
    assert result == ["上午\n去了\n书店", "", "还有\n公园"]
    executor.assert_called_once()
    messages = executor.call_args.args[0].messages
    assert messages[0]["content"].startswith("保留语气")
    assert messages[0]["content"].count("【译文断句】") == 1
    source = messages[-1]["content"]
    if json_mode:
        assert json.loads(source[source.index("{"):])["texts"] == [
            {"id": 1, "text": "a", **hints[0]}, {"id": 2, "text": "b", **hints[2]},
        ]
    else:
        assert "第1条 3列，第2条 2行" in source
        assert source.endswith("<|1|>a\n<|2|>b")
    examples, _ = translation._assemble_batch_prompt(
        ["a", "b"], use_json_format=json_mode, line_hints=[hints[0], hints[2]],
    )
    sample = translation._parse_batch_translation_response(
        examples[2]["content"], texts=["a", "b"], use_json_format=json_mode,
    )
    assert len(sample) == 2 and "\n" in sample[0]
    assert translation._assemble_batch_prompt(["a"], use_json_format=json_mode, line_hints=[{}]) == (
        translation._assemble_batch_prompt(["a"], use_json_format=json_mode)
    )


def test_single_line_hint_keeps_source_and_response_intact(monkeypatch):
    execute = mock.Mock(return_value=mock.Mock(parsed="下雨了，\n带把伞。"))
    monkeypatch.setattr(translation._sync_executor, "execute", execute)
    result = translation.translate_single_text(
        "It's raining. Take an umbrella.", "zh", "siliconflow", api_key="test", model_name="model",
        line_hint={"textDirection": "horizontal", "lineCount": 2},
    )
    execute.assert_called_once()
    messages = execute.call_args.args[0].messages
    assert '"lineCount": 2' in messages[0]["content"]
    assert messages[-1]["content"] == "It's raining. Take an umbrella."
    assert result == "下雨了，\n带把伞。"


def test_single_translation_uses_provider_default_for_empty_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = mock.Mock(return_value=mock.Mock(parsed="译文"))
    monkeypatch.setattr(translation._sync_executor, "execute", execute)

    result = translation.translate_single_text(
        "原文",
        "zh",
        "siliconflow",
        api_key="key",
        model_name="model",
        custom_base_url="",
    )

    assert result == "译文"
    assert execute.call_args.args[0].base_url is None


def test_batch_translation_uses_provider_default_for_empty_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = mock.Mock(return_value=mock.Mock(parsed=["译文"]))
    monkeypatch.setattr(translation._sync_executor, "execute", execute)

    result = translation._translate_batch_with_llm(
        ["原文"],
        "siliconflow",
        "key",
        "model",
        custom_base_url="",
    )

    assert result == ["译文"]
    assert execute.call_args.args[0].base_url is None


def test_translation_list_rejects_incomplete_batch_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        translation,
        "_translate_batch_with_llm",
        mock.Mock(return_value=[]),
    )

    with pytest.raises(RuntimeError, match="批量翻译结果数量不匹配"):
        translation.translate_text_list(
            ["原文"],
            "zh",
            "deepseek",
            api_key="key",
            model_name="model",
        )


def test_translation_list_sends_one_page_without_arbitrary_character_splitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translate_batch = mock.Mock(return_value=["长译文", "短译文"])
    monkeypatch.setattr(translation, "_translate_batch_with_llm", translate_batch)

    result = translation.translate_text_list(
        ["原" * 5000, "短原文"],
        "zh",
        "deepseek",
        api_key="key",
        model_name="model",
    )

    assert result == ["长译文", "短译文"]
    assert translate_batch.call_count == 1
    assert translate_batch.call_args.args[0] == ["原" * 5000, "短原文"]


def test_adapter_authentication_failure_is_not_business_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = requests.Response()
    response.status_code = 401
    error = requests.HTTPError("unauthorized", response=response)
    translate = mock.Mock(side_effect=error)
    monkeypatch.setattr(translation, "translate_with_caiyun", translate)

    with pytest.raises(requests.HTTPError, match="unauthorized"):
        translation.translate_single_text(
            "原文",
            "zh",
            "caiyun",
            api_key="key",
            openai_options=create_openai_compatible_options(business_retries=3),
        )

    assert translate.call_count == 1


def test_adapter_transient_server_failure_uses_finite_business_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = requests.Response()
    response.status_code = 503
    error = requests.HTTPError("unavailable", response=response)
    translate = mock.Mock(side_effect=[error, "译文"])
    monkeypatch.setattr(translation, "translate_with_caiyun", translate)
    monkeypatch.setattr(translation.time, "sleep", mock.Mock())

    result = translation.translate_single_text(
        "原文",
        "zh",
        "caiyun",
        api_key="key",
        openai_options=create_openai_compatible_options(business_retries=1),
    )

    assert result == "译文"
    assert translate.call_count == 2


def test_adapter_translation_uses_the_shared_product_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        translation,
        "translate_with_caiyun",
        mock.Mock(return_value="译文"),
    )

    with caplog.at_level(logging.DEBUG, logger="saber.user"):
        result = translation.translate_single_text(
            "原文",
            "zh",
            "caiyun",
            api_key="secret-key",
            openai_options=create_openai_compatible_options(business_retries=0),
        )

    assert result == "译文"
    messages = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "saber.user"
    )
    assert "待翻译文本：" in messages
    assert "原文" in messages
    assert "请求 彩云小译 / 默认模型" in messages
    assert "普通翻译返回 2 个字符" in messages
    assert "译文" in messages
    assert "secret-key" not in messages
