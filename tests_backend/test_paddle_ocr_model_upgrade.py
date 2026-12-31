from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pytest
import torch

from src.interfaces.paddle_ocr_onnx_interface import PaddleOCRHandlerONNX
from src.interfaces.paddleocr_vl_interface import (
    PaddleOCRVLHandler,
    _StopOnRepeatedTail,
    _clean_ocr_text,
)
from src.shared import constants
from src.shared.model_catalog import MODELS_BY_ID
from src.shared.paddleocr_vl import (
    PADDLEOCR_VL_LANGUAGE_NAMES,
    build_paddleocr_vl_prompt,
)


def test_paddle_model_versions_are_explicitly_pinned() -> None:
    assert constants.PADDLE_OCR_VERSION == "PP-OCRv6"
    assert constants.PADDLE_OCR_MODEL_TIER == "medium"
    assert constants.PADDLEOCR_VL_VERSION == "PaddleOCR-VL-1.8"
    assert MODELS_BY_ID["paddle_ocr"].directory == "paddle_ocr_onnx_v6"
    assert MODELS_BY_ID["paddleocr_vl"].directory == "paddleocr_vl_1_8"


def test_ppocrv6_parses_rapidocr_v3_output_and_passes_bgr() -> None:
    handler = PaddleOCRHandlerONNX()
    handler.initialized = True
    handler._global_config = SimpleNamespace(use_preprocess_img=False)
    handler.text_recognizer = mock.Mock(
        side_effect=(
            SimpleNamespace(txts=("第一行",), scores=(0.9,)),
            SimpleNamespace(txts=("第二行",), scores=(0.7,)),
        )
    )
    image = Image.new("RGB", (8, 8), (255, 0, 0))
    textlines = [[
        {"polygon": [[1, 1], [3, 1], [3, 3], [1, 3]], "direction": "h"},
        {"polygon": [[4, 4], [6, 4], [6, 6], [4, 6]], "direction": "h"},
    ]]
    try:
        results = handler.recognize_text_with_details(
            image,
            [(0, 0, 8, 8)],
            textlines,
        )
    finally:
        image.close()

    assert len(results) == 1
    assert results[0].text == "第一行 第二行"
    assert results[0].confidence == pytest.approx(0.8)
    assert results[0].confidence_supported is True

    assert handler.text_recognizer.call_count == 2
    for call in handler.text_recognizer.call_args_list:
        model_input = call.args[0].img[0]
        assert model_input.flags["C_CONTIGUOUS"]
        assert model_input.shape == (4, 4, 3)
        assert model_input[0, 0].tolist() == [0, 0, 255]
        assert call.args[0].return_word_box is False
        assert call.kwargs == {}


def test_ppocrv6_detects_and_orders_vertical_textlines() -> None:
    handler = PaddleOCRHandlerONNX()
    handler.initialized = True
    handler._global_config = SimpleNamespace(
        use_preprocess_img=False, use_vertical_padding=False,
    )
    handler.text_detector = mock.Mock(
        return_value=SimpleNamespace(
            boxes=np.asarray(
                [
                    [[1, 1], [3, 1], [3, 7], [1, 7]],
                    [[5, 0], [7, 0], [7, 6], [5, 6]],
                ],
                dtype=np.float32,
            ),
            scores=(0.4, 0.9),
        )
    )
    image = Image.new("RGB", (8, 8), (255, 0, 0))
    try:
        textlines = handler.detect_textlines(image)
    finally:
        image.close()

    assert textlines == [
        {
            "polygon": [[5, 0], [7, 0], [7, 6], [5, 6]],
            "direction": "v",
            "confidence": 0.9,
        },
        {
            "polygon": [[1, 1], [3, 1], [3, 7], [1, 7]],
            "direction": "v",
            "confidence": 0.4,
        },
    ]
    model_input = handler.text_detector.call_args.args[0]
    assert model_input.flags["C_CONTIGUOUS"]
    assert model_input[0, 0].tolist() == [0, 0, 255]
    assert handler.text_detector.call_args.kwargs == {}


def test_ppocrv6_requires_current_textlines() -> None:
    handler = PaddleOCRHandlerONNX()
    handler.initialized = True
    handler.text_recognizer = mock.Mock()
    image = Image.new("RGB", (8, 8), "white")
    try:
        with pytest.raises(ValueError, match="文本行必须是数组"):
            handler.recognize_text_with_details(image, [(0, 0, 8, 8)], None)
        with pytest.raises(ValueError, match="缺少当前文本行"):
            handler.recognize_text_with_details(image, [(0, 0, 8, 8)], [[]])
    finally:
        image.close()

    handler.text_recognizer.assert_not_called()


def test_core_passes_detected_textlines_to_ppocrv6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core import ocr as core_ocr
    from src.core.ocr_types import create_ocr_result

    handler = mock.Mock()
    handler.initialize.return_value = True
    handler.recognize_text_with_details.return_value = [
        create_ocr_result("原文", "paddle_ocr")
    ]
    monkeypatch.setattr(core_ocr, "get_paddle_ocr_handler", lambda: handler)
    image = Image.new("RGB", (8, 8), "white")
    textlines = [[
        {"polygon": [[1, 1], [7, 1], [7, 7], [1, 7]], "direction": "h"}
    ]]
    try:
        results = core_ocr.recognize_ocr_results_in_bubbles(
            image,
            [(0, 0, 8, 8)],
            ocr_engine="paddle_ocr",
            textlines_per_bubble=textlines,
        )
    finally:
        image.close()

    assert [result.text for result in results] == ["原文"]
    handler.recognize_text_with_details.assert_called_once_with(
        image,
        [(0, 0, 8, 8)],
        textlines,
        primary_engine="paddle_ocr",
        fallback_used=False,
    )
    handler.detect_textlines.assert_not_called()


def test_core_detects_missing_textlines_and_offsets_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core import ocr as core_ocr
    from src.core.ocr_types import create_ocr_result

    handler = mock.Mock()
    handler.initialize.return_value = True
    handler.detect_textlines.return_value = [
        {
            "polygon": [[2, 1], [6, 1], [6, 12], [2, 12]],
            "direction": "v",
            "confidence": 0.85,
        }
    ]
    handler.recognize_text_with_details.return_value = [
        create_ocr_result("手工框原文", "paddle_ocr")
    ]
    monkeypatch.setattr(core_ocr, "get_paddle_ocr_handler", lambda: handler)
    image = Image.new("RGB", (40, 40), "white")
    original_textlines = [[]]
    try:
        results = core_ocr.recognize_ocr_results_in_bubbles(
            image,
            [(10, 5, 30, 35)],
            ocr_engine="paddle_ocr",
            textlines_per_bubble=original_textlines,
        )
    finally:
        image.close()

    assert [result.text for result in results] == ["手工框原文"]
    assert original_textlines == [[]]
    assert handler.detect_textlines.call_args.args[0].size == (20, 30)
    handler.recognize_text_with_details.assert_called_once_with(
        image,
        [(10, 5, 30, 35)],
        [[
            {
                "polygon": [[12, 6], [16, 6], [16, 17], [12, 17]],
                "direction": "v",
                "confidence": 0.85,
            }
        ]],
        primary_engine="paddle_ocr",
        fallback_used=False,
    )


def test_core_uses_whole_bubble_textline_when_detection_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core import ocr as core_ocr
    from src.core.ocr_types import create_ocr_result

    handler = mock.Mock()
    handler.initialize.return_value = True
    handler.detect_textlines.return_value = []
    handler.recognize_text_with_details.return_value = [
        create_ocr_result("整框原文", "paddle_ocr")
    ]
    monkeypatch.setattr(core_ocr, "get_paddle_ocr_handler", lambda: handler)
    image = Image.new("RGB", (20, 30), "white")
    try:
        results = core_ocr.recognize_ocr_results_in_bubbles(
            image,
            [(3, 2, 10, 25)],
            ocr_engine="paddle_ocr",
            textlines_per_bubble=[[]],
        )
    finally:
        image.close()

    assert [result.text for result in results] == ["整框原文"]
    assert handler.recognize_text_with_details.call_args.args[2] == [[
        {
            "polygon": [[3, 2], [9, 2], [9, 24], [3, 24]],
            "direction": "v",
            "confidence": 0.0,
        }
    ]]


def test_48px_keeps_whole_bubble_fallback_when_paddle_detection_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core import ocr as core_ocr
    from src.core.ocr_types import create_ocr_result
    from src.interfaces import ocr_48px

    paddle_handler = mock.Mock()
    paddle_handler.initialize.return_value = False
    ocr48_handler = mock.Mock()
    ocr48_handler.initialize.return_value = True
    ocr48_handler.recognize_text_with_details.return_value = [
        create_ocr_result("48px整框原文", "48px_ocr")
    ]
    monkeypatch.setattr(
        core_ocr,
        "get_paddle_ocr_handler",
        lambda: paddle_handler,
    )
    monkeypatch.setattr(
        ocr_48px,
        "get_48px_ocr_handler",
        lambda: ocr48_handler,
    )
    monkeypatch.setattr(core_ocr.torch.cuda, "is_available", lambda: False)
    image = Image.new("RGB", (20, 30), "white")
    try:
        results = core_ocr.recognize_ocr_results_in_bubbles(
            image,
            [(3, 2, 10, 25)],
            ocr_engine="48px_ocr",
            textlines_per_bubble=None,
        )
    finally:
        image.close()

    assert [result.text for result in results] == ["48px整框原文"]
    assert ocr48_handler.recognize_text_with_details.call_args.args[2] == [[
        {
            "polygon": [[3, 2], [9, 2], [9, 24], [3, 24]],
            "direction": "v",
            "confidence": 0.0,
        }
    ]]


def test_ppocrv6_uses_one_fixed_multilingual_model_set() -> None:
    handler = PaddleOCRHandlerONNX()
    handler.model_base_dir = "model-root"

    det_path, rec_path, dict_path = handler._get_model_paths()

    assert det_path == os.path.join("model-root", "det.onnx")
    assert rec_path == os.path.join("model-root", "rec.onnx")
    assert dict_path == os.path.join("model-root", "ppocrv6_dict.txt")


def test_ppocrv6_retry_resolves_the_current_model_directory(monkeypatch) -> None:
    from src.interfaces import paddle_ocr_onnx_interface

    directory = mock.Mock(side_effect=["legacy", "legacy", "installed"])
    monkeypatch.setattr(paddle_ocr_onnx_interface, "model_directory", directory)
    handler = PaddleOCRHandlerONNX()
    check = mock.Mock(return_value=(False, ["fixture missing"]))
    monkeypatch.setattr(handler, "_check_models_exist", check)

    assert handler.initialize() is False
    assert check.call_args.args[0] == os.path.join("legacy", "det.onnx")
    assert handler.initialize() is False
    assert check.call_args.args[0] == os.path.join("installed", "det.onnx")


@pytest.mark.parametrize(
    ("providers", "torch_cuda_available", "expected_use_cuda"),
    [
        (["CUDAExecutionProvider", "CPUExecutionProvider"], True, True),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], False, False),
        (["CPUExecutionProvider"], True, False),
    ],
)
def test_ppocrv6_auto_selects_cuda_and_scopes_thread_limits(
    tmp_path,
    monkeypatch,
    providers,
    torch_cuda_available,
    expected_use_cuda,
) -> None:
    for filename in ("det.onnx", "rec.onnx", "ppocrv6_dict.txt"):
        (tmp_path / filename).write_bytes(b"fixture")

    from rapidocr import ch_ppocr_det, ch_ppocr_rec, ch_ppocr_cls

    detector = mock.Mock()
    recognizer = mock.Mock()
    classifier = mock.Mock(side_effect=AssertionError("unused CLS must not load"))
    monkeypatch.setattr(ch_ppocr_det, "TextDetector", detector)
    monkeypatch.setattr(ch_ppocr_rec, "TextRecognizer", recognizer)
    monkeypatch.setattr(ch_ppocr_cls, "TextClassifier", classifier)
    preload_dlls = mock.Mock()
    fake_onnxruntime = SimpleNamespace(
        preload_dlls=preload_dlls,
        get_available_providers=mock.Mock(return_value=providers),
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=mock.Mock(return_value=torch_cuda_available),
        )
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    handler = PaddleOCRHandlerONNX()
    monkeypatch.setattr(
        "src.interfaces.paddle_ocr_onnx_interface.model_directory", lambda _: str(tmp_path),
    )

    assert handler.initialize() is True

    det_config = detector.call_args.args[0]
    rec_config = recognizer.call_args.args[0]
    for config in (det_config, rec_config):
        assert config.engine_cfg.intra_op_num_threads == 1
        assert config.engine_cfg.inter_op_num_threads == 1
        assert config.engine_cfg.use_cuda is expected_use_cuda
    assert det_config.model_path == str(tmp_path / "det.onnx")
    assert rec_config.model_path == str(tmp_path / "rec.onnx")
    assert rec_config.rec_keys_path == str(tmp_path / "ppocrv6_dict.txt")
    classifier.assert_not_called()
    if expected_use_cuda:
        preload_dlls.assert_called_once_with()
    else:
        preload_dlls.assert_not_called()


class _FakeInputs(dict):
    def __init__(self, **values) -> None:
        super().__init__(values)
        self.moved_to = None

    def to(self, device: str):
        self.moved_to = device
        return self


class _FakeProcessor:
    def __init__(self) -> None:
        self.messages = None
        self.template_kwargs = None
        self.decoded_tokens = None
        self.inputs = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_kwargs = kwargs
        self.inputs = _FakeInputs(input_ids=torch.tensor([[10, 11]]))
        return self.inputs

    def decode(self, tokens, **kwargs):
        self.decoded_tokens = tokens.tolist()
        return " 识别结果 "


class _FakeModel:
    def generate(self, **kwargs):
        assert kwargs["max_new_tokens"] == 512
        assert kwargs["do_sample"] is False
        assert kwargs["use_cache"] is True
        return torch.tensor([[10, 11, 20, 2]])


def test_paddleocr_vl_uses_selected_language_prompt() -> None:
    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.device = "cpu"
    handler.processor = _FakeProcessor()
    handler.model = _FakeModel()

    with Image.new("L", (16, 16), 255) as image:
        result = handler.recognize_text(image, [(4, 4, 12, 12)], "chinese_cht")

    assert result == ["识别结果"]
    assert handler.processor.messages[0]["content"][0]["image"].size == (8, 8)
    assert handler.processor.messages[0]["content"][0]["image"].mode == "RGB"
    assert handler.processor.messages[0]["content"][1] == {
        "type": "text",
        "text": "对图中的繁体中文进行OCR:",
    }
    assert handler.processor.template_kwargs["tokenize"] is True
    assert handler.processor.template_kwargs["return_dict"] is True
    assert handler.processor.template_kwargs["return_tensors"] == "pt"
    assert handler.processor.inputs.moved_to == "cpu"
    assert handler.processor.decoded_tokens == [20, 2]


@pytest.mark.parametrize("count", [4, 8, 15])
@pytest.mark.parametrize("shape", ["circle", "square"])
def test_paddleocr_vl_preserves_repeated_dots_in_both_orientations(count, shape) -> None:
    handler = PaddleOCRVLHandler()
    with Image.new("RGB", (count * 16, 14), "white") as image:
        draw = ImageDraw.Draw(image)
        mark = draw.ellipse if shape == "circle" else draw.rectangle
        for i in range(count):
            mark((i * 16 + 4, 3, i * 16 + 11, 10), fill="black")
        with mock.patch.object(handler, "_generate_ocr") as read:
            assert handler._recognize_single(image, "OCR:") == "·" * count
            with ImageOps.invert(image).transpose(Image.Transpose.ROTATE_90) as vertical:
                assert handler._recognize_single(vertical, "OCR:") == "・" * count
            read.assert_not_called()


def test_paddleocr_vl_counts_small_dots_per_line_in_reading_order() -> None:
    handler = PaddleOCRVLHandler()
    with Image.new("RGB", (92, 38), "white") as image:
        draw = ImageDraw.Draw(image)
        for y, count in [(6, 15), (28, 12)]:
            for i in range(count):
                x = 2 + i * 6
                draw.rectangle((x, y, x + 1 + i % 2, y + 2), fill="black")
        with mock.patch.object(handler, "_generate_ocr") as read:
            assert handler._recognize_single(image, "OCR:") == "·" * 15 + "\n" + "·" * 12
            with image.transpose(Image.Transpose.ROTATE_270) as vertical:
                assert handler._recognize_single(vertical, "OCR:") == "・" * 15 + "\n" + "・" * 12
            read.assert_not_called()
            draw.text((76, 21), "A", fill="black")
            read.return_value = "...A"
            assert handler._recognize_single(image, "OCR:") == "...A"
            read.assert_called_once()


@pytest.mark.parametrize("shape", ["mixed", "ring", "dash", "hollow_square", "uneven"])
def test_paddleocr_vl_leaves_other_repeated_symbols_and_mixed_text_to_model(shape) -> None:
    handler = PaddleOCRVLHandler()
    with Image.new("RGB", (180, 20), "white") as image:
        draw = ImageDraw.Draw(image)
        for i in range(8):
            x = 20 * i + (10 if shape == "uneven" and i == 3 else 3)
            if shape == "dash":
                draw.rectangle((x, 4, x + 10, 6), fill="black")
            elif shape == "hollow_square":
                draw.rectangle((x, 4, x + 10, 14), outline="black")
            else:
                draw.ellipse((x, 4, x + 10, 14), outline="black", fill=None if shape == "ring" else "black")
        if shape == "mixed":
            draw.text((162, 4), "A", fill="black")
        with mock.patch.object(handler, "_generate_ocr", return_value="....A") as read:
            assert handler._recognize_single(image, "OCR:") == "....A"
            read.assert_called_once()


def test_paddleocr_vl_generation_guard_only_stops_a_sustained_generated_tail() -> None:
    prompt = [8] * 120
    stop = _StopOnRepeatedTail(len(prompt))
    # A repetitive prompt and ordinary repeated punctuation are valid input.
    assert not stop(torch.tensor([prompt + [31] * 64]), None)
    assert not stop(torch.tensor([prompt + list(range(160))]), None)
    assert stop(torch.tensor([prompt + [31, 32, 33, 34] * 24]), None).item()
    assert stop(torch.tensor([prompt + list(range(31, 47)) * 6]), None).item()


def test_paddleocr_vl_only_stops_when_repetitions_exceed_the_visible_rows():
    # An eight-token line can repeat over sixteen detected rows. A stuck
    # decoder producing one token over and over still stops at the normal limit.
    line = list(range(8))
    stop = _StopOnRepeatedTail(0, line_count=16)
    assert not stop(torch.tensor([line * 12]), None)
    assert not stop(torch.tensor([line * 16]), None)
    assert stop(torch.tensor([line * 17]), None).item()
    assert stop(torch.tensor([[1] * 96]), None).item()


@pytest.mark.parametrize("failure", ["repeat", "limit"])
@pytest.mark.parametrize("recover", [True, False])
@pytest.mark.parametrize("size,padded", [((8, 8), (16, 16)), ((80, 40), (96, 56))])
def test_paddleocr_vl_retries_incomplete_ocr_once(failure, recover, size, padded) -> None:
    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.device = "cpu"
    handler.processor = _FakeProcessor()
    handler.model = mock.Mock()
    handler.model.generation_config.eos_token_id = 2
    seen = []
    lines = None
    if size[1] == 40:
        lines = [[{"polygon": [[x, 4], [x + 5, 4], [x + 5, 44], [x, 44]]}
                  for x in range(4, 84, 5)]]

    def generate(**options):
        content = handler.processor.messages[0]["content"]
        seen.append((content[0]["image"].size, content[1]["text"], options["logits_processor"]))
        # The retry sees the same count of rows as the initial crop.
        stop = options["stopping_criteria"][0]
        if lines:
            assert not stop(torch.tensor([[10, 11] + list(range(20, 28)) * 12]), None)
        if recover and len(seen) == 2:
            return torch.tensor([[10, 11, 20, 2]])
        if failure == "limit":
            return torch.tensor([[10, 11] + list(range(50, 562))])
        tokens = torch.tensor([[10, 11] + [20] * 96])
        assert stop(tokens, None).item()
        return tokens

    handler.model.generate.side_effect = generate
    with Image.new("RGB", (88, 48), "white") as image:
        coords = [(4, 4, 4 + size[0], 4 + size[1])]
        if recover:
            assert handler.recognize_text(image, coords, "french", textlines_per_bubble=lines) == ["识别结果"]
            assert handler.processor.decoded_tokens == [20, 2]
        else:
            with pytest.raises(RuntimeError, match="识别未正常结束"):
                handler.recognize_text(image, coords, "french", textlines_per_bubble=lines)
            assert handler.processor.decoded_tokens is None

    assert [entry[0] for entry in seen] == [size, padded]
    assert all(entry[1] == build_paddleocr_vl_prompt("french") for entry in seen)
    assert seen[0][2] is None
    assert len(seen[1][2]) == 1


def test_paddleocr_vl_accepts_eos_at_token_limit() -> None:
    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.device = "cpu"
    handler.processor = _FakeProcessor()
    handler.model = mock.Mock()
    handler.model.generation_config.eos_token_id = [2]
    tokens = [*range(50, 561), 2]
    handler.model.generate.return_value = torch.tensor([[10, 11, *tokens]])

    with Image.new("RGB", (16, 16), "white") as image:
        assert handler.recognize_text(image, [(0, 0, 16, 16)], "japanese") == ["识别结果"]

    assert handler.model.generate.call_count == 1
    assert handler.processor.decoded_tokens == tokens


def test_paddleocr_vl_prompt_builder_covers_every_supported_language() -> None:
    for language, display_name in PADDLEOCR_VL_LANGUAGE_NAMES.items():
        assert build_paddleocr_vl_prompt(language) == (
            f"对图中的{display_name}进行OCR:"
        )


def test_paddleocr_vl_prompt_builder_rejects_unknown_language() -> None:
    with pytest.raises(ValueError, match="不支持源语言"):
        build_paddleocr_vl_prompt("unsupported")


@pytest.mark.parametrize(
    ("size", "line_count", "expected"),
    [
        ((960, 240), 1, (768, 192)),
        ((240, 960), 1, (192, 768)),
        ((960, 48), 1, (960, 48)),
        ((960, 240), 2, (960, 240)),
        ((960, 240), 0, (960, 240)),
    ],
)
def test_paddleocr_vl_limits_only_oversized_detected_lines(size, line_count, expected):
    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.model = object()
    lines = [[{} for _ in range(line_count)]] if line_count else None
    with (
        Image.new("RGB", size, "white") as image,
        mock.patch.object(handler, "_generate_ocr", return_value="ABC") as read,
    ):
        result = handler.recognize_text(image, [(0, 0, *size)], "english", textlines_per_bubble=lines)
        assert result == ["ABC"]
        read.assert_called_once()
        assert read.call_args.args[0].size == expected
        assert image.size == size


def test_paddleocr_vl_retries_a_large_line_from_the_original_crop():
    handler = PaddleOCRVLHandler()
    with (
        Image.new("RGB", (960, 240), "white") as image,
        mock.patch.object(handler, "_generate_ocr", side_effect=[None, "ABC"]) as read,
    ):
        assert handler._recognize_single(image, "OCR:", line_count=1) == "ABC"
    assert [call.args[0].size for call in read.call_args_list] == [(768, 192), (1056, 336)]
    assert read.call_args.kwargs["retry"]


def test_paddleocr_vl_samples_a_rotated_box_in_reading_orientation():
    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.model = object()
    with Image.new("RGB", (60, 60), "white") as image:
        image.paste("red", (25, 10, 35, 18))
        image.paste("blue", (25, 42, 35, 50))

        def read(crop, _prompt, line_count):
            assert line_count == 0
            assert crop.size == (40, 10)
            assert crop.getpixel((3, 5)) == (255, 0, 0)
            assert crop.getpixel((36, 5)) == (0, 0, 255)
            return "AB"

        with mock.patch.object(handler, "_recognize_single", side_effect=read):
            assert handler.recognize_text(image, [(10, 25, 50, 35)], "english", bubble_angles=[90]) == ["AB"]


def test_ocr_crops_hide_overlapping_neighbour_lines_only_in_the_input_copy():
    from src.core.bubble_geometry import crop_ocr_bubble

    boxes = [(0, 0, 60, 50), (30, 20, 90, 70)]
    lines = [
        [{"polygon": [[3, 5], [56, 5], [56, 18], [3, 18]]},
         {"polygon": [[3, 22], [34, 22], [34, 46], [3, 46]]}],
        [{"polygon": [[31, 22], [88, 22], [88, 45], [31, 45]]}],
    ]
    with Image.new("RGB", (90, 70), "white") as image:
        image.paste("red", (29, 28, 35, 37))
        image.paste("blue", (41, 28, 55, 37))
        with crop_ocr_bubble(image, boxes, 0, None, lines) as sample:
            assert sample.getpixel((33, 30)) == (255, 0, 0)
            assert sample.getpixel((47, 30)) == (255, 255, 255)
        # A manual selection without line information must stay intact.
        with crop_ocr_bubble(image, boxes, 0, None, [[], lines[1]]) as sample:
            assert sample.getpixel((47, 30)) == (0, 0, 255)
        assert image.getpixel((47, 30)) == (0, 0, 255)


def test_rotated_neighbour_can_reach_past_its_unrotated_box():
    from src.core.bubble_geometry import crop_ocr_bubble

    boxes = [(0, 0, 50, 50), (55, 0, 65, 50)]
    lines = [
        [{"polygon": [[2, 12], [30, 12], [30, 22], [2, 22]]}],
        [{"polygon": [[35, 20], [85, 20], [85, 30], [35, 30]]}],
    ]
    with Image.new("RGB", (90, 50), "white") as image:
        image.paste("black", (38, 21, 46, 29))
        with crop_ocr_bubble(image, boxes, 0, [0, 90], lines) as result:
            assert result.getpixel((41, 25)) == (255, 255, 255)


def test_core_passes_selected_language_to_paddleocr_vl_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.ocr import recognize_ocr_results_in_bubbles
    from src.interfaces import paddleocr_vl_interface

    handler = mock.Mock()
    handler.initialize.return_value = True
    handler.recognize_text.return_value = ["bonjour"]
    monkeypatch.setattr(
        paddleocr_vl_interface,
        "get_paddleocr_vl_handler",
        lambda: handler,
    )
    image = Image.new("RGB", (16, 16), "white")
    try:
        results = recognize_ocr_results_in_bubbles(
            image,
            [(0, 0, 16, 16)],
            ocr_engine="paddleocr_vl",
            paddleocr_vl_source_language="french",
            bubble_angles=[16],
        )
    finally:
        image.close()

    assert [result.text for result in results] == ["bonjour"]
    handler.recognize_text.assert_called_once_with(
        image,
        [(0, 0, 16, 16)],
        "french",
        bubble_angles=[16],
        textlines_per_bubble=None,
    )


def test_core_requires_language_for_paddleocr_vl() -> None:
    from src.core.ocr import recognize_ocr_results_in_bubbles

    image = Image.new("RGB", (16, 16), "white")
    try:
        with pytest.raises(ValueError, match="源语言无效"):
            recognize_ocr_results_in_bubbles(
                image,
                [(0, 0, 16, 16)],
                ocr_engine="paddleocr_vl",
            )
    finally:
        image.close()


def test_paddleocr_vl_cpu_dtype_is_safe_default() -> None:
    device, dtype = PaddleOCRVLHandler._resolve_device_and_dtype("cpu")
    assert device == "cpu"
    assert dtype == torch.float32


class _LoadedFakeModel:
    def __init__(self) -> None:
        self.moved_to = None
        self.eval_called = False

    def to(self, device: str):
        self.moved_to = device
        return self

    def eval(self):
        self.eval_called = True
        return self


def test_paddleocr_vl_initializes_with_native_transformers_5_api(monkeypatch) -> None:
    import transformers

    handler = PaddleOCRVLHandler()
    processor = object()
    model = _LoadedFakeModel()
    processor_loader = mock.Mock(return_value=processor)
    model_loader = mock.Mock(return_value=model)
    monkeypatch.setattr(handler, "_get_model_path", lambda: "model-path")
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", processor_loader)
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        model_loader,
    )

    assert handler.initialize("cpu") is True

    processor_loader.assert_called_once_with(
        "model-path",
        local_files_only=True,
    )
    model_loader.assert_called_once_with(
        "model-path",
        local_files_only=True,
        dtype=torch.float32,
    )
    assert handler.processor is processor
    assert handler.model is model
    assert model.moved_to == "cpu"
    assert model.eval_called is True


def test_paddleocr_vl_strips_html_ruby_and_normalizes_halfwidth_dots() -> None:
    assert (
        _clean_ocr_text(" これ<ruby>演習<rt>えんしゅう</rt></ruby>じゃなくて<ruby>尋問<rt>じんもん</rt></ruby>だかあ‼ ")
        == "これ演習じゃなくて尋問だかあ‼"
    )
    assert _clean_ocr_text("<ruby>漢字<rp>(</rp><rt>かんじ</rt><rp>)</rp></ruby>") == "漢字"
    assert _clean_ocr_text("<ruby>三上\n<rt>みかみ</rt></ruby>さん") == "三上\nさん"
    assert _clean_ocr_text("むむむ\uff65\uff65\uff65") == "むむむ…"
    assert _clean_ocr_text("むむむ...") == "むむむ..."
    assert _clean_ocr_text("戦略・戦史") == "戦略・戦史"


def test_paddleocr_vl_generate_cleans_ruby_tags_end_to_end() -> None:
    class _RubyProcessor(_FakeProcessor):
        def decode(self, tokens, **kwargs):
            self.decoded_tokens = tokens.tolist()
            return " <ruby>瑞希<rt>みずき</rt></ruby>さん\uff65\uff65\uff65 "

    handler = PaddleOCRVLHandler()
    handler.initialized = True
    handler.device = "cpu"
    handler.processor = _RubyProcessor()
    handler.model = _FakeModel()

    with Image.new("RGB", (16, 16), "white") as image:
        result = handler.recognize_text(image, [(0, 0, 16, 16)], "japanese")

    assert result == ["瑞希さん…"]
