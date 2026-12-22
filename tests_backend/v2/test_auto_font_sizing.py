"""Automatic translation sizing without a database or an editor session."""

from copy import deepcopy
import json
from unittest.mock import Mock, patch

import pytest
from PIL import Image, ImageDraw

from src.backend_v2.content.page_style import automatic_text_direction
from src.backend_v2.editing.native import NativeEditor
from src.backend_v2.rendering import fonts
from src.backend_v2.storage.defaults import DEFAULT_FONT_ID, DEFAULT_TEXT_STYLE
from src.core.bubble_geometry import source_bubbles
from src.core.config_models import BubbleState


def _bubble(text, *widths):
    payload = BubbleState(translated_text=text, font_size=37).to_dict()
    payload["textlines"] = [
        {"polygon": [[0, 0], [w, 0], [w, 240], [0, 240]], "direction": "v", "confidence": 0.9}
        for w in widths
    ]
    return payload


def test_original_scale_uses_oriented_lines_and_resists_small_annotations():
    bubble = _bubble("译文", 8, 29, 31)
    bubble["textlines"][1].update(
        direction="h", polygon=[[18, 0], [98, 60], [80, 84], [0, 24]],
    )
    assert fonts._source_line_size(bubble) == 30
    assert fonts._source_line_size(_bubble("无行框", 0)) is None


@pytest.mark.parametrize(("text", "direction"), [
    ("Prends ton temps.", "horizontal"),
    ("Как твои дела?", "horizontal"),
    ("OK", "vertical"),
    ("等一下，OK 吗？", "vertical"),
    ("１２ ３４", "vertical"),
])
def test_translated_sentence_direction_keeps_mixed_text_and_untranslated_art(text, direction):
    payload = dict(autoTextDirection="vertical", originalText="待って", translatedText=text)
    assert automatic_text_direction(payload) == direction
    assert automatic_text_direction(dict(payload, originalText=text)) == "vertical"
    assert automatic_text_direction(dict(payload, autoTextDirection="horizontal")) == "horizontal"


def test_explicit_rows_in_a_tall_frame_are_not_short_vertical_columns():
    block = dict(autoTextDirection="vertical", coords=[24, 12, 154, 334],
                 originalText="北口\n南口\n西口\n東口", translatedText="北门\n南门\n西门\n东门")
    assert automatic_text_direction(block) == "horizontal"
    assert automatic_text_direction(dict(block, translatedText="穿过这里\n再向北走\n然后右转")) == "vertical"
    assert automatic_text_direction(dict(block, originalText="いちばん上の扉")) == "vertical"
    assert automatic_text_direction(dict(block, coords=[0, 0, 300, 200])) == "vertical"
    assert automatic_text_direction(dict(block, translatedText="咚\n\n咚")) == "vertical"


def _column(left, **values):
    coords = [left, 10, left + 16, 110]
    payload = dict(_bubble("Where to next?", 16), autoTextDirection="vertical",
                   originalText="接下来去哪", coords=coords, sourceRegion={"coords": coords.copy()})
    return payload | values


def test_single_column_can_use_empty_space_but_not_cross_balloon_or_neighbour():
    page = Image.new("RGB", (210, 140), "white")
    draw = ImageDraw.Draw(page)
    draw.line((20, 0, 20, 140), fill="black", width=2)
    block = _column(40)
    fonts.widen_translated_columns([block], page.copy)
    left, top, right, bottom = block["coords"]
    assert 22 < left < 40 and left + right == 96 and (top, bottom) == (10, 110)
    assert block["sourceRegion"]["coords"] == [40, 10, 56, 110]
    first, second = _column(70), _column(120)
    fonts.widen_translated_columns([second, first], page.copy)
    assert first["coords"][2] <= second["coords"][0]
    assert first["coords"][2] > 86 and second["coords"][0] < 120
    # Re-running translation must not widen a frame twice.
    before = deepcopy([first, second])
    source = Mock()
    fonts.widen_translated_columns([first, second], source)
    source.assert_not_called()
    assert [first, second] == before


def test_narrow_balloon_can_use_a_small_gap_despite_faint_scan_noise():
    page = Image.new("L", (140, 120), 255)
    draw = ImageDraw.Draw(page)
    draw.point((35, 60), fill=226)
    draw.line((30, 0, 30, 120), fill=0)
    bubble = _column(40)
    fonts.widen_translated_columns([bubble], page.copy)
    left, _, right, _ = bubble["coords"]
    assert 34 <= left <= 36
    assert left + right == 96
    assert bubble["sourceRegion"]["coords"] == [40, 10, 56, 110]


def test_repeated_source_operations_do_not_read_the_expanded_layout_frame():
    bubble = _column(40)
    bubble["sourceRegion"].update(assetId="scan", rotationAngle=0)
    page = Image.new("RGB", (130, 140), "white")
    fonts.widen_translated_columns([bubble], page.copy)
    frame = bubble["coords"]
    assert frame[0] < 40
    inputs = source_bubbles([bubble], "scan", manually_annotated=False)
    assert inputs[0]["coords"] == [40, 10, 56, 110]
    assert bubble["coords"] == frame
    assert source_bubbles([bubble], "replaced", manually_annotated=False)[0]["coords"] == frame
    assert source_bubbles([bubble], "scan", manually_annotated=True)[0]["coords"] == frame


def test_column_fit_respects_other_directions_and_busy_art():
    blocks = [_column(20, translatedText="再来一次"), _column(60, rotationAngle=12),
              _column(100, autoTextDirection="horizontal"), _column(200, textlines=[])]
    open_source = Mock()
    fonts.widen_translated_columns(blocks, open_source)
    open_source.assert_not_called()
    frame = _column(55)
    page = Image.new("RGB", (128, 148), "black")
    ImageDraw.Draw(page).line((75, 0, 75, 147), fill="white")
    fonts.widen_translated_columns([frame], page.copy)
    assert frame["coords"] == [55, 10, 71, 110]


def test_native_capacity_remains_decisive_for_dense_text_and_large_emphasis():
    payloads = [_bubble("很长的译文", 32), _bubble("普通", 32), _bubble("强调！", 160)]
    payloads[-1]["coords"] = [20, 30, 400, 900]
    payloads[-1]["richText"] = {"runs": [{"len": 9, "style": {"size_pt": 37}}], "paragraphs": []}
    original = deepcopy(payloads)
    catalog = [{"id": "face", "path": payloads[0]["fontFamily"]}]

    def measure(batch, *, size_limits, fonts):
        assert batch == original and fonts is catalog
        assert size_limits["0"] == size_limits["1"] < 80 < size_limits["2"]
        return {"0": 19, "1": 34, "2": min(164, size_limits["2"])}

    with patch.object(NativeEditor, "fit_payloads", side_effect=measure) as fit:
        assert fonts._auto_font_sizes(payloads, fonts=catalog) == {0: 19, 1: 34, 2: 164}
    fit.assert_called_once()
    assert payloads == original


def test_similar_text_shares_a_limit_and_takes_only_the_final_native_sizes():
    payloads = [_bubble("甲", 26), _bubble("很长的译文", 25), _bubble("乙", 27)]

    def measure(batch, *, size_limits, fonts):
        assert len(set(size_limits.values())) == 1
        limit = size_limits["0"]
        assert 26 < limit < 49
        return {"0": limit - 2, "1": 22, "2": limit - 1}

    with patch.object(NativeEditor, "fit_payloads", side_effect=measure) as fit:
        sizes = fonts._auto_font_sizes(payloads, fonts=[])
    fit.assert_called_once()
    limit = fit.call_args.kwargs["size_limits"]["0"]
    assert sizes == {0: limit - 2, 1: 22, 2: limit - 1}


def test_title_and_other_direction_do_not_inflate_dialogue():
    body = [_bubble(text, 20) for text in ("甲", "乙", "很长一段话")]
    title = _bubble("标题", 100)
    narrow = _bubble("日", 20)
    narrow["coords"] = [0, 0, 15, 15]
    narrow["textDirection"] = "horizontal"
    for item in body:
        item["textDirection"] = "vertical"

    with patch.object(NativeEditor, "fit_payloads", return_value={}) as fit:
        fonts._auto_font_sizes(body, fonts=[])
        plain = fit.call_args.kwargs["size_limits"]
        fonts._auto_font_sizes([*body, title, narrow], fonts=[])
        mixed = fit.call_args.kwargs["size_limits"]
    assert plain == {i: mixed[i] for i in plain}
    assert mixed["4"] < mixed["0"] < 40
    assert 100 < mixed["3"] < 180


def test_empty_translations_do_not_start_native_measurement():
    with patch.object(NativeEditor, "fit_payloads") as fit:
        assert fonts._auto_font_sizes([_bubble(""), _bubble(" \n", 140)], fonts=[]) == {}
    fit.assert_not_called()


def test_missing_lines_keep_legacy_fit_and_empty_or_unmeasured_text_is_untouched():
    payloads = [_bubble("无行框"), _bubble(" \n", 150), _bubble("退化行框", 0), _bubble("标题", 130)]

    with patch.object(NativeEditor, "fit_payloads", return_value={"2": 73, "3": 128}) as fit:
        assert fonts._auto_font_sizes(payloads, fonts=[]) == {2: 73, 3: 128}
    fit.assert_called_once()
    assert set(fit.call_args.kwargs["size_limits"]) == {"3"}


@pytest.mark.parametrize(("automatic", "fields", "expected"), [
    (False, {"fontSize"}, 37),
    (True, {"textColor"}, 37),
    (True, {"fontSize"}, 31),
])
def test_only_requested_automatic_size_is_materialized(automatic, fields, expected):
    style = dict(DEFAULT_TEXT_STYLE, autoFontSize=automatic)
    style.pop("fontFamily")
    payload = _bubble("译文", 30)
    path = payload.pop("fontFamily")
    catalog = [{"id": DEFAULT_FONT_ID, "path": path}]
    page, rows = Mock(), Mock()
    page.mappings.return_value.one.return_value = {
        "default_font_id": DEFAULT_FONT_ID, "page_style_defaults_json": json.dumps(style),
    }
    rows.mappings.return_value = [{"id": "bubble", "font_id": None, "payload_json": json.dumps(payload)}]
    connection = Mock()
    connection.execute.side_effect = [page, rows]
    with (
        patch.object(fonts, "resolve_font_paths", return_value=catalog),
        patch.object(fonts, "editor_font_files", return_value=catalog),
        patch.object(NativeEditor, "fit_payloads", return_value={"0": 31}) as fit,
    ):
        [(bubble_id, persisted, render)] = fonts.materialize_render_payloads(
            connection, None, "page", initialize_auto_fields=frozenset(fields),
        )
    assert fit.call_count == int(automatic and "fontSize" in fields)
    assert bubble_id == "bubble"
    assert persisted == dict(payload, fontSize=expected)
    assert render == dict(persisted, fontFamily=path)
