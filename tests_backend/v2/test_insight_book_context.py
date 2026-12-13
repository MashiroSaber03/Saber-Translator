"""The model reads one book; page references, layer metadata and tokens stay local."""

import re

import pytest

from src.backend_v2.insight.book_context import Section, assemble, count_tokens
from src.backend_v2.insight.derived import _normalize_layer_events, _stored_layer_events
from src.backend_v2.insight.qa import _answer_context, _rank_pages, preprocess_question
from src.backend_v2.insight.repository import InsightConflict


def page(n, text=""):
    return {
        "pageNumber": n, "pageId": f"private-id-{n}",
        "analysis": {
            "page_summary": f"原页{n} {text}",
            "key_events": [{"summary": f"事件{n}", "importance": "high"}],
            "continuity_notes": f"线索{n}",
            "warnings": [{"code": "ambiguous", "message": "无法确认"}],
            "source_asset_id": "internal-source",
        },
    }


def test_guide_preserves_local_gaps_and_all_page_evidence():
    pages = [page(n) for n in range(1, 9)]
    layers = [
        [Section(i, i + 1, f"批次{i}", [], level=1) for i in (1, 3, 5, 7)],
        [Section(1, 4, "段落", [], level=2)],
        [Section(1, 8, "全书", [], level=3)],
    ]
    asset = assemble(pages, layers, page_count=8)
    text = asset["content"]
    assert "全书总览" in text and "批次1" not in text
    assert [(lo, hi, layer, text[start:end].strip()) for lo, hi, layer, start, end in asset["guideSpans"]] == [
        (1, 4, 2, "第1–4页 段落"), (5, 6, 1, "第5–6页 批次5"), (7, 8, 1, "第7–8页 批次7"),
    ]
    for n in range(1, 9):
        assert all(f"{key}{n}" in text for key in ("原页", "事件", "线索"))
    assert text.count("无法确认") == 8
    assert "internal-source" not in text and "private-id" not in text
    assert asset["tokenCount"] == count_tokens(text)


def test_missing_pages_are_explicit_and_never_filled_with_made_up_events():
    asset = assemble([page(2), page(5)], [], page_count=7)
    assert "1–1、3–4、6–7" in asset["content"]
    assert "第3页" not in asset["content"]


def test_token_budget_keeps_source_order_and_never_silently_drops_the_tail():
    pages = [page(n, "读者需要看到整本漫画。" * 30) for n in range(1, 25)]
    batches = [Section(i, i + 1, "一组摘要", [], level=1) for i in range(1, 25, 2)]
    groups = [Section(i, i + 5, "段落", [], level=2) for i in range(1, 25, 6)]
    for budget in (3800, 180):
        asset = assemble(pages, [batches, groups], page_count=24, budget=budget)
        text = asset["content"]
        assert count_tokens(text) == asset["tokenCount"] <= budget
        assert asset["guideSpans"]
        for first, last, level, start, end in asset["guideSpans"]:
            assert text[start:end].startswith(f"第{first}–{last}页 ")
            assert ("一组摘要" if level == 1 else "段落") in text[start:end]
        spans = re.findall(r"^第(\d+)(?:–(\d+))?页 ", text, re.MULTILINE)
        assert [n for a, b in spans for n in range(int(a), int(b or a) + 1)] == list(range(1, 25))
    with pytest.raises(InsightConflict, match="超出预算"):
        assemble(pages, [], page_count=24, budget=10)


def test_exact_search_can_recover_a_page_outside_the_vector_shortlist():
    pages = [page(n) for n in range(1, 12)]
    pages[-1]["analysis"]["key_events"][0]["summary"] = "在天文台调试 NOVA 接收器"
    question = "谁在天文台安装了 Nova？"
    query = preprocess_question(question)
    assert query["cleanQuery"] == question
    assert {"天文", "文台", "nova"} <= set(query["keywords"])
    results = _rank_pages(pages, {1: 0.95, 2: 0.7}, {1: 0.9, 2: 0.9}, query["keywords"], 2)
    assert {row["pageNumber"] for row in results} == {1, 11}
    assert all(0 < row["hybridScore"] <= 1 for row in results)
    assert "NOVA" in str(results) and "internal-source" not in str(results)


def test_question_context_keeps_each_guide_and_neighbor_only_once():
    rows = [
        {"pageNumber": n, "document": f"第{n}页 原页{n}",
         "parentContext": [{"layerIndex": 1, "content": {"summary": "共同导读"}}],
         "adjacentPages": {str(i): f"原页{i}" for i in [n - 1, n + 1]}}
        for n in (2, 4, 3)
    ]
    text = _answer_context(rows)
    assert text.count("共同导读") == 1
    assert all(text.count(f"原页{i}") == 1 for i in range(1, 6))


def test_legacy_summary_records_do_not_loosen_validation_for_new_responses():
    events = [{"event": "早期事件", "importance": "low"}, "旧的字符串"]
    assert [row["summary"] for row in _stored_layer_events({"key_events": events})] == ["早期事件", "旧的字符串"]
    with pytest.raises(ValueError):
        _normalize_layer_events(events)
