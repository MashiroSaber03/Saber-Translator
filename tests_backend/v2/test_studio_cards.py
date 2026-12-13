"""Studio authoring, chat context and portable character cards."""

from copy import deepcopy
import base64
from io import BytesIO
import json
from types import SimpleNamespace

import pytest
from PIL import Image, PngImagePlugin

from src.backend_v2.studio.generation import assemble_card, character_context, portrait_prompt
from src.backend_v2.studio.media import read_card_png, write_card_png
from src.backend_v2.studio.pure import (
    CORE_FACETS, PERSONALITY_FACETS, UNBOUND_NAME, build_export_bundle, card_design, create_empty_document,
    import_document_payload, match_lorebook, render_names, summary_context,
)
from src.backend_v2.studio.service import (
    DefaultStudioAlgorithms, _apply_generated_section, _prepare_chat_prompt, _recall_exchange,
)


def _document(kind="story", mode="original"):
    name = {"original": "田中小雨", "custom": "林澄", "unbound": UNBOUND_NAME}[mode]
    doc = create_empty_document("test-book", title=name)
    doc["origin"] = {"type": "analysis", "source_character": "田中小雨"}
    doc["identity"]["design"] = card_design({
        "kind": kind, "nameMode": mode, "direction": "仅供创作的备注",
    })
    return doc


def _draft():
    return {
        "temperament": "外冷内热。", "speech": "窘迫时话变短。",
        "description": "怕黑，喜欢热茶", "personality": "遇到误会会先辩解，事后主动补救",
        "scenario": "票务员与临时列车长", "system_prompt": "只演自己的部分",
        "examples": [{"user": "晚了", "reply": "我来。"}, {"user": "慢点", "reply": "抱歉。"}],
        "direction": "末班车到站前安排好座位", "events": [
            {"title": title, "keys": [key], "content": body} for title, key, body in [
                ("出发", "上车", "先确认到站时间"), ("意外", "到站", "雨停了"),
            ]
        ],
        "foreshadowing": {
            "title": "旧票", "keys": ["票根"],
            "opening": "*我拿出票根* {{user}}，坐吗？", "condition": "翻看背面",
            "truth": "背后是爷爷的笔迹",
        },
        "lore": [{"title": "列车", "keys": ["补票"], "content": "车上不能补票"}],
        "first_message": "我想先听听你的看法。",
        "reactions": [{"title": "关心", "keys": ["难过"], "content": "先问是否想说。"}],
    }


def test_evidence_finds_unambiguous_speakers_and_avoids_old_identity_on_partial_rewrite():
    doc = _document("personality", "custom")
    character = {"name": "田中小雨", "aliases": ["雨酱"], "key_moments": [{"page": 1}]}
    cast = [character, {"name": "田中小雪"}]
    timeline = {"status": "ready", "characters": cast, "characterPage": {"nextCursor": None}}
    pages = [
        {"pageNumber": n, "analysis": {
            "page_summary": "一段对白", "source_asset_id": f"image{n}",
            "key_events": [{"summary": name + "回答了问题"}],
        }} for n, name in enumerate(("田中小雨", "两人", "小雨", "雨酱", "小雪", "田中小雨", "小雨"), 1)
    ]
    source = SimpleNamespace(
        get_timeline=lambda **_: timeline, snapshot=lambda **_: SimpleNamespace(pages=pages),
    )
    context = character_context(source, doc, "full", None)
    assert {p["number"] for p in context["samples"]} == {1, 3, 4, 6, 7}
    assert character_context(source, doc, "identity", None)["samples"] == context["samples"]
    assert sum("sourceAssetId" in p for p in context["samples"]) == 4
    doc["identity"]["design"]["usePages"] = False
    cast.append({"name": "木村小雨"})
    context = character_context(source, doc, "full", None)
    assert {p["number"] for p in context["samples"]} == {1, 4, 6}
    assert not any("sourceAssetId" in p for p in context["samples"])
    assert "田中小雨" not in str(character_context(None, doc, "greetings", {"payload": "田中小雨"}))


def test_story_uses_related_profiles_for_portrait_and_draft_but_not_detached_personas(monkeypatch):
    doc = _document()
    doc["identity"]["design"]["playerRole"] = "小雪"
    lead = {"name": "田中小雨", "description": "跟静姐学过画画", "key_moments": []}
    cast = [
        lead, *({"name": f"路人{i}", "description": "过客"} for i in range(12)),
        {"name": "川岛静", "aliases": ["静姐"], "description": "美术老师"},
        {"name": "田中小雪", "description": "小雨的堂妹"},
    ]
    timeline = {"status": "ready", "characters": [lead], "characterPage": {"nextCursor": "2"}, "content": {}}
    source = SimpleNamespace(
        get_timeline=lambda **_: timeline, list_timeline_characters=lambda **_: {"characters": cast},
        snapshot=lambda **_: SimpleNamespace(pages=[]),
    )
    context = character_context(source, doc, "full", None)
    assert len(context["supportingCast"]) == 10
    assert lead["name"] not in context["supportingCast"]
    calls = []

    def complete(messages, **options):
        calls.append(messages[0]["content"])
        if len(calls) == 3:
            return options["parser"](json.dumps({"corrections": {"2": "与堂妹坐上末班车"}}))
        return options["parser"](json.dumps(_draft()))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    card = algo.generate(doc, section="full", config={}, analysis_context={**context, "pageImages": {3: "image"}})
    assert len(calls) == 3 and card["identity"]["scenario"] == "与堂妹坐上末班车"
    assert card["coreMessages"]["first_message"] == _draft()["foreshadowing"]["opening"]
    assert "<START>" not in calls[2] and _draft()["system_prompt"] not in calls[2]
    for prompt in (calls[0][-1]["text"], calls[1], calls[2]):
        assert "小雨的堂妹" in prompt and "美术老师" in prompt
    detached = character_context(source, _document("personality", "unbound"), "full", None)
    assert "小雨的堂妹" not in str(detached) and "田中小雪" in detached["cast"]


@pytest.mark.parametrize("corrections", [{}, {"-1": "改写"}, {"0": "删掉对方占位符"}, {"1": " "}])
def test_story_check_preserves_frozen_sections_and_rejects_unsafe_changes(monkeypatch, corrections):
    from src.shared.openai_execution import OpenAICompatibleBusinessRetryableError

    doc = _document()
    doc["status"]["frozen_sections"] = ["identity", "lorebook"]
    doc["identity"]["description"] = "锁定的设定"
    original = deepcopy(doc)
    calls = []

    def complete(messages, **options):
        calls.append(messages[0]["content"])
        return options["parser"](json.dumps(_draft() if len(calls) == 1 else {"corrections": corrections}))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    context = {"character": {"name": "田中小雨"}, "supportingCast": {"田中小雪": "小雨的堂妹"}}
    if corrections:
        with pytest.raises(OpenAICompatibleBusinessRetryableError):
            algo.generate(doc, section="full", config={}, analysis_context=context)
    else:
        generated = algo.generate(doc, section="full", config={}, analysis_context=context)
        assert generated["identity"] == doc["identity"]
    assert len(calls) == 2 and "锁定的设定" not in calls[1] and "爷爷的笔迹" not in calls[1]
    assert doc == original


def test_story_keeps_the_hidden_fact_and_condition_when_only_a_pronoun_remains():
    card = assemble_card(_document(), _draft())
    entries = card["lorebook"]["entries"]
    opening = card["coreMessages"]["first_message"]
    assert len(match_lorebook(entries, opening)) == 3
    for text in ("把它翻过来。", "翻看一本书", "我选择离开"):
        background = match_lorebook(entries, text)
        assert [e["comment"].split(" · ")[0] for e in background] == ["主线", "伏笔"]
        assert "翻看背面" in background[1]["content"] and "爷爷的笔迹" in background[1]["content"]
    hits = match_lorebook(entries, "把票根翻过来，背面写着什么？")
    assert len(hits) == 3
    assert any("翻看背面" in hit["content"] and "爷爷的笔迹" in hit["content"] for hit in hits)
    assert match_lorebook(entries, opening, budget=0) == background
    entries[1]["prevent_recursion"] = False
    assert len(match_lorebook(entries, opening)) == 4


def test_visual_evidence_prioritizes_the_speakers_lines_and_keeps_group_milestones():
    doc = _document()
    character = {"name": "田中小雨", "key_moments": [{"page": 1}, {"page": 3}]}
    timeline = {"status": "ready", "characters": [character], "characterPage": {"nextCursor": None}, "content": {}}
    pages = [
        {"pageNumber": n, "analysis": {
            "page_summary": "在场的人相互让步", "source_asset_id": f"image{n}",
            "key_events": [{"summary": line, "event_type": "dialogue"}],
        }} for n, line in enumerate([
            "所有人到场", "小雨反问「你认真的？」", "同伴答应帮忙",
            "小雨摇头", "小雨说「好吧」", "小雨叹气", "小雨收拾好行李",
        ], 1)
    ]
    source = SimpleNamespace(
        get_timeline=lambda **_: timeline, snapshot=lambda **_: SimpleNamespace(pages=pages),
    )
    samples = character_context(source, doc, "full", None)["samples"]
    assert {s["number"] for s in samples} == set(range(1, 8))
    assert [s["sourceAssetId"] for s in samples[:2]] == ["image2", "image5"]
    assert "反问" in samples[0]["events"]
    assert sum("sourceAssetId" in s for s in samples) == 4


def test_persona_samples_separate_speakers_and_retain_decisions_and_qualifiers():
    doc = _document("personality", "unbound")
    lead = {"name": "领航女孩（短发）", "key_moments": []}
    doc["origin"]["source_character"] = lead["name"]
    timeline = {
        "status": "ready", "characters": [lead, {"name": "领队女孩（长发）"}, {"name": "北辰"}],
        "characterPage": {"nextCursor": None},
    }
    scenes = [
        ["女孩说「谁知道呢」"],
        ["领航女孩停步，北辰答道「我自己走」"],
        ["北辰问「还等吗」", "领航女孩提醒「别急，北辰会来」"],
        ["领航女孩反悔", "领航女孩主动留下"],
        ["领航女孩说「不等了，我先走了」"],
        ["领航女孩望向窗外"],
        ["领航女孩说「这是谁的主意」"],
    ]
    pages = [{"pageNumber": n, "analysis": {
        "source_asset_id": f"img{n}", "page_summary": "场景",
        "warnings": [{"message": "说话者不明"}] if n == 5 else [],
        "key_events": [{"summary": line, "importance": "high" if n == 4 else "normal"} for line in lines],
    }} for n, lines in enumerate(scenes, 1)]
    source = SimpleNamespace(
        get_timeline=lambda **_: timeline, snapshot=lambda **_: SimpleNamespace(pages=pages),
    )
    samples = character_context(source, doc, "full", None)["samples"]
    assert [s["number"] for s in samples[:2]] == [3, 7]
    by_page = {s["number"]: s for s in samples}
    assert 1 not in by_page
    assert by_page[2]["events"] == "领航女孩停步"
    assert by_page[3]["preceding"] == "北辰问「还等吗」"
    assert by_page[3]["events"] == "领航女孩提醒「别急，北辰会来」"
    assert "preceding" not in by_page[4]
    assert "主动留下" in by_page[4]["events"] and "sourceAssetId" in by_page[4]


def test_personality_balances_evidence_across_the_book_without_adding_image_requests():
    lead = {"name": "田中小雨", "key_moments": [{"page": 80}]}
    doc = _document("personality", "unbound")
    pages = [{"pageNumber": n, "analysis": {
        "source_asset_id": f"asset-{n}", "page_summary": "多人场景",
        "key_events": [{"summary": "小雨答「我来吧」" if n <= 30 else "小雨把机会让给同伴"}],
    }} for n in range(1, 121)]
    source = SimpleNamespace(
        get_timeline=lambda **_: {
            "status": "ready", "characters": [lead], "characterPage": {"nextCursor": None},
        },
        snapshot=lambda **_: SimpleNamespace(pages=pages),
    )
    samples = character_context(source, doc, "full", None)["samples"]
    numbers = {sample["number"] for sample in samples}
    assert len(samples) == len(numbers) <= 18
    assert len({(n - 1) // 30 for n in numbers}) == 4
    images = [sample["number"] for sample in samples if "sourceAssetId" in sample]
    assert len(images) == 4 and 80 in images
    doc["identity"]["design"]["usePages"] = False
    assert character_context(source, doc, "full", None)["samples"] == [
        {key: value for key, value in sample.items() if key != "sourceAssetId"} for sample in samples
    ]


def test_selective_entries_still_require_the_players_action_and_do_not_self_trigger():
    doc = _document()
    doc = _apply_generated_section(doc, assemble_card(doc, _draft()), section="full")
    entry = next(e for e in doc["lorebook"]["entries"] if "爷爷的笔迹" in e["content"])
    entry.update(constant=False, selective=True, secondary_keys=["翻看"])
    request = {
        "document": doc, "messages": [], "summaryBlocks": [], "variables": {}, "runtimeState": {},
    }

    def turn(assistant, player):
        messages = request["messages"]
        for role, content in (("assistant", assistant), ("user", player)):
            messages.append({"messageId": str(len(messages)), "role": role, "content": content, "attachments": []})
        system, _, hits, _, _ = _prepare_chat_prompt(request)
        return system, len(hits)

    system, count = turn(doc["coreMessages"]["first_message"], "随你。")
    assert count == 2 and "爷爷的笔迹" not in system
    system, count = turn("要翻看这张票根吗？", "换个话题吧。")
    assert count == 2 and "爷爷的笔迹" not in system
    assert turn("我把票根收好。", "去吃饭吧。")[1] == 1
    assert "爷爷的笔迹" in turn("我从包里取出票根。", "翻看背面。")[0]
    assert "爷爷的笔迹" not in turn("我再次翻看票根。", "请结账。")[0]
    assert "爷爷的笔迹" in turn("到餐厅了。", "把票根拿出来，翻看背面。")[0]
    assert "爷爷的笔迹" not in turn("票根又放回去了。", "结账。")[0]


def test_persona_reacts_to_current_player_message_not_greeting_or_previous_topic():
    doc = _document("personality", "unbound")
    card = _apply_generated_section(doc, assemble_card(doc, _draft()), section="full")
    request = {
        "document": card, "messages": [], "summaryBlocks": [], "variables": {}, "runtimeState": {},
    }
    for text, reply, expected in [
        ("别难过。", "你好。", False),
        ("今天过得如何？", "我有点难过。", True),
        ("你为什么难过？", "聊点别的吧。", False),
    ]:
        for role, value in (("assistant", text), ("user", reply)):
            request["messages"].append({
                "messageId": str(len(request["messages"])), "role": role, "content": value, "attachments": [],
            })
        system, _, hits, *_ = _prepare_chat_prompt(request)
        assert bool(hits) == expected
        assert ("先问是否想说。" in system) == expected


def test_repetition_guidance_follows_recent_character_replies_and_respects_selected_habits():
    doc = _document("personality", "unbound")
    request = {
        "document": doc, "messages": [], "summaryBlocks": [], "variables": {}, "runtimeState": {},
    }

    def turn(reply):
        for role, line in (("assistant", reply), ("user", "好啊，你看呢？")):
            request["messages"].append({
                "messageId": str(len(request["messages"])), "role": role, "content": line, "attachments": [],
            })

    def guided():
        original = deepcopy(request)
        _, history, *_ = _prepare_chat_prompt(request)
        assert request == original
        assert history[-2]["content"] == original["messages"][-2]["content"]
        return "开头相同" in history[-1]["content"]

    for line in ("等等，慢点。", "这不一样。", "我想到了。等等，别走。"):
        turn(line)
    assert not guided()
    turn("回来！等等，听我说完。")
    assert guided()
    doc["identity"]["design"]["facets"].append("catchphrases")
    assert not guided()
    doc["identity"]["design"]["facets"].pop()
    for line in ("原来如此。", "那就去吧。", "明天再联系。"):
        turn(line)
    assert not guided()
    request["document"] = _document()
    for _ in range(3):
        turn("等等，听我说。")
    assert not guided()


def test_memory_is_recalled_without_replaying_scenes_or_overriding_legacy_prompts():
    doc = _document()
    doc = _apply_generated_section(doc, assemble_card(doc, _draft()), section="full")
    # Existing cards and authors who switch back to a keyed clue retain that behavior.
    clue = next(e for e in doc["lorebook"]["entries"] if "爷爷的笔迹" in e["content"])
    clue["constant"] = False
    request = {
        "document": doc, "summaryThroughMessageId": "1", "variables": {}, "runtimeState": {},
        "messages": [
            {"messageId": "1", "role": "assistant", "content": "旧回复", "attachments": []},
            {"messageId": "2", "role": "user", "content": "你记得我们约在哪吗？", "attachments": []},
        ],
        "summaryBlocks": [{"summary": "翻看票根后，玩家把见面地点改成了南门。"}],
    }
    system, history, hits, _, _ = _prepare_chat_prompt(request)
    assert system.count("南门") == 1 and "爷爷的笔迹" not in system
    assert len(hits) == 1 and len(history) == 1
    assert "早期记忆" in history[0]["content"] and "南门" not in history[0]["content"]
    del doc["identity"]["design"]
    assert "早期记忆" not in _prepare_chat_prompt(request)[1][0]["content"]


def test_personality_recall_keeps_supplied_traits_distinct_from_character_speculation():
    doc = _document("personality", "unbound")
    request = {
        "document": doc, "variables": {}, "runtimeState": {}, "summaryBlocks": [],
        "messages": [
            {"messageId": "1", "role": "assistant", "content": "你好。", "attachments": []},
            {"messageId": "2", "role": "user", "content": "我和你各自喜欢什么？", "attachments": []},
        ],
    }
    assert "记忆中的角色是你" not in _prepare_chat_prompt(request)[1][-1]["content"]
    request.update(summaryBlocks=[{"summary": "角色爱听歌。玩家爱散步。"}], summaryThroughMessageId="1")
    system, history, *_ = _prepare_chat_prompt(request)
    assert "角色爱听歌。玩家爱散步。" in system
    assert "记忆中的角色是你，玩家是对方" in history[-1]["content"]
    request["document"] = _document()
    assert "记忆中的角色是你" not in _prepare_chat_prompt(request)[1][-1]["content"]


def test_specific_recall_quotes_only_the_latest_matching_exchange_without_triggering_old_events():
    doc = _document()
    doc = _apply_generated_section(doc, assemble_card(doc, _draft()), section="full")
    lines = [
        ("user", "西堤码头的明信片呢？"), ("assistant", "和信封一起交给了你。"),
        ("user", "西堤码头的明信片呢？"), ("assistant", "上次记错了。夹在票根里，背面写了「晚风」。"),
        ("user", "下午走吗？"), ("assistant", "午饭后再说。"),
        ("user", "西堤码头的明信片上写了什么？"),
    ]
    request = {
        "document": doc, "summaryThroughMessageId": "3", "variables": {}, "runtimeState": {},
        "messages": [{"messageId": str(i), "role": role, "content": text, "attachments": []}
                     for i, (role, text) in enumerate(lines)],
        "summaryBlocks": [{"summary": "后来改寄给了祖母。"}],
    }
    original = deepcopy(request)
    system, history, hits, *_ = _prepare_chat_prompt(request)
    assert request == original and len(history) == 3
    assert "晚风" in history[-1]["content"] and "信封" not in str(history)
    assert "祖母" in system and all(e["constant"] for e in hits)
    assert "先确认到站时间" not in system
    assert "晚风" not in str(_prepare_chat_prompt(request, apply_user_input=False))
    request["messages"][-1]["content"] = "那明信片呢？"
    assert "晚风" not in str(_prepare_chat_prompt(request))
    request["messages"][-1]["content"] = lines[-1][1]
    del doc["identity"]["design"]
    assert "晚风" not in str(_prepare_chat_prompt(request))


def test_memory_distinguishes_both_speakers_and_compacts_plain_records(monkeypatch):
    messages = [
        {"role": "user", "content": "改口，短笛还给了沙弥。"},
        {"role": "assistant", "content": "是你亲手交给他的吗？"},
    ]
    old = [{"summary": "玩家：唐玉，制琴师。\n角色：小遥。"}, {"summary": "短笛属于沙弥，由唐玉暂管。"}]
    algo = DefaultStudioAlgorithms()
    prompts = []

    def complete(prompt, *, validator, **options):
        prompts.append(prompt)
        return validator({"player": "唐玉", "character": "小遥", "summary": ["已归还短笛。", "交接方式未确认。"]})

    monkeypatch.setattr(algo, "_chat_json", complete)
    result = algo.summarize([summary_context(old), *messages], config={})
    assert result == {"summary": "玩家资料：唐玉\n角色资料：小遥\n已归还短笛。\n交接方式未确认。"}
    assert old[0]["summary"] in prompts[0] and old[1]["summary"] in prompts[0]
    assert prompts[0].index("唐玉") < prompts[0].index("改口")
    assert '{"玩家": "改口' in prompts[0] and '{"角色": "是你' in prompts[0]
    algo.summarize(messages, config={})
    assert "已有会话摘要" not in prompts[1]
    formats = [json.loads(p[p.rindex('{"player"'):]) for p in prompts]
    assert len(formats[0]["summary"]) > len(formats[1]["summary"]) == 1
    assert "附和" in formats[1]["character"]


def test_summary_accepts_profile_only_and_older_providers_but_not_empty_records(monkeypatch):
    algo = DefaultStudioAlgorithms()
    value = {"player": "不吃辣。", "summary": []}

    def complete(prompt, *, validator, **options):
        return validator(value)

    monkeypatch.setattr(algo, "_chat_json", complete)
    assert algo.summarize([], config={}) == {"summary": "玩家资料：不吃辣。"}
    value = {"summary": "双方还未约好时间。"}
    assert algo.summarize([], config={}) == value
    for value in ({"summary": []}, {"summary": [" ", None]}, {"summary": ["   "]}, {"summary": "", "character": 3}):
        with pytest.raises(ValueError):
            algo.summarize([], config={})


@pytest.mark.parametrize(("earlier", "question"), [
    ("如果我们去丛林旅行，你会带什么？", "如果我们能举办一场展览，你想展示什么？"),
    ("如果是你，会挑哪一种颜色？", "如果是你，会想知道原因还是先离开？"),
    ("Photography was part of the day trip.", "Would you recommend photography as a hobby for my friend?"),
])
def test_recall_ignores_shared_openings_and_isolated_words(earlier, question):
    archive = [{"role": "user", "content": earlier}, {"role": "assistant", "content": "得想想。"}]
    assert not _recall_exchange(archive, question, len(archive))


def test_recall_uses_a_shared_subject_even_when_the_reply_is_brief():
    archive = [
        {"role": "user", "content": "我已经把那张湖畔合影还给朋友，刚刚交还的。"},
        {"role": "assistant", "content": "好，合影还给他了。"},
    ]
    question = "我究竟有没有把湖畔合影还给别人，记得当时的说法吗？"
    quote = _recall_exchange(archive, question, len(archive))
    assert quote["玩家"] == archive[0]["content"]
    assert not _recall_exchange(archive, question, 0)


def test_shorter_player_correction_beats_verbose_old_exchange():
    doc = _document("personality", "unbound")
    lines = [
        ("user", "西窗边的那把折扇现在是借给了阿秋。"),
        ("assistant", "我记下了。"),
        ("user", "更正，西窗边的折扇由千夏保管。"),
        ("assistant", "好。"),
        ("user", "西窗边的那把折扇现在是借给了谁？"),
    ]
    request = {
        "document": doc, "summaryThroughMessageId": "3", "variables": {}, "runtimeState": {},
        "messages": [{"messageId": str(i), "role": role, "content": text, "attachments": []}
                     for i, (role, text) in enumerate(lines)],
        "summaryBlocks": [{"summary": "曾经借出折扇。"}],
    }
    _, history, *_ = _prepare_chat_prompt(request)
    message = history[-1]["content"]
    assert "阿秋" not in message
    assert message.index("千夏") < message.index("[本轮玩家发言]") < message.index(lines[-1][1])
    assert message.count(lines[-1][1]) == 1
    # The very same correction in the visible history supersedes the archive.
    request["summaryThroughMessageId"] = "1"
    _, visible, *_ = _prepare_chat_prompt(request)
    assert "千夏" in visible[0]["content"]
    assert "千夏" not in visible[-1]["content"] and "[本轮玩家发言]" not in visible[-1]["content"]
    assert "阿秋" not in str(visible)


def test_recall_finds_an_explicit_subject_without_matching_unrelated_question_fragments():
    turns = [
        ("user", "春季展演得先收到邀请才算报名，现在还在等。"), ("assistant", "好，先不排期。"),
        ("user", "我最后没有听到，你问的是什么？"), ("assistant", "我问你要不要再坐一下。"),
        ("user", "春季展演、值班和调休，最后有没有定下来的是什么？"),
    ]
    request = {
        "document": _document("personality", "custom"), "summaryThroughMessageId": "3",
        "messages": [{"messageId": str(i), "role": role, "content": value, "attachments": []}
                     for i, (role, value) in enumerate(turns)],
        "summaryBlocks": [{"summary": "双方谈过今后的安排。"}], "variables": {}, "runtimeState": {},
    }
    _, history, *_ = _prepare_chat_prompt(request)
    assert "还在等" in history[-1]["content"] and "坐一下" not in history[-1]["content"]


@pytest.mark.parametrize("mode", ["original", "custom", "unbound"])
def test_personality_uses_only_distilled_evidence_and_exports_no_provenance(monkeypatch, mode):
    doc = _document("personality", mode)
    calls = []

    def complete(messages, **options):
        calls.append((messages[0]["content"], options))
        if len(calls) == 1:
            return options["parser"](json.dumps({
                "temperament": "遇事先顾及对方。", "speech": "说话干脆。", "scenario": "新伙伴。",
                "preferences": "怕黑，喜欢热茶", "identity": "旧职业",
            }, ensure_ascii=False))
        return options["parser"](json.dumps({
            **_draft(), "description": "先替对方考虑。", "personality": "开口干脆。",
        }, ensure_ascii=False))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    generated = algo.generate(doc, section="full", config={}, analysis_context={
        "character": {"name": "田中小雨"}, "samples": [{"number": 8}, {"number": 5}, {"number": 2}],
        "pageImages": {8: "data:image/jpeg;base64,eA==", 2: "data:image/jpeg;base64,eQ=="},
        "cast": ["田中小雨", "A", "id", "茶", "Char", "User"], "timeline": {"secret": "不可移植的剧情"},
    })
    assert len(calls) == 2 and calls[0][1]["prefer_vlm"]
    assert [p["text"] if p["type"] == "text" else p["image_url"]["url"] for p in calls[0][0][:-1]] == [
        "原作第8页：", "data:image/jpeg;base64,eA==", "原作第2页：", "data:image/jpeg;base64,eQ==",
    ]
    evidence = json.loads(calls[0][0][-1]["text"].splitlines()[1])
    assert [sample["number"] for sample in evidence["samples"]] == [8, 2, 5]
    assert not calls[1][1]["prefer_vlm"]
    assert "田中小雨" in str(calls[0][0])
    assert "遇事先顾及对方" in calls[1][0]
    assert not any(word in calls[1][0] for word in ("田中小雨", "怕黑", "旧职业", "喜欢热茶"))
    card = _apply_generated_section(doc, generated, section="full")
    assert card["identity"]["name"] == doc["identity"]["name"]
    assert card["identity"]["description"] == "先替对方考虑。"
    assert card["identity"]["scenario"] == "新伙伴。"
    assert card["identity"]["personality"] == "开口干脆。"
    assert _draft()["system_prompt"] in card["coreMessages"]["system_prompt"]
    assert _draft()["system_prompt"] not in card["coreMessages"]["post_history_instructions"]
    bundle = build_export_bundle(card)
    for payload in (bundle["v2"], bundle["v3"], read_card_png(write_card_png(bundle, base_image_path=None))):
        public = json.dumps(payload, ensure_ascii=False)
        assert "仅供创作" not in public and "不可移植" not in public
        if mode != "original":
            assert "田中小雨" not in public
        restored = import_document_payload("book", payload)
        assert restored["identity"]["design"]["nameMode"] == mode
        assert restored["identity"]["design"]["facets"] == list(CORE_FACETS)
        assert restored["coreMessages"]["post_history_instructions"] == card["coreMessages"]["post_history_instructions"]
        assert restored["coreMessages"]["message_example"].count("<START>") == 2
        assert restored["origin"]["source_character"] is None
    if mode == "unbound":
        assert render_names("{{char}}陪{{user}}", card["identity"]) == "我陪你"
        assert "仅在被问及姓名时" in card["coreMessages"]["system_prompt"]
        assert "取名" not in card["coreMessages"]["post_history_instructions"]
        system, history, *_ = _prepare_chat_prompt({
            "document": card, "variables": {}, "runtimeState": {}, "summaryBlocks": [],
            "messages": [{"messageId": "m", "role": "user", "content": "今天怎么样？", "attachments": []}],
        })
        assert UNBOUND_NAME not in system and "取名" not in history[-1]["content"]


def test_personality_has_no_preset_place_or_occupation_without_a_user_brief():
    doc = _document("personality", "unbound")
    doc["identity"]["design"]["direction"] = ""
    assert not assemble_card(doc, _draft())["identity"]["scenario"]


def test_unbound_opener_must_not_introduce_a_placeholder_as_a_name(monkeypatch):
    from src.shared.openai_execution import OpenAICompatibleBusinessRetryableError

    doc = _document("personality", "unbound")
    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", lambda messages, **opts: opts["parser"](json.dumps({
        **_draft(), "alternate_greetings": ["你好，我是{{char}}。"],
    })))
    with pytest.raises(OpenAICompatibleBusinessRetryableError, match="无名人格卡"):
        algo.generate(doc, section="greetings", config={})


def test_persona_distinguishes_source_evidence_from_scene_and_retains_selected_facts(monkeypatch):
    doc = _document("personality", "custom")
    design = doc["identity"]["design"]
    design.update(facets=["temperament", "speech", "skills", "relationships"], direction="在海边做向导")
    calls = []

    def complete(messages, **options):
        calls.append(messages[0]["content"])
        if len(calls) == 1:
            return options["parser"](json.dumps({
                "temperament": "沉稳。", "speech": "说话轻。", "skills": "会潜水。",
                "relationships": "与林秋是朋友。", "preferences": "喜欢草莓。", "scenario": "海边的向导。",
            }))
        return options["parser"](json.dumps({**_draft(), "description": "沉着。", "personality": "声音轻。"}))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    card = algo.generate(doc, section="full", config={}, analysis_context={
        "cast": ["林秋", "田中小雨"], "character": {"name": "田中小雨", "description": "会潜水"},
        "samples": [{"summary": "同场的另一人担任导演", "preceding": "林秋帮忙提行李",
                     "events": "本人说了一声谢谢", "number": 1}],
    })
    assert len(calls) == 2 and "导演" not in calls[0] and "谢谢" in calls[0]
    assert "林秋帮忙提行李" in calls[0] and "行李" not in calls[1]
    assert "草莓" not in calls[1] and "田中小雨" not in calls[1]
    assert card["identity"]["description"] == "沉着。\n会潜水。\n与林秋是朋友。"
    assert card["identity"]["scenario"] == "海边的向导。"
    guide = card["coreMessages"]["post_history_instructions"]
    assert PERSONALITY_FACETS["preferences"] in guide
    assert PERSONALITY_FACETS["skills"] not in guide
    assert PERSONALITY_FACETS["relationships"] not in guide
    assert "草莓" not in guide


@pytest.mark.parametrize("invalid", [[], ["unknown"], ["speech", "speech"], [4], "speech", None])
def test_personality_rejects_ambiguous_scope(invalid):
    with pytest.raises(ValueError, match="提取范围|人格特征"):
        card_design({"kind": "personality", "facets": invalid})


def test_scope_defaults_and_character_card_roundtrip():
    assert "facets" not in card_design({"kind": "story"})
    with pytest.raises(ValueError, match="只有人格卡"):
        card_design({"kind": "story", "facets": ["speech"]})
    doc = _document("personality", "custom")
    design = doc["identity"]["design"]
    assert design["facets"] == list(CORE_FACETS)
    design["facets"] = ["speech", "interests"]
    result = assemble_card(doc, {**_draft(), "interests": "喜欢观星。", "preferences": "喜欢热茶。"})
    saved = _apply_generated_section(doc, result, section="full")
    assert saved["identity"]["description"] == "喜欢观星。"
    assert saved["identity"]["personality"] == "窘迫时话变短。"
    instructions = saved["coreMessages"]["post_history_instructions"]
    assert PERSONALITY_FACETS["interests"] not in instructions
    assert PERSONALITY_FACETS["habits"] in instructions
    bundle = build_export_bundle(saved)
    for payload in (bundle["v2"], bundle["v3"], read_card_png(write_card_png(bundle, base_image_path=None))):
        restored = import_document_payload("book", payload)
        assert restored["identity"]["design"]["facets"] == design["facets"]
        assert restored["identity"]["design"]["direction"] == ""
        assert restored["identity"]["scenario"] == "票务员与临时列车长"
    # An old card can be opened without silently replacing existing prose.
    del bundle["v3"]["data"]["extensions"]["saber"]["design"]["facets"]
    old = import_document_payload("book", bundle["v3"])
    assert old["identity"]["design"]["facets"] == list(CORE_FACETS)
    assert old["identity"]["description"] == saved["identity"]["description"]


@pytest.mark.parametrize("facet", PERSONALITY_FACETS)
def test_each_facet_can_be_extracted_alone(facet):
    doc = _document("personality", "unbound")
    design = doc["identity"]["design"] = card_design({"kind": "personality", "facets": [facet]})
    prompt = portrait_prompt({"character": {"name": "原名"}}, design=design)
    schema = json.loads(prompt.splitlines()[-1].split("：", 1)[1])
    assert [key for key, hint in schema.items() if not hint.startswith("仅归类")] == [facet]
    draft = {**_draft(), **dict.fromkeys(PERSONALITY_FACETS, "不要发布。"), facet: "有证据。"}
    identity = assemble_card(doc, draft)["identity"]
    assert identity["description"] + identity["personality"] == "有证据。"
    with pytest.raises(ValueError, match="没有提取出所选特征"):
        assemble_card(doc, {**draft, facet: ""})


def test_unselected_skills_are_classified_but_never_sent_to_the_persona_writer(monkeypatch):
    doc = _document("personality", "custom")
    doc["identity"]["design"].update(direction="", facets=["interests", "preferences"])
    calls = []

    def complete(messages, **options):
        calls.append(messages[0]["content"])
        if len(calls) == 1:
            result = {"interests": "喜欢散步", "preferences": "怕雷", "skills": "擅长滑冰"}
        else:
            result = _draft()
        return options["parser"](json.dumps(result))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    generated = algo.generate(doc, section="full", config={}, analysis_context={
        "character": {"name": "田中小雨", "description": "喜欢散步，怕雷，擅长滑冰。"},
    })
    assert len(calls) == 2 and '"skills": "仅归类' in calls[0]
    assert "滑冰" not in calls[1]
    assert generated["identity"]["description"] == "喜欢散步\n怕雷"


def test_section_rewrite_filters_unselected_evidence_without_resending_the_old_card(monkeypatch):
    doc = _document("personality", "custom")
    doc["identity"]["design"].update(direction="新设定：测绘师", facets=["speech", "values"])
    doc["coreMessages"]["first_message"] = "旧的开场"
    doc["lorebook"]["entries"] = assemble_card(doc, {**_draft(), "reactions": [
        {"title": "旧世界书", "keys": ["旧物"], "content": "旧的习惯"},
    ]})["lorebook"]["entries"]
    calls = []

    def complete(messages, **options):
        calls.append(messages[0]["content"])
        return options["parser"](json.dumps({
            **_draft(), "values": "看重承诺。", "preferences": "喜欢烤饼。", "scenario": "测绘师。",
        }))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    for section in ("identity", "greetings", "lorebook"):
        context = ({"character": {"name": "田中小雨", "description": "喜欢烤饼。"}}
                   if section == "identity" else character_context(None, doc, section, None))
        generated = algo.generate(doc, section=section, config={}, analysis_context=context)
        doc = _apply_generated_section(doc, generated, section=section)
        assert "语言风格与语气" in calls[-1] and "新设定：测绘师" in calls[-1]
        assert "旧的开场" not in calls[-1] and "旧世界书" not in calls[-1]
    assert len(calls) == 3
    assert "喜欢烤饼" in calls[0]
    assert all("喜欢烤饼" not in prompt and "看重承诺" in prompt for prompt in calls[1:])
    assert doc["identity"]["name"] == "林澄"
    assert doc["identity"]["scenario"] == "测绘师。"
    assert doc["identity"]["design"]["facets"] == ["speech", "values"]
    assert doc["coreMessages"]["message_example"].count("<START>") == 2
    assert doc["lorebook"]["entries"][0]["keys"] == ["难过"]


@pytest.mark.parametrize(("source", "description"), [("田中小雨", "田中小雨的同学"), ("光", "朋友叫她「光」。")])
def test_a_leaking_profile_is_rejected_before_writing(monkeypatch, source, description):
    from src.shared.openai_execution import OpenAICompatibleBusinessRetryableError

    calls = []

    def complete(messages, **options):
        calls.append(messages)
        return options["parser"](json.dumps({"temperament": description, "scenario": "新伙伴。"}))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    doc = _document("personality", "unbound")
    doc["origin"]["source_character"] = source
    with pytest.raises(OpenAICompatibleBusinessRetryableError, match="原作人物姓名"):
        algo.generate(doc, section="full", config={})
    assert len(calls) == 1


def test_story_without_visual_model_preserves_specific_traits_in_a_single_call(monkeypatch):
    doc = _document()
    calls = []

    def complete(messages, **options):
        calls.append(messages)
        return options["parser"](json.dumps({**_draft(), "description": "有时有些胆小"}))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    generated = algo.generate(doc, section="full", config={}, analysis_context={
        "character": {"name": "田中小雨", "personality": "怕雷声，喜欢逛二手书店"},
    })
    assert len(calls) == 1
    assert generated["identity"]["description"] == "怕雷声，喜欢逛二手书店"
    assert "事后主动补救" in generated["identity"]["personality"]


def test_locked_personality_reuses_profile_and_skips_original_pages(monkeypatch):
    doc = _document("personality", "custom")
    doc["identity"].update(description="爱喝热茶", personality="递茶代替安慰")
    doc["status"]["frozen_sections"] = ["identity"]
    context = character_context(None, doc, "full", None)
    assert context["profile"]["description"] == "爱喝热茶"
    calls = []

    def complete(messages, **options):
        calls.append(messages[0]["content"])
        payload = _draft()
        del payload["description"], payload["personality"]
        return options["parser"](json.dumps(payload))

    algo = DefaultStudioAlgorithms()
    monkeypatch.setattr(algo, "_complete", complete)
    generated = algo.generate(doc, section="full", config={}, analysis_context=context)
    assert len(calls) == 1
    assert "田中小雨" not in calls[0] and "递茶代替安慰" in calls[0]
    assert _apply_generated_section(doc, generated, section="full")["identity"] == doc["identity"]


def test_story_portable_tree_supports_tavern_and_keeps_original_ids():
    document = _document()
    draft = assemble_card(document, _draft())
    doc = _apply_generated_section(document, draft, section="full")
    entries = doc["lorebook"]["entries"]
    entries[1]["children"].append(entries.pop())
    entries[-1].update(constant=False, selective=True, secondary_keys=["翻看"])
    bundle = build_export_bundle(doc)
    standalone = bundle["worldbook"]["entries"]
    for card in (bundle["v2"], bundle["v3"]):
        data = card["data"]
        assert data["extensions"]["world"] == data["character_book"]["name"] == bundle["worldbook"]["name"]
        assert data["character_book"]["entries"][1]["extensions"]["scan_depth"] == 1
    assert standalone["1"]["scanDepth"] == 1
    assert len(standalone) == 5
    assert [v["uid"] for v in standalone.values()] == list(range(5))
    assert all(isinstance(e["id"], int) for e in bundle["v3"]["data"]["character_book"]["entries"])
    for payload in (bundle["v2"], bundle["v3"], bundle["worldbook"]):
        reloaded = import_document_payload("book", payload)
        tree = reloaded["lorebook"]["entries"]
        assert tree[1]["children"][0]["id"] == entries[1]["children"][0]["id"]
        assert tree[-1]["secondary_keys"] == ["翻看"]
        assert len(match_lorebook(tree, "票根")) == 2


def test_generated_identity_cannot_switch_card_mode_or_change_extraction_scope():
    original = create_empty_document("book", title="旧卡")
    persona = _document("personality", "custom")
    generated = {"identity": {"name": "新名字", "aliases": ["原名"], "design": {"kind": "story"}}}
    legacy = _apply_generated_section(original, generated, section="identity")
    assert "design" not in legacy["identity"]
    assert legacy["title"] == legacy["meta"]["title"] == "新名字"
    updated = _apply_generated_section(persona, generated, section="identity")
    assert updated["identity"]["design"] == persona["identity"]["design"]
    assert updated["identity"]["aliases"] == []
    assert updated["identity"]["name"] == updated["title"] == "林澄"


def test_legacy_empty_lorebook_retains_its_custom_title_without_activating_a_world():
    doc = create_empty_document("book", title="旧卡")
    doc["lorebook"]["name"] = "尚未写入的世界"
    bundle = build_export_bundle(doc)
    for card in (bundle["v2"], bundle["v3"]):
        assert "world" not in card["data"]["extensions"]
        assert import_document_payload("book", card)["lorebook"] == doc["lorebook"]


def test_tavern_reexport_preserves_literal_reaction_keys():
    doc = _document("personality", "custom")
    draft = _draft()
    draft["reactions"][0]["keys"] = ["为什么?"]
    card = _apply_generated_section(doc, assemble_card(doc, draft), section="full")
    payload = build_export_bundle(card)["v3"]
    exported = payload["data"]["character_book"]["entries"][0]
    exported["use_regex"] = True
    entries = import_document_payload("book", payload)["lorebook"]["entries"]
    assert not match_lorebook(entries, "为什么")
    assert match_lorebook(entries, "为什么?")
    del exported["extensions"]["saber"]
    assert import_document_payload("book", payload)["lorebook"]["entries"][0]["use_regex"]


def test_png_cover_is_readable_at_thumbnail_crop_and_preserves_uploaded_art(tmp_path):
    doc = _document()
    doc["title"] = doc["meta"]["title"] = doc["identity"]["name"] = "一段很长的角色名称" * 3
    bundle = build_export_bundle(doc)
    cover = write_card_png(bundle, base_image_path=None)
    with Image.open(BytesIO(cover)) as image:
        assert image.size == (768, 1152)
        assert len(image.crop((0, 384, 768, 648)).getcolors(512)) > 2
    assert read_card_png(cover)["data"]["name"] == doc["identity"]["name"]

    photo = tmp_path / "avatar.png"
    with Image.new("RGB", (72, 93), "darkgreen") as original:
        original.save(photo)
        exported = write_card_png(bundle, base_image_path=photo)
        with Image.open(BytesIO(exported)) as saved:
            assert saved.size == original.size and saved.tobytes() == original.tobytes()


def test_png_reads_tavern_text_after_pixels_and_legacy_chara_fallback():
    bundle = build_export_bundle(_document())
    png = write_card_png(bundle, base_image_path=None)
    # Move the two intact text chunks behind IDAT, keeping their CRCs.
    pos = png.index(b"tEXt") - 4
    pixels = png.index(b"IDAT") - 4
    end = png.index(b"IEND") - 4
    tavern = png[:pos] + png[pixels:end] + png[pos:pixels] + png[end:]
    assert read_card_png(tavern) == bundle["v3"]
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("ccv3", "bad")
    metadata.add_text("chara", base64.b64encode(json.dumps(bundle["v2"]).encode()).decode())
    legacy = BytesIO()
    Image.new("RGB", (1, 1)).save(legacy, format="PNG", pnginfo=metadata)
    assert read_card_png(legacy.getvalue()) == bundle["v2"]


def test_frozen_fields_survive_full_redraft_and_named_card_keeps_new_identity():
    doc = _document("personality", "custom")
    doc["status"]["frozen_sections"] = ["identity", "lorebook"]
    old = deepcopy(doc)
    rewritten = _apply_generated_section(doc, assemble_card(doc, _draft()), section="full")
    assert rewritten["identity"] == old["identity"]
    assert rewritten["lorebook"] == old["lorebook"]
    assert rewritten["coreMessages"]["first_message"] != old["coreMessages"]["first_message"]
    assert doc == old
