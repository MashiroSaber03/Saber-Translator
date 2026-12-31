"""Unit tests for open-set OCR glyph matching, Antique detection, settings, and fusion."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont, ImageOps
import pytest

from src.backend_v2.font_matching import glyph_match, profiles, ranking, rubrics
from src.backend_v2.font_matching.config import DOMAIN, OCR_ASSIST_ENGINES
from src.backend_v2.font_matching.decisions import Decision
from src.backend_v2.font_matching.pipeline import Evaluation
from src.backend_v2.settings.validation import validate_setting_payload

FONTS_DIR = Path(__file__).resolve().parents[2] / "src/backend_v2/resources/fonts"


def _render_vertical(font_path: Path, text: str, *, px: int = 44, invert: bool = False) -> Image.Image:
    font = ImageFont.truetype(str(font_path), px)
    img = Image.new("RGB", (px * 2 + 40, px * max(1, len(text)) + 60), "white")
    draw = ImageDraw.Draw(img)
    y = 24
    for ch in text:
        draw.text((40, y), ch, fill="black", font=font)
        y += px + 6
    return ImageOps.invert(img) if invert else img


def _render_antique(kanji_font_path: Path, kana_font_path: Path, text: str, *, px: int = 44) -> Image.Image:
    kf = ImageFont.truetype(str(kanji_font_path), px)
    hf = ImageFont.truetype(str(kana_font_path), px)
    img = Image.new("RGB", (px * 2 + 40, px * max(1, len(text)) + 60), "white")
    draw = ImageDraw.Draw(img)
    y = 24
    for ch in text:
        cp = ord(ch)
        f = kf if 0x4E00 <= cp <= 0x9FFF else hf
        draw.text((40, y), ch, fill="black", font=f)
        y += px + 6
    return img


def _dummy_answer(levels: int) -> dict:
    probs = {str(i): (1.0 if i == 0 else 0.0) for i in range(levels)}
    return {"type": "score", "score": 0.0, "probabilities": probs}


def _fake_catalog(font_paths: dict[str, Path]):
    ready = {}
    for fid in font_paths:
        stage_overall = {q.name: _dummy_answer(len(q.levels)) for q in rubrics.ATTRIBUTE_QUESTIONS}
        stage_detail = {q.name: _dummy_answer(len(q.levels)) for q in rubrics.DETAIL_QUESTIONS}
        ready[fid] = [stage_overall, stage_detail, stage_overall, stage_detail]
    keys = {fid: fid for fid in font_paths}

    class _Archive:
        def __init__(self):
            from src.backend_v2.font_matching.images import cache_key

            self.version = {"actual": "Valen-0.8B", "adapter": cache_key(("stub",))}

        def specimens(self, key, path, *, images=False, check=None, publish=None):
            from src.backend_v2.font_matching.images import png

            img = Image.new("RGB", (120, 120), "white")
            draw = ImageDraw.Draw(img)
            draw.rectangle((20, 40, 100, 60), fill="black")
            b64 = __import__("base64").b64encode(png(img)).decode("ascii")
            from src.backend_v2.font_matching import strokes
            empty_vals = {str(lvl): {} for lvl in strokes.SIZES}
            optic = {"native": {"scale": 40}, "values": empty_vals}
            return {
                "optics": [optic, optic, optic, optic],
                "ladders": [{"native": {}}, {"native": {}}],
                "tapers": {},
                "images": [b64, b64, b64, b64] if images else [],
            }

    return SimpleNamespace(
        archive=_Archive(),
        ready=ready,
        keys=keys,
        paths=font_paths,
        revision="rev-1",
        distinct=lambda d: dict(d),
    )


class _StubAdapter:
    provider = "valen"
    batch_size = 1
    single_question = True
    cache_identity = ("stub",)

    def __init__(self):
        self.calls = 0

    def open(self):
        return nullcontext(self)

    def score(self, views, questions, context, check):
        self.calls += 1
        answers = {q.name: _dummy_answer(len(q.levels)) for q in questions}
        return Decision("Valen-0.8B", answers, {"input_tokens": 1})


def test_select_probe_chars_splits_kanji_kana_and_deprioritizes_trivial() -> None:
    p = glyph_match.select_probe_chars("一二君は演習じゃなくて尋問だかあ!!瑞希")
    assert p["kanji"][0] == "君"
    assert "演" in p["kanji"] and "瑞" in p["kanji"]
    assert len(p["kanji"]) == 6
    assert "は" in p["kana"] and "じ" in p["kana"]
    assert "ゃ" not in p["kana"] and "ー" not in p["kana"]

    p_en = glyph_match.select_probe_chars("Hello 123 Hello!!")
    assert p_en["kanji"] == () and p_en["kana"] == ()
    assert p_en["other"] == ("H", "e", "l", "o", "1", "2", "3")


def test_font_codepoints_handles_missing_and_corrupt_files(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.ttf"
    bad.write_bytes(b"not a valid font")
    assert glyph_match.font_codepoints(bad) is None
    assert glyph_match.font_codepoints(tmp_path / "missing.ttf") == frozenset()


def test_glyph_match_synthetic_exact_invert_blank_and_antique() -> None:
    sans = FONTS_DIR / "msgothic.ttc"
    serif = FONTS_DIR / "STSONG.TTF"
    heiti = FONTS_DIR / "simhei.ttf"
    assert sans.exists() and serif.exists() and heiti.exists()

    # Check fonts actually contain needed glyphs (STSONG covers CJK kanji + kana)
    library = {"sans": sans, "serif": serif, "heiti": heiti}
    text = "演習練習問題かなた"

    # Black on white exact match
    img_sans = _render_vertical(sans, text, px=42)
    rep_sans = glyph_match.match_library_glyphs(img_sans, 42, library, ocr_text=text)
    assert rep_sans.ordered[0] == "sans"
    assert rep_sans.top1_score >= 0.72

    # White on black exact match (inverted bubble)
    img_inv = _render_vertical(serif, "演習練習問題", px=42, invert=True)
    rep_inv = glyph_match.match_library_glyphs(img_inv, 42, library, ocr_text="演習練習問題")
    assert rep_inv.ordered[0] == "serif"
    assert rep_inv.top1_score >= 0.72

    # Blank white image must never return bogus 1.0 match
    blank = Image.new("RGB", (200, 200), "white")
    rep_blank = glyph_match.match_library_glyphs(blank, 42, library, ocr_text=text)
    assert not rep_blank.ordered and rep_blank.top1_score == 0.0

    # Synthetic Japanese-Antique: Sans kanji + Serif kana (if serif has kana)
    serif_cps = glyph_match.font_codepoints(serif)
    if serif_cps and all(ord(c) in serif_cps for c in "そのことによる"):
        # Verify whether serif differs visibly enough from sans on kana & kanji
        antique_img = _render_antique(heiti, serif, "演習尋問そのことによる", px=44)
        rep_ant = glyph_match.match_library_glyphs(
            antique_img, 44, {"heiti": heiti, "serif": serif, "sans": sans}, ocr_text="演習尋問そのことによる"
        )
        assert rep_ant.ordered[0] == "heiti"
        assert rep_ant.antique_detected is True


def test_validation_and_profile_key_invariance_for_ocr_engine() -> None:
    assert validate_setting_payload(DOMAIN, {"provider": "valen"}) == {"provider": "valen"}
    for eng in OCR_ASSIST_ENGINES:
        assert validate_setting_payload(DOMAIN, {"provider": "valen", "ocrEngine": eng}) == {
            "provider": "valen",
            "ocrEngine": eng,
        }
    with pytest.raises(ValueError, match="无效的字体匹配 OCR 引擎"):
        validate_setting_payload(DOMAIN, {"provider": "valen", "ocrEngine": "unknown_ocr"})
    with pytest.raises(ValueError, match="unsupported keys"):
        validate_setting_payload(DOMAIN, {"provider": "valen", "extra": 1})

    base = {"provider": "valen", "model": "Valen-0.8B"}
    k_none = profiles.model_key({**base, "ocrEngine": "none", "ocrLanguage": "japanese"})
    k_vl = profiles.model_key({**base, "ocrEngine": "paddleocr_vl", "ocrLanguage": "english"})
    assert k_none == k_vl


def test_pipeline_three_tiers_and_backward_compat(monkeypatch) -> None:
    fonts = {"f1": FONTS_DIR / "msgothic.ttc", "f2": FONTS_DIR / "STSONG.TTF"}
    catalog = _fake_catalog(fonts)
    img = _render_vertical(fonts["f1"], "演習練習問題", px=40)

    # ocr_engine="none" runs pure Valen path without invoking glyph_match
    adapter_none = _StubAdapter()
    monkeypatch.setattr(
        glyph_match, "read_reference_text", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call OCR"))
    )
    res_none = Evaluation(adapter_none, catalog, lambda: None, lambda *a, **kw: None, {}).match(img)
    assert res_none["method"] == "dual" and adapter_none.calls > 0

    # Tier 1: glyph_direct skips Valen completely
    adapter_direct = _StubAdapter()
    ev_direct = {}
    monkeypatch.setattr(glyph_match, "read_reference_text", lambda *a, **kw: "演習練習問題")
    monkeypatch.setattr(
        glyph_match,
        "match_library_glyphs",
        lambda *a, **kw: glyph_match.GlyphMatchReport(
            scores={"f1": 0.86, "f2": 0.55},
            ordered=["f1", "f2"],
            top1_score=0.86,
            top2_score=0.55,
            matched_chars=6,
            matched_kanji=6,
            antique_detected=False,
            evaluated_fonts=2,
            details={"f1": {"combined": 0.86}},
            probe={"kanji": ["演"], "kana": [], "other": []},
            elapsed_seconds=0.1,
        ),
    )
    res_direct = Evaluation(
        adapter_direct, catalog, lambda: None, lambda *a, **kw: None, ev_direct, ocr_engine="paddleocr_vl"
    ).match(img)
    assert res_direct["fontId"] == "f1"
    assert adapter_direct.calls == 0
    assert ev_direct["glyphMatch"]["mode"] == "glyph_direct"

    # Tier 2: glyph_hybrid invokes Valen and fuses scores
    adapter_hybrid = _StubAdapter()
    ev_hybrid = {}
    monkeypatch.setattr(
        glyph_match,
        "match_library_glyphs",
        lambda *a, **kw: glyph_match.GlyphMatchReport(
            scores={"f1": 0.64, "f2": 0.58},
            ordered=["f1", "f2"],
            top1_score=0.64,
            top2_score=0.58,
            matched_chars=4,
            matched_kanji=2,
            antique_detected=False,
            evaluated_fonts=2,
            details={"f1": {"combined": 0.64}},
            probe={"kanji": ["演"], "kana": [], "other": []},
            elapsed_seconds=0.1,
        ),
    )
    res_hybrid = Evaluation(
        adapter_hybrid, catalog, lambda: None, lambda *a, **kw: None, ev_hybrid, ocr_engine="paddleocr_vl"
    ).match(img)
    assert adapter_hybrid.calls > 0
    assert ev_hybrid["glyphMatch"]["mode"] == "glyph_hybrid"
    assert res_hybrid["fontId"] in {"f1", "f2"}

    # Tier 3: valen_fallback when OCR returns empty
    adapter_fb = _StubAdapter()
    ev_fb = {}
    monkeypatch.setattr(glyph_match, "read_reference_text", lambda *a, **kw: "")
    monkeypatch.setattr(
        glyph_match,
        "match_library_glyphs",
        lambda *a, **kw: glyph_match._empty_report({"kanji": [], "kana": [], "other": []}, "", 0.0),
    )
    res_fb = Evaluation(
        adapter_fb, catalog, lambda: None, lambda *a, **kw: None, ev_fb, ocr_engine="paddleocr_vl"
    ).match(img)
    assert adapter_fb.calls > 0
    assert ev_fb["glyphMatch"]["mode"] == "valen_fallback"
    assert res_fb["method"] == "dual"


def test_finalize_hybrid_protects_strong_glyph_and_allows_missing_glyph_when_weak() -> None:
    keys = ["g1", "missing"]
    same = {"g1": 0.2, "missing": 0.2}
    whole_g1_bad = {"g1": {"score": 0.5, "probabilities": {"2": 0.1}}, "missing": {"score": 1.6, "probabilities": {"2": 0.7}}}
    matched_g1_bad = {"g1": {"score": 1.2, "probabilities": {"3": 0.1, "4": 0.0}}, "missing": {"score": 3.4, "probabilities": {"3": 0.4, "4": 0.5}}}
    # High glyph confidence protects g1
    assert ranking.finalize_hybrid((keys, same, same, 0.5), whole_g1_bad, matched_g1_bad, {"g1": 0.74}, 0.74)[0] == "g1"
    # Weak glyph confidence lets strongly preferred missing-glyph font win
    assert ranking.finalize_hybrid((keys, same, same, 0.5), whole_g1_bad, matched_g1_bad, {"g1": 0.53}, 0.53)[0] == "missing"


def test_font_height_ratio_and_scale_calibration_recovers_wrong_est_height(tmp_path: Path) -> None:
    sans = FONTS_DIR / "msgothic.ttc"
    serif = FONTS_DIR / "STSONG.TTF"
    heiti = FONTS_DIR / "simhei.ttf"
    hr = glyph_match.font_height_ratio(sans)
    assert 0.50 < hr < 1.15
    bad = tmp_path / "corrupt.ttf"
    bad.write_bytes(b"not a valid font")
    assert glyph_match.font_height_ratio(bad) == glyph_match._DEFAULT_HEIGHT_RATIO
    assert glyph_match.font_height_ratio(tmp_path / "missing.ttf") == glyph_match._DEFAULT_HEIGHT_RATIO

    text = "演習練習問題かなた"
    img = _render_vertical(sans, text, px=44)
    library = {"sans": sans, "serif": serif, "heiti": heiti}
    for wrong_est in (92.0, 20.0):
        rep = glyph_match.match_library_glyphs(img, wrong_est, library, ocr_text=text)
        assert rep.ordered[0] == "sans"
        assert rep.top1_score >= 0.70


def test_antique_pareto_gap_rejects_single_font_and_detects_mixed() -> None:
    sans = FONTS_DIR / "msgothic.ttc"
    serif = FONTS_DIR / "STSONG.TTF"
    heiti = FONTS_DIR / "simhei.ttf"
    text = "演習尋問そのことによる"
    library = {"heiti": heiti, "serif": serif, "sans": sans}

    rep_single = glyph_match.match_library_glyphs(_render_vertical(sans, text, px=44), 44, library, ocr_text=text)
    assert rep_single.ordered[0] == "sans"
    assert rep_single.antique_detected is False

    rep_serif = glyph_match.match_library_glyphs(_render_vertical(serif, text, px=44), 44, library, ocr_text=text)
    assert rep_serif.ordered[0] == "serif"
    assert rep_serif.antique_detected is False

    serif_cps = glyph_match.font_codepoints(serif)
    if serif_cps and all(ord(c) in serif_cps for c in "そのことによる"):
        antique_img = _render_antique(heiti, serif, text, px=44)
        rep_ant = glyph_match.match_library_glyphs(antique_img, 44, library, ocr_text=text)
        assert rep_ant.ordered[0] == "heiti"
        assert rep_ant.antique_detected is True


def test_job_spec_routes_online_provider_with_local_ocr_to_local_step() -> None:
    from src.backend_v2.font_matching.jobs import FontMatching, LOCAL_STEP, ONLINE_STEP

    def _catalog_for(config: dict):
        return SimpleNamespace(archive=SimpleNamespace(config=config, key="arch-1"), revision="rev-1")

    spec_online_none = FontMatching._spec(
        _catalog_for({"provider": "jev", "model": "jev-1.14.0", "ocrEngine": "none", "credentialVersionId": "cred-1"}),
        "match",
        reference="asset-1",
    )
    assert spec_online_none.items[0].step_kinds == (ONLINE_STEP,)

    spec_online_ocr = FontMatching._spec(
        _catalog_for(
            {"provider": "jev", "model": "jev-1.14.0", "ocrEngine": "paddleocr_vl", "credentialVersionId": "cred-1"}
        ),
        "match",
        reference="asset-1",
    )
    assert spec_online_ocr.items[0].step_kinds == (LOCAL_STEP,)

    spec_online_profiles = FontMatching._spec(
        _catalog_for(
            {"provider": "jev", "model": "jev-1.14.0", "ocrEngine": "paddleocr_vl", "credentialVersionId": "cred-1"}
        ),
        "profiles",
        targets={"f1": "k1"},
        generation="g1",
        previousGeneration=None,
    )
    assert spec_online_profiles.items[0].step_kinds == (ONLINE_STEP,)

    spec_valen = FontMatching._spec(
        _catalog_for({"provider": "valen", "model": "Valen-0.8B", "ocrEngine": "none"}),
        "match",
        reference="asset-1",
    )
    assert spec_valen.items[0].step_kinds == (LOCAL_STEP,)


def _render_halo_dark_bg(font_path: Path, text: str, *, px: int = 44) -> Image.Image:
    """Synthetic dark-halftone + thick white outline + black text matching manga emphasis boxes."""
    font = ImageFont.truetype(str(font_path), px)
    width = px * 2 + 60
    height = px * max(1, len(text)) + 80
    img = Image.new("RGB", (width, height), (52, 52, 52))
    draw = ImageDraw.Draw(img)
    # Subtle halftone speckle on dark background
    for y in range(0, height, 6):
        for x in range(0, width, 6):
            draw.point((x, y), fill=(92, 92, 92))
    y = 32
    for ch in text:
        draw.text((50, y), ch, fill=(0, 0, 0), stroke_width=6, stroke_fill=(255, 255, 255), font=font)
        y += px + 10
    return img


def test_halo_dark_ink_recovers_outlined_black_text_without_affecting_inverted() -> None:
    sans = FONTS_DIR / "msgothic.ttc"
    serif = FONTS_DIR / "STSONG.TTF"
    heiti = FONTS_DIR / "simhei.ttf"
    library = {"sans": sans, "serif": serif, "heiti": heiti}
    text = "演習練習問題"

    halo_img = _render_halo_dark_bg(serif, text, px=44)
    rep_halo = glyph_match.match_library_glyphs(halo_img, 44, library, ocr_text=text)
    assert rep_halo.halo_extracted is True
    assert rep_halo.ordered[0] == "serif"
    assert rep_halo.top1_score >= 0.72

    inv_img = _render_vertical(serif, text, px=44, invert=True)
    rep_inv = glyph_match.match_library_glyphs(inv_img, 44, library, ocr_text=text)
    assert rep_inv.halo_extracted is False
    assert rep_inv.ordered[0] == "serif"
    assert rep_inv.top1_score >= 0.72


def test_coverage_discount_penalizes_partial_glyph_match() -> None:
    sans = FONTS_DIR / "msgothic.ttc"
    serif = FONTS_DIR / "STSONG.TTF"
    heiti = FONTS_DIR / "simhei.ttf"
    # Use a sample with Kanji + Kana where simhei covers Kanji well; STSONG/msgothic cover all chars.
    text = "演習練習問題そのこと"
    img = _render_vertical(sans, text, px=42)
    ref = glyph_match._prepare_signal(glyph_match.strokes._paper(img), 42)
    assert ref is not None
    cps_full = glyph_match.font_codepoints(sans)
    hr = glyph_match.font_height_ratio(sans)
    st = sans.stat()
    _, full_res = glyph_match._evaluate_font(
        "full", sans, (st.st_size, st.st_mtime_ns), ref, ("演", "習"), ("そ", "の", "こ", "と"), (), (1.0,), cps_full, hr, 6
    )
    # Same font restricted to only 2 kanji codepoints should get coverage discount on combined, NOT on kanji!
    cps_partial = frozenset({ord("演"), ord("習")})
    _, part_res = glyph_match._evaluate_font(
        "part", sans, (st.st_size, st.st_mtime_ns), ref, ("演", "習"), ("そ", "の", "こ", "と"), (), (1.0,), cps_partial, hr, 6
    )
    assert part_res["combined"] < full_res["combined"]
    assert part_res["kanji"] == full_res["kanji"]
    assert part_res["kana"] is None


def test_preferred_font_ids_validation_and_profile_key_invariance() -> None:
    builtin_id = "00000000-0000-0000-0000-000000000010"
    validated = validate_setting_payload(
        DOMAIN,
        {"provider": "valen", "preferredFontIds": [builtin_id, " font-a ", builtin_id, "font-b"]},
    )
    assert validated["preferredFontIds"] == [builtin_id, "font-a", "font-b"]
    assert validate_setting_payload(DOMAIN, {"provider": "valen", "preferredFontIds": []})["preferredFontIds"] == []

    with pytest.raises(ValueError, match="首选主力字族设置格式无效"):
        validate_setting_payload(DOMAIN, {"provider": "valen", "preferredFontIds": [f"f{i}" for i in range(9)]})
    with pytest.raises(ValueError, match="首选主力字族设置格式无效"):
        validate_setting_payload(DOMAIN, {"provider": "valen", "preferredFontIds": ["   "]})
    with pytest.raises(ValueError, match="首选主力字族设置格式无效"):
        validate_setting_payload(DOMAIN, {"provider": "valen", "preferredFontIds": "not-a-list"})

    base = {"provider": "valen", "model": "Valen-0.8B"}
    assert profiles.model_key({**base, "preferredFontIds": []}) == profiles.model_key(
        {**base, "preferredFontIds": [builtin_id]}
    )


def _make_profile_entry(
    *,
    weight: float,
    body: float,
    serif: float = 0.4,
    roundness: float = 0.9,
    handwriting: float = 0.5,
    decoration: float = 0.4,
    contrast: float = 1.0,
    mod: float = 0.1,
    var: float = 0.2,
    straight: float = 0.53,
    axial: float = 0.60,
    cap: float = 0.78,
    phys_wt: float = 0.10,
) -> dict:
    def _ans(val: float, levels: int = 5) -> dict:
        lo = max(0, min(levels - 1, int(val)))
        hi = min(levels - 1, lo + 1)
        frac = max(0.0, min(1.0, val - lo))
        probs = {str(i): 0.0 for i in range(levels)}
        if lo == hi:
            probs[str(lo)] = 1.0
        else:
            probs[str(lo)] = 1.0 - frac
            probs[str(hi)] = frac
        return {"type": "score", "score": round(val, 4), "probabilities": probs}

    overall = {
        "weight": _ans(weight),
        "contrast": _ans(contrast),
        "serif": _ans(serif),
        "roundness": _ans(roundness),
        "handwriting": _ans(handwriting),
        "roughness": _ans(0.5),
        "width": _ans(2.0),
        "slant": _ans(0.0),
        "decoration": _ans(decoration),
    }
    detail = {
        "body": _ans(body),
        "pressure": _ans(contrast),
        "caps": _ans(1.55),
        "serifs": _ans(0.2 if serif < 1.0 else 0.45),
        "gesture": _ans(0.9 if handwriting < 1.0 else 1.5),
        "structure": _ans(1.0),
        "texture": _ans(0.5),
    }
    return {
        "answers": [overall, detail, overall, detail],
        "ladders": [
            {
                "native": {
                    "modulation": mod,
                    "variation": var,
                    "straight": straight,
                    "axial": axial,
                    "flatStops": cap,
                    "weight": phys_wt,
                }
            },
            {"native": {}},
        ],
        "optics": [{"native": {"square": cap}}],
    }


def test_snap_to_preferred_families_preserves_weight_and_guards_styles() -> None:
    library = {
        "other_gothic_med": _make_profile_entry(weight=1.9, body=2.7, phys_wt=0.10),
        "other_gothic_heavy": _make_profile_entry(weight=2.2, body=3.2, phys_wt=0.16),
        "pref_gothic_med": _make_profile_entry(weight=1.85, body=2.65, phys_wt=0.095),
        "pref_gothic_heavy": _make_profile_entry(weight=2.18, body=3.18, phys_wt=0.165),
        "other_serif_heavy": _make_profile_entry(
            weight=2.15, body=2.98, serif=1.1, contrast=1.65, mod=1.65, var=1.75, straight=0.44, axial=0.50, cap=0.72, phys_wt=0.14
        ),
        "pref_serif_med": _make_profile_entry(
            weight=1.81, body=2.35, serif=1.2, contrast=1.75, mod=1.30, var=1.40, straight=0.47, axial=0.53, cap=0.66, phys_wt=0.08
        ),
        "pref_serif_heavy": _make_profile_entry(
            weight=2.16, body=2.94, serif=1.05, contrast=1.60, mod=1.70, var=1.80, straight=0.43, axial=0.50, cap=0.78, phys_wt=0.14
        ),
        "rounded_font": _make_profile_entry(weight=1.88, body=2.68, roundness=1.25, cap=0.04, phys_wt=0.10),
        "display_font": _make_profile_entry(
            weight=2.16, body=3.12, handwriting=1.35, decoration=0.85, mod=0.45, var=1.01, axial=0.42, cap=0.97, phys_wt=0.15
        ),
    }
    family_groups = [
        ("PrefGothic", ["pref_gothic_med", "pref_gothic_heavy"]),
        ("PrefSerif", ["pref_serif_med", "pref_serif_heavy"]),
    ]
    all_family_map = {
        **{fid: [fid] for fid in library},
        "pref_gothic_med": ["pref_gothic_med", "pref_gothic_heavy"],
        "pref_gothic_heavy": ["pref_gothic_med", "pref_gothic_heavy"],
        "pref_serif_med": ["pref_serif_med", "pref_serif_heavy"],
        "pref_serif_heavy": ["pref_serif_med", "pref_serif_heavy"],
    }

    # Gothic Medium snaps to pref_gothic_med and returns 5 deduplicated items
    ord_med, info_med = ranking.snap_to_preferred_families(
        ["other_gothic_med", "other_gothic_heavy", "rounded_font", "display_font", "other_serif_heavy", "pref_gothic_med"],
        library,
        family_groups,
        all_family_map,
        glyph_scores={"other_gothic_med": 0.80, "pref_gothic_med": 0.76, "pref_gothic_heavy": 0.62},
        top1_glyph_score=0.80,
        limit=5,
    )
    assert info_med is not None and info_med["applied"] is True and info_med["family"] == "PrefGothic"
    assert ord_med[0] == "pref_gothic_med"
    assert len(ord_med) == 5 and len(set(ord_med)) == 5
    assert "other_gothic_med" in ord_med[1:]

    # Gothic Heavy preserves Heavy weight
    ord_heavy, info_heavy = ranking.snap_to_preferred_families(
        ["other_gothic_heavy", "other_gothic_med", "rounded_font", "display_font", "other_serif_heavy"],
        library,
        family_groups,
        all_family_map,
        glyph_scores={"other_gothic_heavy": 0.84, "pref_gothic_heavy": 0.79, "pref_gothic_med": 0.65},
        top1_glyph_score=0.84,
        limit=5,
    )
    assert info_heavy is not None and info_heavy["applied"] is True and ord_heavy[0] == "pref_gothic_heavy"

    # Serif Heavy snaps to pref_serif_heavy
    ord_serif, info_serif = ranking.snap_to_preferred_families(
        ["other_serif_heavy", "pref_serif_med", "other_gothic_med", "rounded_font", "display_font"],
        library,
        family_groups,
        all_family_map,
        limit=5,
    )
    assert info_serif is not None and info_serif["applied"] is True and info_serif["family"] == "PrefSerif"
    assert ord_serif[0] == "pref_serif_heavy"

    # Rounded font is blocked by cap guard (0.04 vs 0.78)
    ord_rnd, info_rnd = ranking.snap_to_preferred_families(
        ["rounded_font", "other_gothic_med", "other_gothic_heavy", "display_font", "other_serif_heavy"],
        library,
        family_groups,
        all_family_map,
        limit=5,
    )
    assert info_rnd is not None and info_rnd["applied"] is False and ord_rnd[0] == "rounded_font"

    # Display font is blocked by style guards
    ord_disp, info_disp = ranking.snap_to_preferred_families(
        ["display_font", "other_gothic_med", "other_gothic_heavy", "rounded_font", "other_serif_heavy"],
        library,
        family_groups,
        all_family_map,
        limit=5,
    )
    assert info_disp is not None and info_disp["applied"] is False and ord_disp[0] == "display_font"

    # Excessive glyph score gap blocks snapping
    ord_gap, info_gap = ranking.snap_to_preferred_families(
        ["other_gothic_med", "other_gothic_heavy", "rounded_font", "display_font", "other_serif_heavy"],
        library,
        family_groups,
        all_family_map,
        glyph_scores={"other_gothic_med": 0.90, "pref_gothic_med": 0.70, "pref_gothic_heavy": 0.65},
        top1_glyph_score=0.90,
        limit=5,
    )
    assert info_gap is not None and info_gap["applied"] is False and ord_gap[0] == "other_gothic_med"


def test_pipeline_returns_up_to_five_candidates_and_describe_exposes_ocr_engine(monkeypatch) -> None:
    from src.backend_v2.font_matching.jobs import FontMatching

    fonts = {
        f"f{i}": FONTS_DIR / ("msgothic.ttc" if i % 2 == 0 else "STSONG.TTF")
        for i in range(6)
    }
    catalog = _fake_catalog(fonts)
    img = _render_vertical(fonts["f0"], "演習練習問題", px=40)
    monkeypatch.setattr(glyph_match, "read_reference_text", lambda *a, **kw: "演習練習問題")
    monkeypatch.setattr(
        glyph_match,
        "match_library_glyphs",
        lambda *a, **kw: glyph_match.GlyphMatchReport(
            scores={f"f{i}": 0.90 - i * 0.02 for i in range(6)},
            ordered=[f"f{i}" for i in range(6)],
            top1_score=0.90,
            top2_score=0.88,
            matched_chars=6,
            matched_kanji=6,
            antique_detected=False,
            evaluated_fonts=6,
            details={f"f{i}": {"combined": 0.90 - i * 0.02} for i in range(6)},
            probe={"kanji": ["演"], "kana": [], "other": []},
            elapsed_seconds=0.1,
            halo_extracted=True,
        ),
    )
    ev = {}
    res = Evaluation(
        _StubAdapter(), catalog, lambda: None, lambda *a, **kw: None, ev, ocr_engine="paddleocr_vl"
    ).match(img)
    assert len(res["candidateIds"]) == 5
    assert res["candidateIds"] == ["f0", "f1", "f2", "f3", "f4"]
    assert ev["glyphMatch"]["haloExtracted"] is True

    # Verify describe() includes ocrEngine without touching DB
    svc = object.__new__(FontMatching)
    svc.configuration = lambda: {
        "provider": "valen",
        "model": "Valen-0.8B",
        "ocrEngine": "paddleocr_vl",
        "ocrLanguage": "japanese",
        "preferredFontIds": [],
    }
    svc.catalog = lambda cfg: SimpleNamespace(archive=None, status=lambda: {"ready": 6})
    from contextlib import contextmanager
    @contextmanager
    def _fake_conn():
        yield None
    svc.engine = SimpleNamespace(connect=_fake_conn)
    import src.backend_v2.font_matching.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "_active", lambda *a, **kw: None)
    described = svc.describe()
    assert described["ocrEngine"] == "paddleocr_vl"


def test_preview_resolves_cjk_punctuation_equivalents_on_official_fonts() -> None:
    from src.backend_v2.font_matching.images import preview

    cn_fonts = [
        FONTS_DIR / "[toolbox]黑体-简繁-Medium(v2.4).ttf",
        FONTS_DIR / "汉仪旗黑 65S.TTF",
        FONTS_DIR / "STSONG.TTF",
    ]
    samples = ("哲学・时代", "审讯啊‼⁉", "明月•星空", "不会吧〜――")
    for path in cn_fonts:
        assert path.exists(), f"missing official font: {path}"
        for text in samples:
            rendered, missing = preview(path, text)
            assert rendered and missing == "", f"{path.name} failed on {text!r}: missing={missing!r}"

    # Unmapped codepoint and genuinely absent Simplified Hanzi must still be reported.
    rendered_bad, missing_bad = preview(cn_fonts[0], "正文\U0010ffff")
    assert rendered_bad is None and missing_bad == "\U0010ffff"

    jp_font = FONTS_DIR / "msgothic.ttc"
    assert jp_font.exists()
    rendered_jp, missing_jp = preview(jp_font, "哲学・时代")
    assert rendered_jp is None and "时" in missing_jp


def test_snap_refined_guards_for_official_fonts_and_kana_gap(monkeypatch) -> None:
    library = {
        "pref_gothic_med": _make_profile_entry(weight=1.90, body=2.65, mod=0.11, var=0.21, axial=0.60, cap=0.78, phys_wt=0.09),
        "pref_gothic_heavy": _make_profile_entry(weight=2.18, body=3.15, mod=0.12, var=0.27, axial=0.60, cap=0.94, phys_wt=0.16),
        "pref_serif_med": _make_profile_entry(
            weight=1.81, body=2.35, serif=1.53, contrast=1.70, mod=1.24, var=1.34, straight=0.48, axial=0.54, cap=0.80, phys_wt=0.09
        ),
        "pref_serif_heavy": _make_profile_entry(
            weight=2.16, body=2.94, serif=1.10, contrast=1.60, mod=1.70, var=1.80, straight=0.43, axial=0.50, cap=0.82, phys_wt=0.14
        ),
        "pref_rounded_med": _make_profile_entry(weight=1.88, body=2.68, roundness=1.15, mod=0.05, var=0.15, axial=0.56, cap=0.03, phys_wt=0.09),
        "serif_semibold_other": _make_profile_entry(
            weight=1.83, body=2.39, serif=1.13, contrast=1.68, mod=1.18, var=1.26, straight=0.49, axial=0.54, cap=0.59, phys_wt=0.09
        ),
        "thin_songti": _make_profile_entry(
            weight=1.78, body=2.32, serif=1.13, contrast=1.66, mod=0.90, var=1.05, straight=0.50, axial=0.56, cap=0.25, phys_wt=0.05
        ),
        "thin_sans": _make_profile_entry(weight=1.88, body=2.62, mod=0.33, var=0.36, axial=0.59, cap=0.355, phys_wt=0.06),
        "thin_rounded": _make_profile_entry(weight=1.88, body=2.62, roundness=1.05, mod=0.05, var=0.15, axial=0.58, cap=0.00, phys_wt=0.05),
        "true_rounded": _make_profile_entry(weight=1.89, body=2.69, roundness=1.12, mod=0.06, var=0.16, axial=0.57, cap=0.04, phys_wt=0.09),
        "pop_display": _make_profile_entry(weight=1.88, body=2.66, roundness=1.10, mod=0.08, var=0.16, axial=0.56, cap=0.34, phys_wt=0.09),
        "amber_display": _make_profile_entry(weight=1.90, body=2.68, roundness=1.10, mod=0.10, var=0.18, axial=0.56, cap=0.135, phys_wt=0.12),
        "high_var_display": _make_profile_entry(weight=2.18, body=3.15, mod=0.20, var=0.56, axial=0.58, cap=0.92, phys_wt=0.18),
        "high_ax_display": _make_profile_entry(weight=2.16, body=3.12, mod=0.16, var=0.31, axial=0.69, cap=0.86, phys_wt=0.15),
    }
    all_family_map = {
        **{fid: [fid] for fid in library},
        "pref_gothic_med": ["pref_gothic_med", "pref_gothic_heavy"],
        "pref_gothic_heavy": ["pref_gothic_med", "pref_gothic_heavy"],
        "pref_serif_med": ["pref_serif_med", "pref_serif_heavy"],
        "pref_serif_heavy": ["pref_serif_med", "pref_serif_heavy"],
    }

    gothic_only = [("PrefGothic", ["pref_gothic_med", "pref_gothic_heavy"])]
    serif_only = [("PrefSerif", ["pref_serif_med", "pref_serif_heavy"])]
    rounded_only = [("PrefRounded", ["pref_rounded_med"])]

    # both_serif (d_serif=0.40) and thin single-file Songti (wt=0.05, cap=0.25) snap to PrefSerif.
    _, info = ranking.snap_to_preferred_families(["serif_semibold_other"], library, serif_only, all_family_map)
    assert info is not None and info["applied"] is True and info["snappedFontId"] == "pref_serif_med"

    _, info = ranking.snap_to_preferred_families(["thin_songti"], library, serif_only, all_family_map)
    assert info is not None and info["applied"] is True and info["snappedFontId"] == "pref_serif_med"

    # Thin single-file Sans snaps to PrefGothic; thin Rounded (cap=0.00) does not.
    _, info = ranking.snap_to_preferred_families(["thin_sans"], library, gothic_only, all_family_map)
    assert info is not None and info["applied"] is True and info["snappedFontId"] == "pref_gothic_med"

    _, info = ranking.snap_to_preferred_families(["thin_rounded"], library, gothic_only, all_family_map)
    assert info is not None and info["applied"] is False

    # Rounded preferred family accepts true Rounded and blocks POP/amber display fonts.
    _, info = ranking.snap_to_preferred_families(["true_rounded"], library, rounded_only, all_family_map)
    assert info is not None and info["applied"] is True and info["snappedFontId"] == "pref_rounded_med"

    for blocked in ("pop_display", "amber_display"):
        _, info = ranking.snap_to_preferred_families([blocked], library, rounded_only, all_family_map)
        assert info is not None and info["applied"] is False, f"{blocked} should not snap to PrefRounded"

    # Display sans with high var or high axial is rejected by PrefGothic.
    for blocked in ("high_var_display", "high_ax_display"):
        _, info = ranking.snap_to_preferred_families([blocked], library, gothic_only, all_family_map)
        assert info is not None and info["applied"] is False, f"{blocked} should not snap to PrefGothic"

    # Pipeline passes max_glyph_gap=0.22 when matched_kanji <= 3 and 0.12 when matched_kanji >= 4.
    fonts = {"f0": FONTS_DIR / "msgothic.ttc", "f1": FONTS_DIR / "STSONG.TTF"}
    catalog = _fake_catalog(fonts)
    img = _render_vertical(fonts["f0"], "演習練習問題", px=40)
    monkeypatch.setattr(glyph_match, "read_reference_text", lambda *a, **kw: "演習練習問題")
    recorded_gaps: list[float] = []
    monkeypatch.setattr(
        ranking,
        "snap_to_preferred_families",
        lambda ordered, *a, **kw: (recorded_gaps.append(kw.get("max_glyph_gap", 0.12)) or (list(ordered[:5]), None)),
    )
    for matched_kanji in (2, 4):
        monkeypatch.setattr(
            glyph_match,
            "match_library_glyphs",
            lambda *a, _mk=matched_kanji, **kw: glyph_match.GlyphMatchReport(
                scores={"f0": 0.90, "f1": 0.78},
                ordered=["f0", "f1"],
                top1_score=0.90,
                top2_score=0.78,
                matched_chars=6,
                matched_kanji=_mk,
                antique_detected=False,
                evaluated_fonts=2,
                details={"f0": {"combined": 0.90}, "f1": {"combined": 0.78}},
                probe={"kanji": ["演"], "kana": [], "other": []},
                elapsed_seconds=0.1,
            ),
        )
        ev = Evaluation(
            _StubAdapter(),
            catalog,
            lambda: None,
            lambda *a, **kw: None,
            {},
            ocr_engine="paddleocr_vl",
            preferred_font_ids=("f1",),
        )
        ev.match(img)
    assert recorded_gaps == [0.22, 0.12]
