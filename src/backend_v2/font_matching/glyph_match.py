"""Open-set same-glyph template matching with local OCR and Kanji/Kana dual-track scoring."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable, Collection, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.backend_v2.font_matching import strokes

logger = logging.getLogger("FontMatchingGlyph")

TARGET_GLYPH_H = 32.0
REF_PAD = 8
MAX_REF_SIDE = 420.0
CAL_SCALES = (0.58, 0.70, 1.00, 1.35, 1.62)
COARSE_SCALES = (1.00,)
FINE_SCALES = (0.88, 0.94, 1.00, 1.06, 1.12)
FINE_SHORTLIST_PER_TRACK = 22
MIN_LOCAL_INK = 0.04
MIN_TEMPLATE_INK = 0.04
MAX_TEMPLATE_INK = 0.92
MIN_TEMPLATE_SIDE = 5

_DILATE_KERNEL = np.ones((3, 3), np.uint8)
_DEFAULT_HEIGHT_RATIO = 0.88

_TRIVIAL_KANJI = frozenset("一二三丨十人八入七九丁力口")
_IGNORED_KANA = frozenset("ぁぃぅぇぉゃゅょっァィゥェォャュョッー・")

_THREAD_LOCAL = threading.local()


@dataclass(frozen=True, slots=True)
class GlyphMatchReport:
    scores: dict[str, float]
    ordered: list[str]
    top1_score: float
    top2_score: float
    matched_chars: int
    matched_kanji: int
    antique_detected: bool
    evaluated_fonts: int
    details: dict[str, dict]
    probe: dict[str, list[str]]
    elapsed_seconds: float
    ocr_text: str = ""
    halo_extracted: bool = False


def read_reference_text(image: Image.Image, engine: str, *, language: str = "japanese") -> str:
    """Read text from the reference crop via Saber's existing local OCR singletons."""
    if not engine or engine == "none":
        return ""
    rgb = image.convert("RGB")
    box = [(0, 0, rgb.width, rgb.height)]
    try:
        if engine == "paddleocr_vl":
            import torch
            from src.interfaces.paddleocr_vl_interface import get_paddleocr_vl_handler

            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            handler = get_paddleocr_vl_handler()
            if not handler.initialize(device):
                return ""
            results = handler.recognize_text(rgb, box, language)
            return (results[0] if results else "") or ""
        if engine == "manga_ocr":
            from src.interfaces.manga_ocr_interface import recognize_japanese_text

            return recognize_japanese_text(rgb) or ""
        if engine in {"48px_ocr", "paddle_ocr"}:
            from src.core.ocr import recognize_ocr_results_in_bubbles

            results = recognize_ocr_results_in_bubbles(rgb, box, ocr_engine=engine)
            return (results[0].text if results else "") or ""
        return ""
    except Exception as exc:
        logger.warning("字体匹配本地 OCR (%s) 读取失败，已回退纯视觉匹配: %s", engine, exc)
        return ""


def _is_kanji(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def _is_kana(ch: str, cp: int) -> bool:
    if ch in _IGNORED_KANA:
        return False
    return (0x3041 <= cp <= 0x3096) or (0x30A1 <= cp <= 0x30FA)


def _is_other_glyph(ch: str, cp: int) -> bool:
    return (
        ch.isascii() and ch.isalnum()
        or (0xAC00 <= cp <= 0xD7AF)
        or (0x0400 <= cp <= 0x04FF)
        or (0x0370 <= cp <= 0x03FF)
    )


def select_probe_chars(text: str) -> dict[str, tuple[str, ...]]:
    """Select deduplicated Kanji, Kana, and fallback alphanumeric/other probe glyphs."""
    seen: set[str] = set()
    rich_kanji: list[str] = []
    simple_kanji: list[str] = []
    kana: list[str] = []
    other: list[str] = []

    for ch in text or "":
        if ch.isspace() or ch in seen:
            continue
        cp = ord(ch)
        if cp < 0x21 or (0xFE00 <= cp <= 0xFE0F):
            continue
        seen.add(ch)
        if _is_kanji(cp):
            if ch in _TRIVIAL_KANJI:
                simple_kanji.append(ch)
            else:
                rich_kanji.append(ch)
        elif _is_kana(ch, cp):
            kana.append(ch)
        elif _is_other_glyph(ch, cp):
            other.append(ch)

    kanji = tuple((rich_kanji + simple_kanji)[:6])
    kana_sel = tuple(kana[:6])
    other_sel = tuple(other[:8])
    return {"kanji": kanji, "kana": kana_sel, "other": other_sel}


@lru_cache(maxsize=512)
def _font_codepoints_cached(path_str: str, size: int, mtime_ns: int) -> frozenset[int] | None:
    del size, mtime_ns
    from fontTools.ttLib import TTFont

    font = None
    try:
        font = TTFont(path_str, lazy=True, fontNumber=0)
        cmap = font.getBestCmap() or {}
        return frozenset(cmap.keys())
    except Exception:
        return None
    finally:
        if font is not None:
            try:
                font.close()
            except Exception:
                pass


def font_codepoints(path: Path) -> frozenset[int] | None:
    """Return supported Unicode codepoints for ``path``, or ``None`` if cmap inspection fails."""
    try:
        stat = path.stat()
    except OSError:
        return frozenset()
    return _font_codepoints_cached(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=512)
def _font_family_name_cached(path_str: str, size: int, mtime_ns: int) -> str | None:
    del size, mtime_ns
    from fontTools.ttLib import TTFont

    font = None
    try:
        font = TTFont(path_str, lazy=True, fontNumber=0)
        if "name" not in font:
            return None
        name_table = font["name"]
        for name_id in (16, 1):
            for spec in ((3, 1, 0x0804), (3, 1, 0x0409), (3, 1)):
                rec = name_table.getName(name_id, *spec)
                if rec is not None:
                    try:
                        text = rec.toUnicode().strip()
                    except Exception:
                        continue
                    if text:
                        return text
            for rec in name_table.names:
                if rec.nameID != name_id:
                    continue
                try:
                    text = rec.toUnicode().strip()
                except Exception:
                    continue
                if text:
                    return text
        return None
    except Exception:
        return None
    finally:
        if font is not None:
            try:
                font.close()
            except Exception:
                pass


def font_family_name(path: Path) -> str | None:
    """Return TrueType typographic family name (or font family name) for ``path``."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return _font_family_name_cached(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=512)
def _font_height_ratio_cached(path_str: str, size: int, mtime_ns: int) -> float:
    del size, mtime_ns
    try:
        font = ImageFont.truetype(path_str, 64)
    except Exception:
        return _DEFAULT_HEIGHT_RATIO
    hs: list[float] = []
    for ch in ("国", "永", "明", "日", "あ"):
        canvas = Image.new("L", (140, 140), 0)
        ImageDraw.Draw(canvas).text((30, 30), ch, fill=255, font=font)
        bb = canvas.getbbox()
        if bb and (bb[3] - bb[1]) > 14:
            hs.append((bb[3] - bb[1]) / 64.0)
    if not hs:
        for ch in ("H", "M", "0"):
            canvas = Image.new("L", (140, 140), 0)
            ImageDraw.Draw(canvas).text((30, 30), ch, fill=255, font=font)
            bb = canvas.getbbox()
            if bb and (bb[3] - bb[1]) > 10:
                hs.append((bb[3] - bb[1]) / 64.0)
    if not hs:
        return _DEFAULT_HEIGHT_RATIO
    return float(min(1.15, max(0.50, float(np.median(hs)))))


def font_height_ratio(path: Path) -> float:
    """Return median rendered glyph-height / em ratio for ``path``."""
    try:
        stat = path.stat()
    except OSError:
        return _DEFAULT_HEIGHT_RATIO
    return _font_height_ratio_cached(str(path), stat.st_size, stat.st_mtime_ns)


def _thread_font(path_str: str, size: int, mtime_ns: int, px: int) -> ImageFont.FreeTypeFont:
    cache = getattr(_THREAD_LOCAL, "fonts", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.fonts = cache
    key = (path_str, size, mtime_ns, px)
    font = cache.get(key)
    if font is None:
        if len(cache) >= 512:
            cache.clear()
        font = ImageFont.truetype(path_str, px)
        cache[key] = font
    return font


def _prepare_signal(sig: np.ndarray, est_height: float) -> dict | None:
    """Build normalized ink signal, Sobel gradients, and integral image from foreground ink."""
    if sig.size < 64 or int(np.count_nonzero(sig > 25)) < 20:
        return None
    h, w = sig.shape
    raw_est = max(14.0, float(est_height or TARGET_GLYPH_H))
    eff_est = min(raw_est, max(14.0, float(min(h, w)) * 1.15))
    scale = min(3.0, max(0.30, TARGET_GLYPH_H / eff_est))
    if max(h, w) * scale > MAX_REF_SIDE:
        scale = MAX_REF_SIDE / float(max(h, w))
    nw = max(12, int(round(w * scale)))
    nh = max(12, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(sig, (nw, nh), interpolation=interp)
    ref_f = resized.astype(np.float32) / 255.0
    ref_f = np.pad(ref_f, REF_PAD, mode="constant", constant_values=0.0)
    ref_gx = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3)
    ref_gy = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3)
    ref_int = cv2.integral(ref_f)
    return {
        "ref_f": ref_f,
        "ref_gx": ref_gx,
        "ref_gy": ref_gy,
        "ref_int": ref_int,
        "h": ref_f.shape[0],
        "w": ref_f.shape[1],
        "scale": scale,
    }


def _extract_halo_dark_ink(image: Image.Image) -> np.ndarray | None:
    """Extract dark glyph ink enclosed inside bright white outlines on dark backgrounds."""
    rgb = image.convert("RGB")
    if max(rgb.size) > 1800:
        rgb.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    if gray.size < 64:
        return None
    ring = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if float(np.median(ring)) >= 140.0:
        return None
    halo = (gray >= 195).astype(np.uint8)
    if float(halo.mean()) < 0.03:
        return None
    ff = np.pad(halo, 1, mode="constant", constant_values=0)
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 2)
    inside_halo = ff[1:-1, 1:-1] != 2
    dark_in_halo = inside_halo & (gray < 120)
    dark_count = int(dark_in_halo.sum())
    if dark_count < 40 or float(dark_count) / max(1, int(inside_halo.sum())) < 0.08:
        return None
    ink = np.where(inside_halo, np.clip(255 - gray.astype(np.int16), 0, 255), 0).astype(np.uint8)
    _, mask = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = mask.shape
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask)
    area = boxes[:, 4]
    keep = area >= max(2, min(h, w) // 100)
    keep[0] = False
    if keep.any():
        mask = (keep[labels] * 255).astype(np.uint8)
        ink = cv2.bitwise_and(ink, cv2.dilate(mask, _DILATE_KERNEL))
    x0, y0, width, height = cv2.boundingRect(mask)
    cropped = ink[y0 : y0 + height, x0 : x0 + width] if width and height else ink
    if cropped.size < 64 or int(np.count_nonzero(cropped > 25)) < 20:
        return None
    return cropped


def prepare_reference(image: Image.Image, est_height: float) -> dict | None:
    """Build normalized ink signal, Sobel gradients, and integral image for template matching."""
    return _prepare_signal(strokes._paper(image), est_height)


def _render_glyph_template(font: ImageFont.FreeTypeFont, ch: str, px: int, max_h: int, max_w: int):
    side = max(24, px * 2)
    canvas = Image.new("L", (side, side), 0)
    draw = ImageDraw.Draw(canvas)
    try:
        draw.text((side // 4, side // 4), ch, fill=255, font=font)
    except Exception:
        return None
    bbox = canvas.getbbox()
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    margin = 2
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(side, x1 + margin)
    y1 = min(side, y1 + margin)
    arr = np.asarray(canvas.crop((x0, y0, x1, y1)), dtype=np.float32) / 255.0
    th, tw = arr.shape
    if min(th, tw) < MIN_TEMPLATE_SIDE or th >= max_h - 1 or tw >= max_w - 1:
        return None
    t_mean = float(arr.mean())
    if t_mean < MIN_TEMPLATE_INK or t_mean > MAX_TEMPLATE_INK:
        return None
    if float(arr.std()) < 1e-3:
        return None
    t_gx = cv2.Sobel(arr, cv2.CV_32F, 1, 0, ksize=3)
    t_gy = cv2.Sobel(arr, cv2.CV_32F, 0, 1, ksize=3)
    if float(t_gx.std()) < 1e-4 and float(t_gy.std()) < 1e-4:
        return None
    return arr, t_gx, t_gy, t_mean


def _score_char(
    ref: dict,
    font: ImageFont.FreeTypeFont,
    ch: str,
    px: int,
    *,
    use_masked_ink: bool = True,
) -> float | None:
    rendered = _render_glyph_template(font, ch, px, ref["h"], ref["w"])
    if rendered is None:
        return None
    t_f, t_gx, t_gy, t_mean = rendered
    th, tw = t_f.shape
    ref_int = ref["ref_int"]
    local_mean = (
        ref_int[th:, tw:] - ref_int[:-th, tw:] - ref_int[th:, :-tw] + ref_int[:-th, :-tw]
    ) / float(th * tw)
    valid = local_mean > MIN_LOCAL_INK
    if not valid.any():
        return None
    pix = cv2.matchTemplate(ref["ref_f"], t_f, cv2.TM_CCOEFF_NORMED)
    gx = cv2.matchTemplate(ref["ref_gx"], t_gx, cv2.TM_CCOEFF_NORMED)
    gy = cv2.matchTemplate(ref["ref_gy"], t_gy, cv2.TM_CCOEFF_NORMED)
    box_pen = np.minimum(1.0, np.abs(local_mean - t_mean) / np.maximum(0.10, local_mean))
    if not use_masked_ink:
        smap = 0.45 * pix + 0.275 * gx + 0.275 * gy - 0.20 * box_pen
        smap = np.where(valid & np.isfinite(smap), smap, -1.0)
        best = float(smap.max())
        return best if best > -0.99 else None
    search_map = 0.45 * pix + 0.275 * gx + 0.275 * gy - 0.12 * box_pen
    search_map = np.where(valid & np.isfinite(search_map), search_map, -1.0)
    idx = int(np.argmax(search_map))
    if search_map.ravel()[idx] <= -0.99:
        return None
    y, x = divmod(idx, search_map.shape[1])
    patch = ref["ref_f"][y : y + th, x : x + tw]
    dil = cv2.dilate((t_f > 0.15).astype(np.uint8), _DILATE_KERNEL) > 0
    if dil.any():
        m_ref = float(patch[dil].mean())
        m_t = float(t_f[dil].mean())
        ink_pen = min(1.0, abs(m_ref - m_t) / max(0.10, m_ref))
    else:
        ink_pen = float(box_pen[y, x])
    score = 0.45 * float(pix[y, x]) + 0.275 * float(gx[y, x]) + 0.275 * float(gy[y, x]) - 0.30 * ink_pen
    return score if math.isfinite(score) and score > -0.99 else None


def _calibrate_reference_scale(
    ref: dict,
    rebuild_ref: Callable[[float], dict | None],
    eligible: list[tuple[str, Path, tuple[int, int], frozenset[int] | None, float]],
    probe_chars: tuple[str, ...],
    check: Callable[[], None] | None,
) -> tuple[dict, float]:
    if not probe_chars or not eligible:
        return ref, 0.0
    std = [
        item
        for item in eligible
        if 0.84 <= item[4] <= 0.96 and (item[3] is None or all(ord(c) in item[3] for c in probe_chars))
    ]
    if not std:
        std = eligible
    std = sorted(std, key=lambda item: item[0])
    step = max(1, len(std) // 4)
    anchors = std[::step][:4]
    scores_by_sc: dict[float, float] = {}
    for sc in CAL_SCALES:
        if check:
            check()
        per_font: list[float] = []
        for _, path, sig, _, h_ratio in anchors:
            px = max(14, int(round(TARGET_GLYPH_H / h_ratio * sc)))
            try:
                font = _thread_font(str(path), sig[0], sig[1], px)
            except Exception:
                continue
            vals = [v for c in probe_chars if (v := _score_char(ref, font, c, px, use_masked_ink=False)) is not None]
            if vals:
                per_font.append(sum(vals) / len(vals))
        if per_font:
            scores_by_sc[sc] = max(per_font)
    if not scores_by_sc:
        return ref, 0.0
    best_sc = max(scores_by_sc, key=scores_by_sc.get)
    best_val = scores_by_sc[best_sc]
    val_1 = scores_by_sc.get(1.00, 0.0)
    if best_sc != 1.00 and val_1 < 0.52 and best_val >= 0.45 and best_val >= val_1 + 0.08:
        new_est = max(16.0, (TARGET_GLYPH_H * best_sc) / max(1e-4, ref["scale"]))
        ref2 = rebuild_ref(new_est)
        if ref2 is not None:
            return ref2, best_val
    return ref, best_val


def _trimmed_upper_mean(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) < 3:
        return sum(values) / len(values)
    keep = max(2, math.ceil(0.75 * len(values)))
    return sum(sorted(values, reverse=True)[:keep]) / keep


def _evaluate_font(
    fid: str,
    path: Path,
    stat_sig: tuple[int, int],
    ref: dict,
    kanji_chars: tuple[str, ...],
    kana_chars: tuple[str, ...],
    other_chars: tuple[str, ...],
    scales: tuple[float, ...],
    codepoints: frozenset[int] | None,
    h_ratio: float,
    expected_probe: int,
) -> tuple[str, dict] | None:
    path_str = str(path)
    size, mtime_ns = stat_sig
    sup_k = tuple(c for c in kanji_chars if codepoints is None or ord(c) in codepoints)
    sup_h = tuple(c for c in kana_chars if codepoints is None or ord(c) in codepoints)
    sup_o = tuple(c for c in other_chars if codepoints is None or ord(c) in codepoints)
    if len(sup_k) + len(sup_h) + len(sup_o) < 2:
        return None

    best: dict | None = None
    best_kanji: float | None = None
    best_kanji_count = 0
    best_kana: float | None = None
    best_kana_count = 0
    for s in scales:
        px = max(14, int(round(TARGET_GLYPH_H / h_ratio * s)))
        try:
            font = _thread_font(path_str, size, mtime_ns, px)
        except Exception:
            return None
        k_vals = [v for c in sup_k if (v := _score_char(ref, font, c, px)) is not None]
        h_vals = [v for c in sup_h if (v := _score_char(ref, font, c, px)) is not None]
        o_vals = [v for c in sup_o if (v := _score_char(ref, font, c, px)) is not None]
        if k_vals:
            kv = _trimmed_upper_mean(k_vals)
            if kv is not None and (best_kanji is None or kv > best_kanji):
                best_kanji = kv
                best_kanji_count = len(k_vals)
        if h_vals:
            hv = _trimmed_upper_mean(h_vals)
            if hv is not None and (best_kana is None or hv > best_kana):
                best_kana = hv
                best_kana_count = len(h_vals)
        all_vals = k_vals + h_vals + o_vals
        if len(all_vals) < 2:
            continue
        raw_combined = _trimmed_upper_mean(all_vals)
        if raw_combined is None:
            continue
        cov = min(1.0, len(all_vals) / max(1, expected_probe))
        combined = raw_combined * (0.88 + 0.12 * cov)
        if best is None or combined > best["combined"]:
            best = {
                "combined": round(combined, 5),
                "scale": s,
                "matched": len(all_vals),
            }
    if best is None:
        return None
    best["kanji"] = round(best_kanji, 5) if best_kanji is not None else None
    best["kana"] = round(best_kana, 5) if best_kana is not None else None
    best["matchedKanji"] = best_kanji_count
    best["matchedKana"] = best_kana_count
    return fid, best


def _run_pass(
    items: list[tuple[str, Path, tuple[int, int], frozenset[int] | None, float]],
    ref: dict,
    kanji_chars: tuple[str, ...],
    kana_chars: tuple[str, ...],
    other_chars: tuple[str, ...],
    scales: tuple[float, ...],
    workers: int,
    expected_probe: int,
    check: Callable[[], None] | None,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    if not items:
        return results
    chunk_size = max(8, workers * 3)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(items), chunk_size):
            if check:
                check()
            batch = items[start : start + chunk_size]
            futures = [
                pool.submit(
                    _evaluate_font,
                    fid,
                    path,
                    sig,
                    ref,
                    kanji_chars,
                    kana_chars,
                    other_chars,
                    scales,
                    cps,
                    h_ratio,
                    expected_probe,
                )
                for fid, path, sig, cps, h_ratio in batch
            ]
            for fut in futures:
                out = fut.result()
                if out is not None:
                    results[out[0]] = out[1]
    return results


def _empty_report(probe: dict, ocr_text: str, started: float) -> GlyphMatchReport:
    return GlyphMatchReport(
        scores={},
        ordered=[],
        top1_score=0.0,
        top2_score=0.0,
        matched_chars=0,
        matched_kanji=0,
        antique_detected=False,
        evaluated_fonts=0,
        details={},
        probe={k: list(v) for k, v in probe.items()},
        elapsed_seconds=round(time.monotonic() - started, 3),
        ocr_text=ocr_text,
    )


def match_library_glyphs(
    image: Image.Image,
    est_height: float,
    library_paths: Mapping[str, Path],
    *,
    ocr_text: str,
    always_fine_ids: Collection[str] = (),
    check: Callable[[], None] | None = None,
) -> GlyphMatchReport:
    """Two-pass coarse-to-fine open-set glyph matching across ``library_paths``."""
    started = time.monotonic()
    probe = select_probe_chars(ocr_text)
    kanji_all, kana_all = probe["kanji"], probe["kana"]
    other_all = probe["other"] if len(kanji_all) + len(kana_all) < 3 else ()
    if len(kanji_all) + len(kana_all) + len(other_all) < 2:
        return _empty_report(probe, ocr_text, started)

    orig_sig = strokes._paper(image)
    ref = _prepare_signal(orig_sig, est_height)
    if ref is None:
        return _empty_report(probe, ocr_text, started)

    eligible: list[tuple[str, Path, tuple[int, int], frozenset[int] | None, float]] = []
    all_probe = kanji_all + kana_all + other_all
    for fid, path in library_paths.items():
        if check and len(eligible) % 32 == 0:
            check()
        try:
            st = path.stat()
        except OSError:
            continue
        cps = _font_codepoints_cached(str(path), st.st_size, st.st_mtime_ns)
        if cps is not None:
            supported = sum(1 for c in all_probe if ord(c) in cps)
            if supported < 2:
                continue
        h_ratio = _font_height_ratio_cached(str(path), st.st_size, st.st_mtime_ns)
        eligible.append((fid, path, (st.st_size, st.st_mtime_ns), cps, h_ratio))

    if not eligible:
        return _empty_report(probe, ocr_text, started)

    cal_chars = (kanji_all[:2] + kana_all[:2] + other_all[:2])[:3]
    ref, orig_anchor_best = _calibrate_reference_scale(
        ref,
        lambda new_est: _prepare_signal(orig_sig, new_est),
        eligible,
        cal_chars,
        check,
    )
    halo_extracted = False
    halo_ink = _extract_halo_dark_ink(image)
    if halo_ink is not None:
        halo_est, _ = strokes._line_height(strokes._mask(halo_ink))
        ref_halo = _prepare_signal(halo_ink, halo_est)
        if ref_halo is not None:
            ref_halo, halo_anchor_best = _calibrate_reference_scale(
                ref_halo,
                lambda new_est: _prepare_signal(halo_ink, new_est),
                eligible,
                cal_chars,
                check,
            )
            if halo_anchor_best >= 0.42 and halo_anchor_best > orig_anchor_best + 0.06:
                ref = ref_halo
                halo_extracted = True

    workers = min(8, max(2, os.cpu_count() or 4))
    coarse_k = kanji_all[:3]
    coarse_h = kana_all[:3]
    coarse_o = other_all[:5]
    coarse_expected = min(6, len(coarse_k) + len(coarse_h) + len(coarse_o))
    fine_expected = min(6, len(kanji_all) + len(kana_all) + len(other_all))
    coarse = _run_pass(
        eligible, ref, coarse_k, coarse_h, coarse_o, COARSE_SCALES, workers, coarse_expected, check
    )
    if not coarse:
        return _empty_report(probe, ocr_text, started)

    # Select union of top fonts per track so Japanese-Antique Kanji leaders survive Pass 1.
    top_combined = sorted(coarse, key=lambda k: coarse[k]["combined"], reverse=True)[:FINE_SHORTLIST_PER_TRACK]
    top_kanji = sorted(
        (k for k, v in coarse.items() if v["kanji"] is not None),
        key=lambda k: coarse[k]["kanji"],
        reverse=True,
    )[:FINE_SHORTLIST_PER_TRACK]
    top_kana = sorted(
        (k for k, v in coarse.items() if v["kana"] is not None),
        key=lambda k: coarse[k]["kana"],
        reverse=True,
    )[:FINE_SHORTLIST_PER_TRACK]
    eligible_ids = {item[0] for item in eligible}
    shortlist_ids = (
        set(top_combined)
        | set(top_kanji)
        | set(top_kana)
        | (set(always_fine_ids) & eligible_ids)
    )
    fine_items = [item for item in eligible if item[0] in shortlist_ids]
    fine = _run_pass(
        fine_items, ref, kanji_all, kana_all, other_all, FINE_SCALES, workers, fine_expected, check
    )
    if not fine:
        fine = coarse

    # Dual-track Kanji vs Kana Japanese-Antique detection.
    antique_detected = False
    if len(kanji_all) >= 2 and len(kana_all) >= 3:
        both = [
            fid
            for fid, info in fine.items()
            if info["kanji"] is not None
            and info["kana"] is not None
            and info["matchedKanji"] >= 2
            and info["matchedKana"] >= 2
        ]
        if len(both) >= 2:
            best_k_fid = max(both, key=lambda fid: fine[fid]["kanji"])
            best_h_fid = max(both, key=lambda fid: fine[fid]["kana"])
            best_k = fine[best_k_fid]["kanji"]
            best_h = fine[best_h_fid]["kana"]
            kana_drop = best_h - fine[best_k_fid]["kana"]
            kanji_drop = best_k - fine[best_h_fid]["kanji"]
            best_single_avg = max(0.5 * (fine[fid]["kanji"] + fine[fid]["kana"]) for fid in both)
            pareto_gap = 0.5 * (best_k + best_h) - best_single_avg
            antique_detected = (
                best_k >= 0.56
                and best_h >= 0.56
                and kana_drop >= 0.07
                and kanji_drop >= 0.07
                and pareto_gap >= 0.04
            )

    if antique_detected:
        eligible_rank = [fid for fid, info in fine.items() if info["matchedKanji"] >= 2]
        if not eligible_rank:
            eligible_rank = [fid for fid, info in fine.items() if info["matchedKanji"] >= 1]
        scores = {
            fid: round(0.94 * fine[fid]["kanji"] + 0.06 * fine[fid]["combined"], 5)
            for fid in eligible_rank
        }
    else:
        scores = {fid: info["combined"] for fid, info in fine.items()}

    ordered = sorted(scores, key=scores.get, reverse=True)
    top1_id = ordered[0] if ordered else None
    top1_score = scores[top1_id] if top1_id else 0.0
    top2_score = scores[ordered[1]] if len(ordered) >= 2 else 0.0
    matched_chars = fine[top1_id]["matched"] if top1_id else 0
    matched_kanji = fine[top1_id]["matchedKanji"] if top1_id else 0

    return GlyphMatchReport(
        scores=scores,
        ordered=ordered,
        top1_score=round(top1_score, 5),
        top2_score=round(top2_score, 5),
        matched_chars=matched_chars,
        matched_kanji=matched_kanji,
        antique_detected=antique_detected,
        evaluated_fonts=len(coarse),
        details=fine,
        probe={k: list(v) for k, v in probe.items()},
        elapsed_seconds=round(time.monotonic() - started, 3),
        ocr_text=ocr_text,
        halo_extracted=halo_extracted,
    )
