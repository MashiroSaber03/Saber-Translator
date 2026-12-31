"""Ordered style distributions and measured pen distances rank different scripts on the same scale."""

import hashlib
import math
from bisect import bisect_left, bisect_right, insort
from itertools import accumulate, groupby
from statistics import median

import numpy as np

from src.backend_v2.font_matching.strokes import PEN_SIZES, SIZES

BASE_WEIGHTS = dict(
    weight=3.0,
    contrast=1.8,
    serif=1.45,
    roundness=1.35,
    handwriting=2.2,
    roughness=0.55,
    width=0.3,
    slant=0.2,
    decoration=0.8,
)

DETAIL_WEIGHTS = dict(body=3.0, pressure=1.9, caps=1.65, serifs=1.5, gesture=2.25, structure=1.0, texture=0.6)


def _transport(a, b):
    # Normalized earth-mover distance between two ordered five-level distributions.
    u = list(accumulate(a["probabilities"][str(i)] for i in range(4)))
    v = list(accumulate(b["probabilities"][str(i)] for i in range(4)))
    return sum(abs(i - j) for i, j in zip(u, v)) * 0.25


def _attributes(a, b, weights):
    return sum(w * _transport(a[k], b[k]) for k, w in weights.items()) / sum(weights.values())


def _scores_into_loss(costs, floor):
    """Use both rank and actual margin. Small numerical noise gets little weight."""
    keys = sorted(costs, key=costs.get)
    start = costs[keys[0]]
    anchor = costs[keys[round(0.75 * (len(keys) - 1))]]
    span = max(floor, anchor - start)
    fraction = min(1.0, (anchor - start) / floor)
    tied = {}
    for i, k in enumerate(keys):
        tied.setdefault(costs[k], i)
    return {
        k: 0.72 * min(1.7, (v - start) / span) + 0.28 * fraction * tied[v] / max(1, len(keys) - 1)
        for k, v in costs.items()
    }


def _pen_cost(a, b):
    if not a or not b:
        return None
    # Soft ranges, not hard rejection. A different script can change the
    # balance of horizontal, vertical and curving strokes considerably.
    weight = abs(math.log(a["weight"] / b["weight"])) / 0.23
    variation = abs(a["variation"] - b["variation"]) / 0.33
    direction = abs(a["modulation"] - b["modulation"]) / 0.40
    regularity = (
        abs(a["straight"] - b["straight"]) / 0.125 + abs(a["edgeContinuity"] - b["edgeContinuity"]) / 0.105
    ) * 0.5
    mechanical = max(0.0, abs(a["axial"] - b["axial"]) - 0.12) / 0.18
    parts = [(3.2, weight), (1.4, variation), (0.95, direction), (1.35, regularity), (0.55, mechanical)]
    if a["flatStops"] is not None and b["flatStops"] is not None:
        # Rounded caps and straight cuts cannot be distinguished reliably
        # on an original stroke only two pixels across.
        px = min(r["weight"] * r["scale"] for r in [a, b])
        parts.append((1.65 * max(0.0, min(1.0, (px - 2.6) / 1.7)), abs(a["flatStops"] - b["flatStops"]) / 0.38))
    return sum(w * min(3.0, d) for w, d in parts) / sum(w for w, d in parts)


def margin_loss(cost, best):
    # Small variations in optical measures are normal across writing systems.
    # Avoid a sharp veto. Penalize large conflicts more than small variations.
    delta = max(0.0, cost - best)
    return 0.46 * delta + 1.55 * max(0.0, delta - 0.18)


def agreement(costs, pen):
    # Kendall's signed pair agreement, ties give no vote. Physical and
    # model costs are oriented in the same direction. A singleton cannot
    # reveal a stable pattern.
    if len(costs) < 6:
        return 1.0
    ranks = []
    total = 0
    for _, items in groupby(sorted(costs, key=costs.get), key=costs.get):
        values = [pen[k] for k in items]
        for x in values:
            total += bisect_left(ranks, x) - (len(ranks) - bisect_right(ranks, x))
        for x in values:
            insort(ranks, x)
    return total / (len(costs) * (len(costs) - 1) * 0.5)


TRAITS = {
    "width": (0.20, 2.0),
    "thin": (0.26, 0.68),
    "broad": (0.22, 0.85),
    "vertical": (0.23, 1.18),
    "horizontal": (0.25, 1.02),
    "variable": (0.29, 0.68),
    "contrast": (0.36, 0.72),
    "monoline": (0.24, 0.56),
    "irregular": (0.29, 0.58),
    "parallel": (0.14, 0.72),
    "steady": (0.20, 0.56),
    "square": (0.34, 1.84),
    "smooth": (0.102, 0.63),
    "straight": (0.118, 0.72),
    "sharp": (0.13, 0.42),
    "axial": (0.19, 0.33),
}


def desc(v):
    return np.array([np.nan if v.get(k) is None else v[k] for k in TRAITS], float)


def mix(a, b, d):
    return {k: (1 - d) * a[k] + d * b[k] for k in a}


def pen_distance(ref, ladder):
    d = _pen_cost(ref, ladder.get("native"))
    if d is None or ref["scale"] >= 40:
        return d
    size = min(PEN_SIZES, key=lambda x: abs(x - ref["scale"]))
    scaled = _pen_cost(ref, ladder.get(str(size)))
    return d if scaled is None else 0.25 * d + 0.75 * scaled


def fill_missing(d):
    ok = [v for v in d.values() if v is not None and math.isfinite(v)]
    mid = median(ok) if ok else 0.0
    return {k: (v if v is not None and math.isfinite(v) else mid) for k, v in d.items()}


def robust_distance(features, library, ids):
    if not features:
        return dict.fromkeys(ids, 0.0)
    level = str(min(SIZES, key=lambda x: abs(x - features["scale"])))
    a = np.array([[desc(t["values"][level]) for t in library[k]["optics"]] for k in ids])
    # Per-feature neutral imputation. Ignore a feature missing across the library.
    present = np.isfinite(a).any(axis=(0, 1))
    for i in range(len(TRAITS)):
        column = a[:, :, i]
        column[~np.isfinite(column)] = np.nanmedian(column) if present[i] else 0.0
    mu = np.median(a, axis=1)
    limits, w = np.array(list(TRAITS.values())).T
    noise = np.clip((a - mu[:, None, :]) / limits, -1.5, 1.5)
    sigma = np.median(np.abs(noise), axis=1)
    x = desc(features)
    w[~np.isfinite(x) | ~present] = 0.0
    w[list(TRAITS).index("square")] *= max(0.0, min(1.0, (features["typical"] - 1.9) / 2.3))
    if not w.sum():
        return dict.fromkeys(ids, 0.0)
    z = np.minimum(3.0, np.abs(np.nan_to_num(x - mu)) / limits)
    robust = (w * (0.8 * z + 0.2 * np.maximum(0.0, z - sigma))).sum(axis=1) / w.sum()
    return dict(zip(ids, robust.tolist()))


def shortlist(ref, base, detail, library):
    """Inputs are already validated. Library contains only eligible, ready fonts."""
    if not library:
        raise ValueError("当前没有已建档的可用字体，请先建立字体风格档案")
    ids = sorted(library, key=lambda k: hashlib.sha256(ref["anchor"] + k.encode()).digest())
    level = str(min(SIZES, key=lambda x: abs(x - ref["height"])))
    tapers = fill_missing({k: library[k]["tapers"].get(level) for k in ids})
    span = max(0.12, np.quantile(list(tapers.values()), 0.95) - np.quantile(list(tapers.values()), 0.05))
    profiles = []
    for offset in (0, 2):
        raw_global, raw_detail = {}, {}
        for k in ids:
            f = library[k]["answers"]
            raw_global[k] = _attributes(base, f[offset], BASE_WEIGHTS)
            vals = [w * _transport(detail[t], f[offset + 1][t]) for t, w in DETAIL_WEIGHTS.items()]
            weights = list(DETAIL_WEIGHTS.values())
            if ref["taper"] is not None:
                vals.append(0.7 * min(1.0, abs(ref["taper"] - tapers[k]) / span))
                weights.append(0.7)
            raw_detail[k] = sum(vals) / sum(weights)
        g = _scores_into_loss(raw_global, 0.15)
        h = _scores_into_loss(raw_detail, 0.15)
        profiles.append({k: 0.34 * g[k] + 0.66 * h[k] for k in ids})
    A = mix(profiles[0], profiles[1], 0.5)
    raw = ref["pen"]
    Q = raw.get("quality", 0.0) * (0.25 if ref["unsafe"] else 1.0)
    s, t = [fill_missing({k: pen_distance(raw, library[k]["ladders"][i]) for k in ids}) for i in (0, 1)]
    P = {k: 0.33 * s[k] + 0.47 * t[k] + 0.20 * min(s[k], t[k]) for k in ids}
    gain = 1.0
    if ref["unsafe"] or raw.get("scale", 0.0) < 40:
        P = mix(P, robust_distance(ref["visual"], library, ids), 0.60)
        agree = min(1.0, max(0.0, 1.6 * agreement(*profiles)))
        trust = min(1.0, max(0.0, 1.7 * agreement(A, P)))
        gain = 1.0 - Q * (1.0 - (0.10 + 0.55 * trust) * (0.45 + 0.55 * agree))
    floor = min(P.values())
    cost = {k: gain * A[k] + Q * margin_loss(P[k], floor) for k in ids}
    return sorted(ids, key=cost.get)[:5], A, P, Q


def finalize(selection, whole, matched):
    keys, A, P, Q = selection
    if not keys or set(keys) != set(whole) or set(keys) != set(matched):
        raise ValueError("两次复核的候选不一致，请重新匹配")
    low = min(P[k] for k in keys)

    def loss(k):
        h, m = whole[k], matched[k]
        H = 0.70 * (h["score"] / 2) + 0.30 * h["probabilities"]["2"]
        M = 0.60 * (m["score"] / 4) + 0.40 * (m["probabilities"]["3"] + m["probabilities"]["4"])
        V = 0.5 * (H + M)
        return Q * margin_loss(P[k], low) + (0.10 + 0.28 * (1 - Q)) * A[k] - (0.55 + 0.40 * (1 - Q)) * V

    return sorted(keys, key=loss)


def _shortlist_costs(ref, base, detail, library):
    ids = sorted(library, key=lambda k: hashlib.sha256(ref["anchor"] + k.encode()).digest())
    level = str(min(SIZES, key=lambda x: abs(x - ref["height"])))
    tapers = fill_missing({k: library[k]["tapers"].get(level) for k in ids})
    span = max(0.12, np.quantile(list(tapers.values()), 0.95) - np.quantile(list(tapers.values()), 0.05))
    profiles = []
    for offset in (0, 2):
        raw_global, raw_detail = {}, {}
        for k in ids:
            f = library[k]["answers"]
            raw_global[k] = _attributes(base, f[offset], BASE_WEIGHTS)
            vals = [w * _transport(detail[t], f[offset + 1][t]) for t, w in DETAIL_WEIGHTS.items()]
            weights = list(DETAIL_WEIGHTS.values())
            if ref["taper"] is not None:
                vals.append(0.7 * min(1.0, abs(ref["taper"] - tapers[k]) / span))
                weights.append(0.7)
            raw_detail[k] = sum(vals) / sum(weights)
        g = _scores_into_loss(raw_global, 0.15)
        h = _scores_into_loss(raw_detail, 0.15)
        profiles.append({k: 0.34 * g[k] + 0.66 * h[k] for k in ids})
    A = mix(profiles[0], profiles[1], 0.5)
    raw = ref["pen"]
    Q = raw.get("quality", 0.0) * (0.25 if ref["unsafe"] else 1.0)
    s, t = [fill_missing({k: pen_distance(raw, library[k]["ladders"][i]) for k in ids}) for i in (0, 1)]
    P = {k: 0.33 * s[k] + 0.47 * t[k] + 0.20 * min(s[k], t[k]) for k in ids}
    gain = 1.0
    if ref["unsafe"] or raw.get("scale", 0.0) < 40:
        P = mix(P, robust_distance(ref["visual"], library, ids), 0.60)
        agree = min(1.0, max(0.0, 1.6 * agreement(*profiles)))
        trust = min(1.0, max(0.0, 1.7 * agreement(A, P)))
        gain = 1.0 - Q * (1.0 - (0.10 + 0.55 * trust) * (0.45 + 0.55 * agree))
    # Cross-script curved kana must not crush Valen weight below 0.55.
    gain = max(0.55, gain)
    floor = min(P.values())
    cost = {k: gain * A[k] + Q * margin_loss(P[k], floor) for k in ids}
    return ids, cost, A, P, Q


def shortlist_hybrid(ref, base, detail, library, glyph_scores):
    """Cross-script-safe shortlist fusing top glyph candidates with Valen picks."""
    if not library:
        raise ValueError("当前没有已建档的可用字体，请先建立字体风格档案")
    ids, cost, A, P, Q = _shortlist_costs(ref, base, detail, library)
    valen_order = sorted(ids, key=cost.get)
    chosen = []
    seen = set()
    if glyph_scores:
        glyph_order = sorted(
            (k for k in glyph_scores if k in library),
            key=glyph_scores.get,
            reverse=True,
        )
        for fid in glyph_order[:3]:
            if fid not in seen:
                chosen.append(fid)
                seen.add(fid)
    for fid in valen_order:
        if len(chosen) >= 5:
            break
        if fid not in seen:
            chosen.append(fid)
            seen.add(fid)
    return chosen, A, P, Q


def finalize_hybrid(selection, whole, matched, glyph_scores, top1_score):
    """Blend Valen visual review with open-set glyph matching without letting ViT override strong hits."""
    keys, A, P, Q = selection
    if not keys or set(keys) != set(whole) or set(keys) != set(matched):
        raise ValueError("两次复核的候选不一致，请重新匹配")
    low = min(P[k] for k in keys)
    if not glyph_scores:
        return finalize(selection, whole, matched)
    g_max = max(glyph_scores.values())
    g_min = min(glyph_scores.values())
    g_low = min(g_min, g_max - 0.20)
    g_span = max(0.20, g_max - g_low)
    missing_norm = 0.25 if top1_score >= 0.65 else 0.55
    w_g = min(0.75, max(0.30, (top1_score - 0.45) * 1.8))

    def loss(k):
        h, m = whole[k], matched[k]
        H = 0.70 * (h["score"] / 2) + 0.30 * h["probabilities"]["2"]
        M = 0.60 * (m["score"] / 4) + 0.40 * (m["probabilities"]["3"] + m["probabilities"]["4"])
        V = 0.5 * (H + M)
        g_norm = (glyph_scores[k] - g_low) / g_span if k in glyph_scores else missing_norm
        base_loss = Q * margin_loss(P[k], low) + (0.10 + 0.28 * (1 - Q)) * A[k] - (0.55 + 0.40 * (1 - Q)) * V
        return (1.0 - w_g) * base_loss - w_g * g_norm

    return sorted(keys, key=loss)


def _valen_weight(answers):
    return 0.25 * (
        answers[0]["weight"]["score"]
        + answers[2]["weight"]["score"]
        + answers[1]["body"]["score"]
        + answers[3]["body"]["score"]
    )


def _native_phys(entry):
    ladders = entry.get("ladders") or ()
    l0 = (ladders[0].get("native") if ladders and isinstance(ladders[0], dict) else None) or {}
    optics = entry.get("optics") or ()
    o0 = (optics[0].get("native") if optics and isinstance(optics[0], dict) else None) or {}
    return {
        "mod": l0.get("modulation"),
        "var": l0.get("variation"),
        "str": l0.get("straight"),
        "ax": l0.get("axial"),
        "fs": l0.get("flatStops"),
        "sq": o0.get("square"),
        "wt": l0.get("weight"),
    }


def _cap_value(phys):
    vals = [v for v in (phys.get("fs"), phys.get("sq")) if v is not None]
    return sum(vals) / len(vals) if vals else None


def _effective_cap(fid, library, all_family_map):
    entry = library.get(fid)
    if not entry:
        return None
    phys = _native_phys(entry)
    if (phys.get("wt") or 0.0) >= 0.085:
        cap = _cap_value(phys)
        if cap is not None:
            return cap
    fam_ids = [m for m in all_family_map.get(fid, (fid,)) if m in library] or [fid]
    thick = [
        c
        for m in fam_ids
        if (p := _native_phys(library[m])) and (p.get("wt") or 0.0) >= 0.085 and (c := _cap_value(p)) is not None
    ]
    if thick:
        return median(thick)
    all_caps = [c for m in fam_ids if (c := _cap_value(_native_phys(library[m]))) is not None]
    return median(all_caps) if all_caps else None


def _family_thick_cap(members, library):
    thick = [
        c
        for m in members
        if (p := _native_phys(library[m])) and (p.get("wt") or 0.0) >= 0.085 and (c := _cap_value(p)) is not None
    ]
    if thick:
        return median(thick)
    all_caps = [c for m in members if (c := _cap_value(_native_phys(library[m]))) is not None]
    return median(all_caps) if all_caps else None


def snap_to_preferred_families(
    ordered,
    library,
    family_groups,
    all_family_map,
    *,
    glyph_scores=None,
    top1_glyph_score=0.0,
    max_glyph_gap=0.12,
    limit=5,
):
    """Snap a style-equivalent winner to a user-preferred font family while preserving weight."""
    if not ordered or not family_groups:
        return list(ordered[:limit]), None

    top1 = ordered[0]
    for gname, members in family_groups:
        if top1 in members:
            return list(ordered[:limit]), {
                "applied": False,
                "reason": "already_preferred",
                "family": gname,
                "originalTop1": top1,
            }

    if top1 not in library:
        return list(ordered[:limit]), {
            "applied": False,
            "reason": "style_distinct",
            "originalTop1": top1,
        }

    ans_c = library[top1]["answers"]
    w_top1 = _valen_weight(ans_c)
    pc = _native_phys(library[top1])
    cap_c = _effective_cap(top1, library, all_family_map)
    fam_ids = [x for x in all_family_map.get(top1, (top1,)) if x in library] or [top1]
    has_thick_sibling = any((_native_phys(library[x]).get("wt") or 0.0) >= 0.085 for x in fam_ids)
    is_thin_singleton = (not has_thick_sibling) and (pc.get("wt") or 0.0) < 0.085
    bw = {k: v for k, v in BASE_WEIGHTS.items() if k != "weight"}
    dw = {k: v for k, v in DETAIL_WEIGHTS.items() if k != "body"}

    best_match = None
    for gname, raw_members in family_groups:
        members = [m for m in raw_members if m in library]
        if not members:
            continue
        if glyph_scores and top1_glyph_score >= 0.52:
            scored_members = [m for m in members if m in glyph_scores]
            if not scored_members or (top1_glyph_score - max(glyph_scores[m] for m in scored_members) > max_glyph_gap):
                continue
        fam_cap = _family_thick_cap(members, library)
        nearest = sorted(members, key=lambda m: abs(_valen_weight(library[m]["answers"]) - w_top1))[:2]
        for m in nearest:
            ans_m = library[m]["answers"]
            pm = _native_phys(library[m])
            g = 0.5 * (_attributes(ans_c[0], ans_m[0], bw) + _attributes(ans_c[2], ans_m[2], bw))
            dt = 0.5 * (_attributes(ans_c[1], ans_m[1], dw) + _attributes(ans_c[3], ans_m[3], dw))
            vd = 0.45 * g + 0.55 * dt
            if vd > 0.048:
                continue

            serif_c = 0.5 * (ans_c[0]["serif"]["score"] + ans_c[2]["serif"]["score"])
            serif_m = 0.5 * (ans_m[0]["serif"]["score"] + ans_m[2]["serif"]["score"])
            both_serif = min(serif_c, serif_m) >= 0.85

            mod_c, mod_m = pc["mod"], pm["mod"]
            if mod_c is not None and mod_m is not None:
                high_mod = (max(mod_c, mod_m) >= 0.8) or both_serif
                d_mod = abs(mod_c - mod_m)
                mod_lim = 0.50 if high_mod else (0.24 if is_thin_singleton else 0.18)
                if d_mod > mod_lim:
                    continue
            else:
                high_mod = both_serif
                d_mod = 0.0

            if pc["var"] is not None and pm["var"] is not None:
                d_var = abs(pc["var"] - pm["var"])
                var_lim = 0.45 if high_mod else 0.18
                if d_var > var_lim:
                    continue
            else:
                d_var = 0.0

            if pc["str"] is not None and pm["str"] is not None and abs(pc["str"] - pm["str"]) > 0.12:
                continue
            if pc["ax"] is not None and pm["ax"] is not None and abs(pc["ax"] - pm["ax"]) > 0.075:
                continue

            if cap_c is not None and fam_cap is not None:
                d_cap = abs(cap_c - fam_cap)
                if both_serif:
                    if d_cap > 0.60:
                        continue
                    eff_d_cap = 0.0
                elif fam_cap <= 0.15:
                    if cap_c > 0.12:
                        continue
                    eff_d_cap = d_cap
                elif is_thin_singleton:
                    if cap_c < 0.25:
                        continue
                    eff_d_cap = 0.0
                else:
                    if d_cap > 0.35:
                        continue
                    eff_d_cap = d_cap
            else:
                eff_d_cap = 0.0

            d_serif = abs(serif_c - serif_m)
            d_hw = abs(
                0.5 * (ans_c[0]["handwriting"]["score"] + ans_c[2]["handwriting"]["score"])
                - 0.5 * (ans_m[0]["handwriting"]["score"] + ans_m[2]["handwriting"]["score"])
            )
            d_dec = abs(
                0.5 * (ans_c[0]["decoration"]["score"] + ans_c[2]["decoration"]["score"])
                - 0.5 * (ans_m[0]["decoration"]["score"] + ans_m[2]["decoration"]["score"])
            )
            if d_serif > (0.65 if both_serif else 0.35) or d_hw > 0.42 or d_dec > 0.25:
                continue

            comb = vd + 0.05 * d_mod + 0.03 * eff_d_cap + 0.04 * d_var
            if comb <= 0.064 and (best_match is None or comb < best_match[0]):
                best_match = (comb, gname, members)

    if best_match is None:
        return list(ordered[:limit]), {
            "applied": False,
            "reason": "style_distinct",
            "originalTop1": top1,
        }

    best_comb, best_gname, win_members = best_match
    scored_win = [m for m in win_members if glyph_scores and m in glyph_scores]
    runner_up = None
    if scored_win:
        def _glyph_weight_score(fid):
            return glyph_scores[fid] - 0.08 * abs(_valen_weight(library[fid]["answers"]) - w_top1)

        ranked = sorted(scored_win, key=_glyph_weight_score, reverse=True)
        snapped = ranked[0]
        if len(ranked) >= 2 and (_glyph_weight_score(ranked[0]) - _glyph_weight_score(ranked[1]) <= 0.045):
            runner_up = ranked[1]
    else:
        wt_c = pc["wt"]

        def _valen_wt_dist(fid):
            wt_m = _native_phys(library[fid])["wt"]
            phys_term = 0.5 * abs(math.log(wt_m / wt_c)) if (wt_m and wt_c and wt_m > 0 and wt_c > 0) else 0.0
            return abs(_valen_weight(library[fid]["answers"]) - w_top1) + phys_term

        ranked = sorted(win_members, key=_valen_wt_dist)
        snapped = ranked[0]
        if len(ranked) >= 2 and abs(_valen_weight(library[ranked[1]]["answers"]) - w_top1) <= 0.28:
            runner_up = ranked[1]

    final_ordered = [snapped]
    picked = {snapped}
    if runner_up and runner_up not in picked:
        final_ordered.append(runner_up)
        picked.add(runner_up)
    for fid in ordered:
        if len(final_ordered) >= limit:
            break
        if fid not in picked:
            final_ordered.append(fid)
            picked.add(fid)

    return final_ordered[:limit], {
        "applied": True,
        "family": best_gname,
        "snappedFontId": snapped,
        "originalTop1": top1,
        "styleScore": round(best_comb, 4),
    }
