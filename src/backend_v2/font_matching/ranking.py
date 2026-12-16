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
