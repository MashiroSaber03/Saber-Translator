"""Stroke statistics at native and print scales, without glyph extraction or alignment."""

import hashlib
import math
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO

from src.backend_v2.font_matching.images import png, reference_views

# Calibrated independently for the pen ladder, optical traits and comparison images.
PEN_SIZES = (16, 20, 24, 28, 32, 36, 40)
SIZES = (16, 20, 24, 30, 38, 48, 60, 72)
SCALES = (14, 18, 22, 28, 36, 46, 58, 72)


def _paper(image: Image.Image) -> np.ndarray:
    # Restrict computation on tall phone screenshots and preserve small lettering.
    image = image.convert("RGB")
    if max(image.size) > 1800:
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    px = np.asarray(image, dtype=np.uint8)
    ring = np.concatenate((px[0], px[-1], px[:, 0], px[:, -1]))
    bg = np.median(ring, axis=0).astype(np.int16)
    foreground = np.max(np.abs(px.astype(np.int16) - bg), axis=-1)
    floor = np.median(np.max(np.abs(ring.astype(np.int16) - bg), axis=-1))
    peak = np.percentile(foreground, 99.7)
    if peak <= floor:
        peak = foreground.max()
    if peak <= floor:
        return np.zeros((1, 1), np.uint8)
    strength = np.clip((foreground - floor) * (255 / (peak - floor)), 0, 255).astype(np.uint8)
    # Disregard isolated dots at the scale of JPEG noise and thin frame segments
    # touching opposed edges. Do not remove small genuine lettering or punctuation.
    _, mask = cv2.threshold(strength, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = mask.shape
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask)
    x, y, dx, dy, area = boxes.T
    frame = ((dx > 0.88 * w) & (dy < 0.04 * h) & ((y == 0) | (y + dy == h))) | (
        (dy > 0.88 * h) & (dx < 0.04 * w) & ((x == 0) | (x + dx == w))
    )
    keep = (~frame) & (area >= max(2, min(h, w) // 100))
    keep[0] = False
    if keep.any():
        mask = (keep[labels] * 255).astype(np.uint8)
        strength = cv2.bitwise_and(strength, cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    x0, y0, width, height = cv2.boundingRect(mask)
    return strength[y0 : y0 + height, x0 : x0 + width] if width and height else strength


def _line_height(mask: np.ndarray) -> tuple[float, float]:
    # Use spacing runs solely to estimate the printing scale. No extraction or
    # ordering of glyphs, and no comparison of text layouts between specimens.
    def spans(axis):
        crossing = mask.any(axis=axis).astype(np.int8)
        changes = np.diff(np.pad(crossing, 1))
        runs = np.flatnonzero(changes < 0) - np.flatnonzero(changes > 0)
        # Broken or screened lettering can split a single text band into
        # dozens of very narrow strips. Bridge only small internal gaps.
        if len(runs) > 10 and np.median(runs) < min(mask.shape) * 0.1:
            span = max(1, round(min(mask.shape) * 0.025) + 1)
            closed = cv2.morphologyEx(crossing[None, :].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, span), np.uint8))
            changes = np.diff(np.pad(closed.ravel().astype(np.int8), 1))
            runs = np.flatnonzero(changes < 0) - np.flatnonzero(changes > 0)
        return np.sort(runs[runs > 1])

    bands = [spans(0), spans(1)]
    if not all(len(a) for a in bands):
        return max(2, min(mask.shape)), 0.0

    def typical(a):
        # Upper quartile weighted by span length rejects broken strokes.
        return float(a[np.searchsorted(np.cumsum(a), 0.76 * a.sum())])

    x, y = map(typical, bands)
    ss = min(mask.shape)
    # A word or a whole set of touching lines is not the type size.
    small, large = sorted([x, y])
    if len(bands[1]) <= 2 and len(bands[0]) >= 4 and mask.shape[1] > mask.shape[0]:
        # Use line height for narrow Roman type as well.
        estimate = y
    elif len(bands[0]) <= 2 and len(bands[1]) >= 4 and mask.shape[0] > mask.shape[1]:
        estimate = x
    elif large > 2.1 * small:
        estimate = small
    else:
        estimate = math.sqrt(large * small)
    regularity = max(float(np.mean((a > estimate * 0.67) & (a < estimate * 1.35))) for a in bands)
    reliability = min(1.0, (0.35 + regularity) * min(1.0, max(map(len, bands)) / 3))
    if large > 1.5 * small:
        reliability *= 0.65
    if max(map(len, bands)) <= 3:
        # Diagonal text or a speech-balloon border may join multiple lines
        # into one stripe. Use a robust component scale with lower confidence.
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        extents = stats[:, 2:4].max(axis=1)
        typical_parts = extents[(extents >= 3) & (extents < ss * 0.85)]
        if len(typical_parts) >= 6:
            rough = float(np.quantile(typical_parts, 0.9))
            if estimate > 1.8 * rough:
                estimate = rough
                reliability = min(reliability, 0.45)
    return max(2.0, min(estimate, float(ss) * 1.6)), reliability


def _sample(field, x, y):
    return cv2.remap(
        field, np.asarray(x, np.float32), np.asarray(y, np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )


def _stops(field, px, py, ux, uy, thickness, facing, weight):
    # How often does a regular pen stroke end in a square cut? Probe at
    # the centre and shoulders and average the shoulders to cancel slant.
    use = (facing > 0.955) & (thickness > max(3.0, 0.67 * weight)) & (thickness < 1.4 * weight)
    if use.sum() < 20:
        return None
    width = thickness[use]
    nx, ny = ux[use] * width, uy[use] * width
    cx, cy = px[use] + 0.5 * nx, py[use] + 0.5 * ny
    cuts = []
    for sign in (-1, 1):
        offsets = np.arange(0, 1.71, 0.05)[None, :] * sign

        def stop(lateral, offsets=offsets):
            a = _sample(
                field,
                (cx + lateral * nx)[:, None] + ny[:, None] * offsets,
                (cy + lateral * ny)[:, None] - nx[:, None] * offsets,
            )
            index = np.argmax(a < 0.5, axis=1)
            rows = np.arange(len(a))
            inner, outer = a[rows, index - 1], a[rows, index]
            return 0.05 * (index - 1 + np.clip((inner - 0.5) / np.maximum(inner - outer, 0.001), 0, 1))

        mid = stop(0.0)
        left, right = stop(-0.35), stop(0.35)
        clear = (mid > 0.42) & (mid < 1.38) & (left > 0.15) & (right > 0.15) & (np.abs(left - right) < 0.38)
        cuts.extend((mid - 0.5 * (left + right))[clear].tolist())
    return float(np.mean(np.abs(cuts) < 0.065)) if len(cuts) >= 20 else None


def _measure(strength, em, regularity):
    # Probe across local brush strokes along their normals. A ray must meet
    # the opposite boundary with a compatible direction to contribute width.
    zoom = min(6.0, 90.0 / em, 1550.0 / max(strength.shape))
    scale = em * zoom
    if scale < 9:
        return {}
    raster = cv2.resize(strength, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    field = np.pad(raster.astype(np.float32) / 255, 3)
    field = cv2.GaussianBlur(field, (0, 0), max(0.65, 0.012 * scale))
    gx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    norm = np.maximum(0.001, mag)
    gx, gy = gx / norm, gy / norm
    y, x = np.where((field >= 0.30) & (field <= 0.70) & (mag > 0.40))
    if len(x) < 24:
        return {}
    step = max(1, math.ceil(len(x) / 7000))
    y, x = y[::step], x[::step]
    ux, uy = gx[y, x], gy[y, x]
    adjust = (0.5 - field[y, x]) * (8 / mag[y, x])
    px = x + adjust * ux
    py = y + adjust * uy
    offsets = np.arange(1, max(6, int(scale * 0.43)), dtype=np.float32)[None, :]
    values = _sample(field, px[:, None] + ux[:, None] * offsets, py[:, None] + uy[:, None] * offsets)
    ix = np.argmax(values < 0.5, axis=1)
    rows = np.arange(len(px))
    hi, lo = values[rows, ix - 1], values[rows, ix]
    thickness = ix + np.clip((hi - 0.5) / (hi - lo).clip(0.001), 0, 1)
    opposite_x, opposite_y = px + ux * thickness, py + uy * thickness
    facing = -(_sample(gx, opposite_x, opposite_y).ravel() * ux + _sample(gy, opposite_x, opposite_y).ravel() * uy)
    valid = (ix > 0) & (facing > 0.72)
    if valid.sum() < 20:
        return {}
    widths = thickness[valid] / scale
    p15, p35, p50, p70, p85 = np.quantile(widths, [0.15, 0.35, 0.5, 0.7, 0.85])
    weight = (p35 + 2 * p50 + p70) * 0.25

    def oriented(group):
        sample = thickness[valid & group]
        return np.median(sample) / scale if len(sample) > 14 else weight

    vertical = oriented(np.abs(ux) > 0.955)
    horizontal = oriented(np.abs(uy) > 0.955)
    # Angular regularity and local changes of direction distinguish
    # mechanical stems from freely drawn, rounded and brush finishes.
    axial = np.maximum(np.abs(ux), np.abs(uy))

    def continuity(distance):
        def side(s):
            sx, sy = px + uy * s, py - ux * s
            return ux * _sample(gx, sx, sy).ravel() + uy * _sample(gy, sx, sy).ravel()

        return float(np.mean(np.minimum(side(distance), side(-distance)) > 0.965))

    straight = continuity(scale * 0.061)
    sharp = continuity(scale * 0.023)
    sample_px = weight * em
    quality = regularity * min(1.0, em / 27.0) * min(1.0, sample_px / 1.85) * min(1.0, len(widths) / 450)
    return {
        "weight": float(weight),
        "modulation": float(math.log(vertical / horizontal)),
        "variation": float(math.log(p85 / p15)),
        "straight": straight,
        "axial": float(np.mean(axial > 0.996)),
        "edgeContinuity": sharp,
        "flatStops": _stops(field, px, py, ux, uy, thickness, facing, weight * scale),
        "scale": float(em),
        "quality": float(quality),
    }


def _card(strength) -> bytes:
    # Turn a tall or wide strip into a grid of overlapping *regions*.
    # Do not rotate the lettering or change its aspect ratio.
    source = Image.fromarray(255 - strength).convert("RGB")
    w, h = source.size
    vertical = h >= w
    short, long = sorted([w, h])
    count = min(4, max(1, round(math.sqrt(long / short))))
    canvas = Image.new("RGB", (448, 448), "white")
    # Prefer a natural gutter between strips. If the text is joined,
    # overlap just that boundary so the whole printed line remains visible.
    blank = strength.max(axis=1 if vertical else 0) < 64
    splits = [(0, 0)]
    for i in range(1, count):
        centre = round(long * i / count)
        radius = round(0.13 * long / count)
        nearby = np.flatnonzero(blank & (np.abs(np.arange(long) - centre) <= radius))
        if len(nearby):
            at = int(nearby[np.argmin(np.abs(nearby - centre))])
            splits.append((at, at))
        else:
            splits.append((centre - radius, centre + radius))
    splits.append((long, long))
    span = 432 // count
    for i in range(count):
        start, end = splits[i][0], splits[i + 1][1]
        if vertical:
            rect, target, size = (0, start, w, end), (8 + (count - i - 1) * span, 8), (span - 4, 432)
        else:
            rect, target, size = (start, 0, end, h), (8, 8 + i * span), (432, span - 4)
        tile = ImageOps.pad(source.crop(rect), size, Image.Resampling.LANCZOS, color="white")
        canvas.paste(tile, target)
    return png(canvas)


def _mask(signal):
    return cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _pen(signal):
    return _measure(signal, *_line_height(_mask(signal)))


def detail_card(image):
    return _card(_paper(image))


def _audit_scale(signal, pen):
    """Downweight unreliable large estimates, including joined or decorated lines."""
    if not pen:
        return None, True
    scale = pen["scale"]
    if scale < 40 or not pen["quality"]:
        return scale, False
    extents = cv2.connectedComponentsWithStats(_mask(signal))[2][1:, 2:4].max(axis=1)
    parts = extents[(extents >= 3) & (extents < 0.85 * min(signal.shape))]
    if len(parts) >= 6:
        upper = float(np.quantile(parts, 0.9))
        if scale > 1.8 * upper:
            return upper, True
    return scale, pen["quality"] < 0.5


def _optical(f, e):
    """Estimate pressure, rhythm and angularity using local orthogonal calipers."""
    if e < 9 or max(f.shape) < 14:
        return {}
    m = min(6.0, 82 / e, 1680 / max(f.shape))
    unit = e * m
    f = cv2.resize(f, None, fx=m, fy=m, interpolation=cv2.INTER_CUBIC)
    x0 = cv2.GaussianBlur(np.pad(f.astype("float32") / 255, 5), (0, 0), max(0.66, 0.011 * unit))
    gx = cv2.Sobel(x0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x0, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.maximum(0.0001, cv2.magnitude(gx, gy))
    gx /= mag
    gy /= mag
    y, x = np.where((mag > 0.45) & (x0 > 0.29) & (x0 < 0.71))
    ix = np.arange(0, len(x), max(1, math.ceil(len(x) / 4800)))
    if len(ix) < 40:
        return {}
    x, y = x[ix], y[ix]
    a = gx[y, x]
    b = gy[y, x]
    offs = (0.5 - x0[y, x]) * 8 / mag[y, x]
    x = x + offs * a
    y = y + offs * b
    d = np.arange(1, max(8, int(0.40 * unit)), dtype="float32")[None, :]
    r = _sample(x0, x[:, None] + a[:, None] * d, y[:, None] + b[:, None] * d)
    j = np.argmax(r < 0.5, axis=1)
    idx = np.arange(len(x))
    lo = r[idx, j]
    hi = r[idx, j - 1]
    w = j + np.clip((hi - 0.5) / np.maximum(0.0001, hi - lo), 0, 1)

    def facing(X, Y):
        return a * _sample(gx, X, Y).ravel() + b * _sample(gy, X, Y).ravel()

    opposite = -facing(x + w * a, y + w * b)
    ok = (j > 0) & (opposite > 0.83) & (w > 1.01)
    if ok.sum() < 40:
        return {}

    def continuity(dist):
        return np.minimum(facing(x + b * dist, y - a * dist), facing(x - b * dist, y + a * dist))

    near = continuity(0.024 * unit)
    far = continuity(0.067 * unit)
    clean = ok & (near > 0.935)
    if clean.sum() < 40:
        clean = ok

    def quant(g):
        if g.sum() < 14:
            g = clean
        return np.log(np.quantile(w[g] / unit, [0.18, 0.38, 0.5, 0.65, 0.82]))

    p = quant(clean)
    allp = quant(ok)
    v = quant(clean & (abs(a) > 0.965))
    h = quant(clean & (abs(b) > 0.965))
    # Relative thickness of either orientation and its internal spread.
    # Quasi-constant monoline strokes can exist in slanted and cursive type.
    logw = np.log(w[clean] / unit)

    def tight(sample):
        q = np.quantile(sample, [0.2, 0.8])
        return float(q[1] - q[0])

    thick = math.exp(float(0.5 * p[2] + 0.25 * (p[1] + p[3])))
    straight = far[clean]
    flat = _stops(x0, x, y, a, b, w, opposite, thick * unit)
    return dict(
        scale=e,
        width=float(math.log(thick)),
        thin=float(p[0]),
        broad=float(p[-1]),
        variable=tight(logw),
        monoline=float(np.mean(abs(logw - p[2]) < 0.09)),
        vertical=float(0.4 * v[1] + 0.6 * v[3]),
        horizontal=float(0.4 * h[1] + 0.6 * h[3]),
        contrast=float(v[2] - h[2]),
        irregular=float(allp[4] - allp[0]),
        axial=float(np.mean(np.maximum(abs(a[clean]), abs(b[clean])) > 0.997)),
        square=flat,
        parallel=float(np.mean(opposite[ok] > 0.991)),
        smooth=float(np.mean(near > 0.973)),
        straight=float(np.mean(straight > 0.963)),
        sharp=float(np.mean(straight > 0.996)),
        steady=float(np.mean(opposite[clean] > 0.999)),
        typical=float(np.exp(p[2]) * e),
        observations=int(ok.sum()),
    )


def compress(im, level, nominal):
    factor = min(1.0, level / nominal)
    t = im.resize(tuple(max(1, round(v * factor)) for v in im.size), Image.Resampling.LANCZOS)
    if level <= 30:
        b = BytesIO()
        t.save(b, "JPEG", quality=84, subsampling=0)
        t = Image.open(BytesIO(b.getvalue())).convert("RGB")
    return t


def sheet(im, em):
    fg = Image.fromarray(255 - _paper(im)).convert("RGB")
    f = min(420 / max(fg.size), 46 / max(10, em))
    tile = fg.resize(tuple(max(1, round(x * f)) for x in fg.size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (448, 448), "white")
    canvas.paste(tile, ((448 - tile.width) // 2, (448 - tile.height) // 2))
    return png(canvas)


def _taper(f, height):
    # Width change *along* the same short stroke, bend is only a validity filter.
    # Only image-wide scalar aggregates survive. No per-letter features.
    if not height or height < 9:
        return None
    scale = min(6.0, 80 / height, 1536 / max(f.shape))
    em = height * scale
    if min(f.shape) < 3 or em < 9:
        return None
    f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    f = cv2.GaussianBlur(np.pad(f.astype("float32") / 255, 6), (0, 0), max(0.72, em * 0.014))
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.maximum(0.0001, cv2.magnitude(gx, gy))
    gx /= mag
    gy /= mag
    y, x = np.where((f > 0.24) & (f < 0.76) & (mag > 0.48))
    if len(x) < 60:
        return None
    # Choose uniformly over observable edges. Each sample is inspected alone.
    ix = np.arange(0, len(x), max(1, math.ceil(len(x) / 2400)))
    xx = x[ix]
    yy = y[ix]
    nx = gx[yy, xx]
    ny = gy[yy, xx]
    adjust = (0.5 - f[yy, xx]) * 8 / mag[yy, xx]
    x, y = xx + nx * adjust, yy + ny * adjust
    step = np.arange(-max(4, int(em * 0.14)), max(8, int(em * 0.39)), dtype="float32")[None, :]
    index = np.arange(len(x))

    def cross(s):
        dx = x + ny * s
        dy = y - nx * s
        level = _sample(f, dx[:, None] + nx[:, None] * step, dy[:, None] + ny[:, None] * step)
        # Locate the first low-to-high crossing nearest the original edge.
        rises = (level[:, 1:] >= 0.5) & (level[:, :-1] < 0.5)
        first = np.where(rises, np.abs(step[:, 1:]), 1e5).argmin(axis=1) + 1
        low = level[index, first - 1]
        high = level[index, first]
        begin = step[0, first - 1] + np.clip((0.5 - low) / np.maximum(high - low, 0.001), 0, 1)
        drops = (level[:, 1:] < 0.5) & (level[:, :-1] >= 0.5) & (step[:, 1:] > begin[:, None])
        end = drops.argmax(axis=1) + 1
        a = level[index, end - 1]
        b = level[index, end]
        width = step[0, end - 1] + np.clip((a - 0.5) / np.maximum(a - b, 0.001), 0, 1) - begin
        allowed = rises.any(1) & drops.any(1) & (abs(begin) < 0.068 * em) & (width > 1.1) & (width < 0.275 * em)
        return begin, width, allowed

    a, w, ok = cross(0.0)
    left, u, okl = cross(-0.066 * em)
    right, v, okr = cross(0.066 * em)
    use = ok & okl & okr & (abs(a) < 1.1)
    if use.sum() < 35:
        return None
    bend = abs(left + right - 2 * a) / (0.132 * em)
    high = use & (bend < 0.21) & (np.maximum(u, v) < 1.8 * w) & (np.minimum(u, v) > 0.48 * w)
    # Estimate longitudinal width change at a short
    # distance. Use trimmed values so isolated edges and crossings have little sway.
    taper = float(np.mean(np.minimum(np.abs(np.log(u[high] / v[high])), 0.65))) if high.sum() > 26 else None
    return taper


def pen_ladder(image, check=None):
    if check:
        check()
    native = _pen(_paper(image))
    out = {"native": native}
    for size in PEN_SIZES:
        pen = native
        if native and size < native["scale"]:
            f = size / native["scale"]
            reduced = image.resize(tuple(max(1, round(n * f)) for n in image.size), Image.Resampling.LANCZOS)
            pen = _pen(_paper(reduced)) or native
        out[str(size)] = pen
    return out


def bands(samples, check=None):
    """Print-size traits use all specimens. Missing auxiliary C has neutral measurements."""
    optics, tapers = [], {str(level): [] for level in SIZES}
    for i, image in enumerate(samples):
        if check:
            check()
        if image is None:
            optics.append({"native": {}, "values": {str(level): {} for level in SIZES}})
            continue
        signal = _paper(image)
        native = _optical(signal, _line_height(_mask(signal))[0])
        height = native.get("scale", 55.0)
        values = {}
        for level in SIZES:
            reduced = level < height
            small = _paper(compress(image, level, height)) if reduced else signal
            values[str(level)] = (
                _optical(small, _line_height(_mask(small))[0])
                if native and reduced and not (i == 0 and level >= 38)
                else native
            )
            taper = _taper(small, min(level, height))
            if taper is not None:
                tapers[str(level)].append(taper)
        optics.append({"native": native, "values": values})
    return optics, {key: median(v) if v else None for key, v in tapers.items()}


def reference_data(image):
    views = reference_views(image)
    signal = _paper(image)
    pen = _pen(signal)
    height, unsafe = _audit_scale(signal, pen)
    visual = _optical(signal, height) if height else {}
    size = visual.get("scale", pen.get("scale", 40))
    return dict(
        views=views,
        card=_card(signal),
        pen=pen,
        unsafe=unsafe,
        visual=visual,
        height=size,
        taper=_taper(signal, size),
        anchor=hashlib.sha256(views[0]).digest(),
    )


def matched_sample(size, candidate, d_native):
    level = min(SCALES, key=lambda x: abs(x - size))
    height = d_native.get("scale", 72)
    return sheet(compress(candidate, level, height), min(height, level))
