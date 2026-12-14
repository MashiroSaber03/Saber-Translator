use super::blur::{blur, dilate, size_one_blur};
use super::distance::{dist_inside, dist_outside};
use super::{
    BlendMode, Buffer, Contour, Effect, FxPaint, GlobalLight, Glow, GlowSource, GlowTechnique, Gradient, GradientStyle, Map, Placement, PreparedPatterns, Rect,
    Shadow, psblend,
};

pub(super) fn contour_lut(c: &Contour) -> Option<Vec<f32>> {
    match c {
        Contour::Linear => None,
        Contour::Custom { points, corners, .. } => Some(crate::adjust::contour_curve_lut(points, corners)),
    }
}

/// Satin's coverage transfer: the contour read from its far end, `|c(1 − v) − c(1)|`. Measured in
/// Photoshop 27.11: Cone and Cone − Inverted Satins are identical, and a Gaussian Satin runs under
/// the diagonal (0.36 at 0.5) while the same Gaussian on a glow or gloss runs over it (0.65).
/// `None` = identity.
pub fn satin_lut(c: &Contour) -> Option<Vec<f32>> {
    let lut = contour_lut(c)?;
    let end = lut.last().copied().unwrap_or(1.0);
    Some(lut.iter().rev().map(|v| (v - end).abs()).collect())
}

/// Interpolated lookup in a 0..=1 table (as the GPU's `lut()`).
pub(super) fn lut_at(l: &[f32], v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0) * (l.len() - 1) as f32;
    let i = x.floor() as usize;
    let j = (i + 1).min(l.len() - 1);
    l[i] + (l[j] - l[i]) * (x - i as f32)
}

/// A glow's coverage transfer: its contour applied over the Range (Photoshop maps the glow's
/// coverage `v` through `contour(min(v / range, 1))`, so the default 50 % doubles a blurred
/// edge's 0.5 to full strength). `None` = identity.
///
/// An outer Softer glow from the Edge with Spread 0 and the Linear contour follows
/// [`softer_edge_lut`] instead, at every Size and Range (#14958, #15871). Precise, Spread, the
/// Center source and custom contours keep `ranged_lut` exactly.
///
/// Inner glows (`inner`) keep one measured exception (#14929, the mirror image of #14958's first
/// measurement): at the Range-1 % test document (Softer, Size 10, Spread 0, Linear contour, Edge
/// source) the coverage at the tent's last tap (its reach's outermost pixel, 0.0025 at Size 10)
/// paints nothing, and the coverage one pixel inside it (0.0125) paints 0.85, measured as 19 of
/// 128. A linear ramp from that last tap to `range` plus 3/4 of it gives 20; `min(v / range, 1)`
/// there paints solid one pixel wider and leaves 96 at the pixel the reference stops at. Every
/// other inner glow keeps `ranged_lut`: their other Sizes and Ranges are measured against it
/// (`inner_glow_size_one_tests`).
pub fn glow_lut(g: &Glow, inner: bool) -> Option<Vec<f32>> {
    let softer_edge = matches!(g.contour, Contour::Linear) && matches!(g.technique, GlowTechnique::Softer) && g.source == GlowSource::Edge && g.spread == 0.0;
    if softer_edge && !inner {
        return Some(softer_edge_lut(g.size, g.range));
    }
    if softer_edge && g.size == 10.0 && (g.range - 0.01).abs() < 1e-6 {
        // `tent_kernel` stores its weights from -r to r and never an empty list, so its last
        // entry is the tap at the reach's end (for Size 10: 1/400): the straight edge's
        // coverage at the reach's outermost pixel. `end` 0 (unreachable) leaves today's ramp.
        let end = super::blur::tent_kernel(g.size).1.last().copied().unwrap_or(0.0);
        let full = g.range + 0.75 * end;
        return Some((0..GLOW_LUT_LEN).map(|k| ((k as f32 / (GLOW_LUT_LEN - 1) as f32 - end) / full).clamp(0.0, 1.0)).collect());
    }
    ranged_lut(&g.contour, g.range)
}

/// The Linear transfer of an outer Softer Edge glow with Spread 0:
/// `(v - floor) / (levels · (1 - floor))`, clamped to 0..=1. `levels` is the Range rounded to a
/// whole 8-bit level, and `floor` is [`softer_edge_floor`]: the coverage a straight edge gives
/// the reach's outermost pixel at an even Size, which paints nothing. The `1 - floor` keeps full
/// coverage at full strength.
///
/// Measured on the #14958 document (black, Normal 100 %), with the flattened R channel from the
/// layer edge outwards. Size 10 at Range 1 % (3 levels) gives `0 x8, 39`; at Range 2 % (5 levels)
/// `0 x8, 125`; Size 20 at Range 1 % gives `0 x17, 93, 201`; Size 5 at Range 1 % gives `0 x4`. Each
/// is followed by no glow. Size 10 at Range 25, 50 and 100 % keeps the measured profiles. This
/// rule gives every one of those pixels within 1 level. The plain `min(v / range, 1)` reaches one
/// pixel further at small Ranges (`0 x8, 96, 223` at Range 2 %) and leaves 252 for 255 at the
/// end of the Range 100 % profile.
fn softer_edge_lut(size: f32, range: f32) -> Vec<f32> {
    let range = if range.is_finite() { range.clamp(0.01, 1.0) } else { 1.0 };
    let levels = (range * 255.0).round() / 255.0;
    let floor = softer_edge_floor(size);
    let full = levels * (1.0 - floor);
    (0..GLOW_LUT_LEN).map(|k| ((k as f32 / (GLOW_LUT_LEN - 1) as f32 - floor) / full).clamp(0.0, 1.0)).collect()
}

/// The tent's outermost tap (the box's end tap squared) when the box `blur` runs for `size` ends
/// in partial taps, else 0. Even Sizes end in half taps (1/400 at Size 10, 1/1600 at Size 20).
/// Odd Sizes end in whole taps (Size 5's outermost pixel paints in full at Range 1 %), and a
/// Size of one pixel or less has no falloff.
fn softer_edge_floor(size: f32) -> f32 {
    match super::blur::box_end_taps(size) {
        Some((end, next)) if end < 0.999 * next => end * end,
        _ => 0.0,
    }
}

/// The coverage transfer a glow paints through (CPU `glow_map` and the GPU's `MFinish` stage
/// alike): [`glow_lut`], and for an outer glow with a custom contour, capped by the glow's
/// anti-aliased reach (#11361).
///
/// The contour remaps the falloff only within the glow's reach. Run through `glow_lut` alone,
/// a contour that starts above 0 (Photoshop's flat "always 100 %" one, `(0,1)–(1,1)`) also
/// lights every pixel the glow never reaches (coverage 0), out to the edge of the effect's
/// rectangle. Here coverage `v` is also turned into how much of the pixel the reach covers
/// (`glow_reach_edge`, 0 at and beyond the reach, 1 from a pixel inside it), and the transfer is
/// `min(contour(u), max(edge, u))`, with `u = min(v / range, 1)` what a Linear contour paints.
/// The edge is linear in `v` from 0 until it reaches 1 (`glow_edge_per_coverage`), so the
/// table's linear interpolation follows it, its first step from entry 0 included (the knee is
/// rounded down to a table entry for both techniques); the coverage where it reaches 1 is per
/// technique:
///
/// - Precise: a fixed coverage, [`PRECISE_FULL_COVERAGE`]. The falloff is linear in distance, so
///   at Spread 0 the band fades over its last `0.24 · (size + 1)` px: about one soft pixel at
///   Size 4, two to three at Size 10, as Photoshop's flat-contour band.
/// - Softer: coverage is a tent blur, and the same coverage means a different distance for a
///   straight edge and a single pixel, so no coverage-only model gives the distance. The edge
///   reaches 1 at the coverage one opaque pixel gives one pixel inside its reach along a row
///   (`softer_full_coverage`): every pixel a row or column inside any opaque feature's reach
///   paints at full strength, and the soft step is the reach's outermost pixel (or, near a
///   feature's diagonal corners, where the tent's coverage is lower still).
///
/// So:
///
/// - coverage 0 always paints 0, for any contour (nothing beyond the reach);
/// - a high contour is solid up to the outer pixels of the reach, which step down;
/// - it never paints less than the Linear contour would, so a contour that already follows or
///   stays under the falloff (Linear, or a custom curve with `contour(0) = 0` rising no faster
///   than the reach edge) is unchanged. The reach does not depend on Range: Range stretches the
///   contour over the falloff, the falloff still ends where it ends.
///
/// Inner glows keep `glow_lut` (`inner`): their unreached pixels are the shape's interior, where
/// Photoshop's behaviour with a high contour is unmeasured. `None` = identity.
pub fn glow_paint_lut(g: &Glow, inner: bool) -> Option<Vec<f32>> {
    let lut = glow_lut(g, inner);
    if inner || matches!(g.contour, Contour::Linear) {
        return lut;
    }
    let lut = lut?;
    let range = if g.range.is_finite() { g.range.clamp(0.01, 1.0) } else { 1.0 };
    let per_coverage = glow_edge_per_coverage(g);
    // The GPU samples a 4096-entry table (`compose.wgsl` `lut`), as `ranged_lut` builds.
    Some(
        (0..GLOW_LUT_LEN)
            .map(|k| {
                let v = k as f32 / (GLOW_LUT_LEN - 1) as f32;
                let c = lut_at(&lut, v);
                let linear = (v / range).min(1.0);
                c.min(glow_reach_edge(per_coverage, v).max(linear))
            })
            .collect(),
    )
}

/// The Precise coverage at which a high contour's reach edge paints in full (#15006), whatever
/// the Size: with `v = ½·(1 − (d − solid) / soft)`, Photoshop paints `v / 0.12`. Measured at
/// Range 50 %, Spread 0: Size 4 at 4 px out (a pixel-aligned edge) 213 of 255 and at √18 px (a
/// corner's diagonal) 161; Size 10, #11361's ellipse row `153, 120, 92` (this gives
/// `155, 123, 92`). Other Ranges and Spreads are unmeasured. Tying the knee to the distance
/// instead (`1 / (2·soft)`, the reach's last pixel) left the pixel at Size px out solid.
const PRECISE_FULL_COVERAGE: f32 = 0.12;

/// Entries in a glow's transfer table: the GPU's `compose.wgsl` `lut` reads 4096, linearly
/// interpolated, as the CPU's [`lut_at`] does.
const GLOW_LUT_LEN: usize = 4096;

/// How much of a pixel of glow coverage `v` the glow's reach covers, 0..=1: 0 at and beyond the
/// reach (coverage 0, whatever `per_coverage` is), else `per_coverage · v` up to 1.
fn glow_reach_edge(per_coverage: f32, v: f32) -> f32 {
    let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    if v == 0.0 {
        return 0.0;
    }
    let edge = per_coverage * v;
    if edge.is_finite() { edge.clamp(0.0, 1.0) } else { 1.0 }
}

/// The slope of [`glow_reach_edge`]: `1 / (the coverage at which the edge reaches 1)`, that
/// coverage rounded down to a whole table step (at least one), so the knee lands on a table entry
/// and the table interpolates the edge exactly (rounding down only widens what paints in full).
///
/// - Precise: full at [`PRECISE_FULL_COVERAGE`].
/// - Softer: full at [`softer_full_coverage`].
fn glow_edge_per_coverage(g: &Glow) -> f32 {
    let full = match g.technique {
        GlowTechnique::Precise => PRECISE_FULL_COVERAGE,
        GlowTechnique::Softer => softer_full_coverage(spread_split(g.size, g.spread).1),
    };
    let steps = (GLOW_LUT_LEN - 1) as f32;
    // `max` also turns a NaN (never expected) into the one-step minimum.
    steps / (full * steps).floor().max(1.0)
}

/// The coverage the Softer blur of width `bw` (the tent `blur` runs, of radius `R` taps) gives
/// one opaque pixel one pixel inside its reach along a row: `t[R − 1]·t[0]`. Every pixel within
/// `R − 1` of an opaque pixel along a row or column has at least this coverage (the kernel is
/// non-negative and `t` falls monotonically from its centre), so a wider feature only adds to
/// it. A straight edge's outermost pixel has `t[R]`, at or above this for whole widths of 3 and
/// up (it is soft only at width 2 and at some fractional widths). 0 when the blur is a single
/// tap (no falloff).
fn softer_full_coverage(bw: f32) -> f32 {
    let (r, t) = super::blur::tent_kernel(bw);
    let at = |i: i32| usize::try_from(i).ok().and_then(|i| t.get(i)).copied().unwrap_or(0.0);
    if r < 1 {
        return 0.0;
    }
    // The kernel is stored from `-R` to `R`: index `R` is its centre, `2R - 1` is tap `R - 1`.
    at(r) * at(2 * r - 1)
}

/// A contour applied over a Range (`contour(min(v / range, 1))`); `None` = identity.
pub fn ranged_lut(contour: &Contour, range: f32) -> Option<Vec<f32>> {
    let base = contour_lut(contour);
    let range = if range.is_finite() { range.clamp(0.01, 1.0) } else { 1.0 };
    if range >= 0.999 {
        return base;
    }
    let n = 4096;
    Some(
        (0..n)
            .map(|k| {
                let v = (k as f32 / (n - 1) as f32 / range).min(1.0);
                base.as_ref().map_or(v, |l| lut_at(l, v))
            })
            .collect(),
    )
}

/// The bevel Contour element's height transfer: the contour alone. Unlike a glow's, its Range is
/// not a `v / range` stretch: that flattened a Linear contour at the default 50 % to a bevel half
/// as wide as Photoshop's (a real 18 px smooth inner bevel at 136 % depth: top-edge highlight gone
/// 15 px in, Photoshop's still 0.19 at 16 px), and dropping it lowers the bad pixels of every
/// contour oracle (bevel-inner-contour-ramp-peak 25.9 → 21.8 %, -double-ring-aa-r70 25.2 → 21.0 %,
/// bevel-pillow-chisel-hard-gloss-and-contour 11.4 → 7.2 %). What Range does instead is still open.
pub fn bevel_contour_lut(c: &photocraft_doc::BevelContour) -> Vec<f32> {
    contour_lut(&c.contour).unwrap_or_else(|| (0..4096).map(|k| k as f32 / 4095.0).collect())
}

pub(super) fn apply_lut(m: Map, l: Option<Vec<f32>>) -> Map {
    match l {
        None => m,
        Some(l) => m.map(|v| lut_at(&l, v)),
    }
}

/// Deterministic per-pixel value in 0..=1, hashed from document coordinates
/// (the same hash as the GPU's `dissolve_noise`), so the speckle is stable
/// across renders, frames and tiles.
pub fn hash_noise(x: i64, y: i64) -> f32 {
    let mut h = (x as i32 as u32).wrapping_mul(0x8da6_b343) ^ (y as i32 as u32).wrapping_mul(0xd816_3841) ^ 0x9e37_79b9;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65536.0
}

/// Effect noise (Photoshop's Noise slider): monochrome speckle in the coverage,
/// applied after the contour. `amount` is 0..=1; 0 leaves the map untouched. In a falloff a
/// pixel drops out entirely with probability `min(1, amount x (1 - v) x (0.22 + 0.024 / v))`
/// and otherwise its coverage deepens by up to `1 + 2 x amount` (measured on the Inner Shadow
/// and Outer Glow falloff bands, #14936 and #14952: the reference application scatters far
/// stronger than the multiplicative jitter, which never removed a band pixel at Noise 50).
/// The dropout probability grows as coverage falls, so the speckle fades out with the effect
/// instead of lighting up the blur's near-zero tail out to the edge of its rectangular reach
/// (#7833); pixels with no coverage are never touched. Solid coverage (>= 0.95, e.g. a big
/// drop shadow's interior) keeps today's multiplicative jitter: the issues measure falloff
/// bands only, and jittering the interior is a behaviour they do not ask to change.
pub(super) fn noise(m: &mut Map, amount: f32, x0: i32, y0: i32) {
    if !amount.is_finite() || amount <= 0.0 {
        return;
    }
    for y in 0..m.h {
        for x in 0..m.w {
            let v = &mut m.v[y * m.w + x];
            if *v <= 0.0 {
                continue;
            }
            let n = hash_noise(i64::from(x0 + x as i32), i64::from(y0 + y as i32));
            if *v >= 0.95 {
                *v = (*v * (1.0 + (n - 0.5) * 2.0 * amount)).clamp(0.0, 1.0);
                continue;
            }
            let kill = (amount * (1.0 - *v) * (0.22 + 0.024 / *v)).min(1.0);
            if n < kill {
                *v = 0.0;
            } else {
                *v = (*v * (1.0 + 2.0 * amount * n)).clamp(0.0, 1.0);
            }
        }
    }
}

fn apply_contour(m: Map, c: &Contour) -> Map {
    match contour_lut(c) {
        None => m,
        Some(l) => m.map(|v| lut_at(&l, v)),
    }
}

pub(super) fn rgb(c: &photocraft_color::Color) -> [f32; 3] {
    c.to_rgb()
}

/// Offset of an effect lit from `angle` at `distance` (shadow falls away from
/// the light), rounded to whole pixels as Photoshop does.
pub(super) fn offset(angle: f32, distance: f32) -> (f32, f32) {
    let a = angle.to_radians();
    ((-a.cos() * distance).round(), (a.sin() * distance).round())
}

/// Whether an effect's Anti-aliased checkbox moves its source map: only for the contour the
/// reference application was measured with. #14934 (Inner Shadow) and #14951 (Outer Glow) both
/// measure Size 10 with the Gaussian contour and leave Anti-aliased with any other contour
/// unmeasured, so every other contour keeps today's map bit-for-bit. The built-in Gaussian preset
/// carries that name from the Contour picker and from a PSD import; an edited curve becomes
/// "Custom" and keeps today's map. Public because the GPU map program asks for the same rule, so
/// both compositors take the offset or neither does.
pub fn anti_aliased_contour(c: &Contour) -> bool {
    matches!(c, Contour::Custom { name, .. } if name.eq_ignore_ascii_case("Gaussian"))
}

/// Whether Choke / Spread `spread` of a `size` px soft effect leaves the map both issues measured:
/// one the two compositors build alike, and one whose edge is soft at all. `spread_split` splits
/// the Size into a dilation radius and a blur width, and both neighbours of the measured split are
/// degeneracies of that split rather than a guess about an unmeasured picture:
/// - a radius above 0 makes the CPU recompute its chamfer distance on the offset map
///   (`blur::dilate`), while the GPU dilates with a distance field of the unshifted shape shifted
///   by whole pixels only (`fx::builders::spread_blur`), so the two compositors part by exactly
///   the fraction of a pixel the offset adds. Keep those on today's map.
/// - a blur width of 1 or less is the identity (`blur::tent` returns at once, because
///   `tent_kernel(1).0 == 0`), and with the radius at 0 nothing else softens the edge either: at
///   Size 1, or at Size 2 with half Choke / Spread, the source offset would be the whole map -
///   coverage on the bottom and right inner edges of an Inner Shadow and one glowing line outside
///   the top and left of an Outer Glow, which no measurement shows.
///
/// Radius 0 with a wider blur is the map both issues measured, whatever the Size: the rule is in
/// the inputs, not in the measured documents' Size 10.
fn anti_aliased_geometry(size: f32, spread: f32) -> bool {
    let (r, bw) = spread_split(size, spread);
    r <= 0.0 && bw > 1.0
}

/// The sub-pixel offset towards the top-left that an anti-aliased effect builds its map from,
/// added to the whole-pixel light offset. Both measured tables sit on a third of a pixel: with the
/// flag on, the Outer Glow reaches a pixel further at the top and left (its reported bounds grow
/// there) and a pixel less at the bottom and right, and the Inner Shadow is weaker at the top and
/// left edge and stronger at the bottom and right. Half a pixel overshoots (it puts the Inner
/// Shadow 5 levels and the Outer Glow 15 levels off the measured profiles); a third lands the
/// Inner Shadow within 1.4 levels of every measured pixel, and the glow within 4.6 at four
/// samples of eighteen and within 3 at the rest, which is where today's off-path profile already
/// sits from the reference. *Why* the two pairs of edges differ is not measured, so this
/// reproduces both profiles instead of guessing a rule for the unmeasured cases. The GPU map
/// program adds the same offset to its shift stage, so both compositors build the same geometry.
/// Only the configuration the issues measured takes it: the Gaussian contour
/// (`anti_aliased_contour`) with a Size and Choke / Spread `anti_aliased_geometry` allows, so the
/// offset is neither keyed to the measured Size nor applied to a map the two compositors build
/// differently. Every other neighbour keeps today's map bit-for-bit.
pub fn aa_shift(on: bool, c: &Contour, size: f32, spread: f32) -> f32 {
    if on && anti_aliased_contour(c) && anti_aliased_geometry(size, spread) { -1.0 / 3.0 } else { 0.0 }
}

/// The sub-pixel offset an Anti-aliased Satin builds both of its shifted copies from (#14984):
/// the same third of a pixel towards the top-left as `aa_shift`, which moves the whole satin
/// pattern while keeping its Distance. The reference application was measured with the Gaussian
/// and the Ring contour (both bands move up: the top band lighter at its inner end, the bottom band
/// darker) and with Linear (no change at all, which `satin_lut`'s identity makes a non-event
/// anyway, so it keeps today's map bit-for-bit); every other contour, and a Size whose blur is the
/// identity (`anti_aliased_geometry` with no spread: Size 0, and Size 1, which has its own measured
/// kernel, #14983), keeps today's map. Public because the GPU satin builder asks the same rule.
pub fn satin_aa_shift(on: bool, c: &Contour, size: f32) -> f32 {
    let measured = matches!(c, Contour::Custom { name, .. } if name.eq_ignore_ascii_case("Gaussian") || name.eq_ignore_ascii_case("Ring"));
    if on && measured && anti_aliased_geometry(size, 0.0) { -1.0 / 3.0 } else { 0.0 }
}

/// The lengths a 100 % gradient at `angle` spans in a `w` × `h` frame: the chord (Linear and
/// Reflected) and the ellipse-norm length (Radial, Angle, Diamond; its half is the radius).
pub fn gradient_units(angle: f32, w: f32, h: f32) -> (f32, f32) {
    let (s, c) = angle.to_radians().sin_cos();
    // Gradient length: the bounds' extent along the angle as an ellipse
    // norm (a unit gradient scaled to the bounds); fitted on psd-tools
    // gradient-styles.psd (cached Photoshop renderings of every style).
    let len = ((c * w).powi(2) + (s * h).powi(2)).sqrt().max(1.0);
    // Linear / Reflected span the chord of the bounds through their centre along the angle:
    // min(w / |cos|, h / |sin|). A 45° gradient on a 29 px square runs 41 px (psd-tools
    // shape-fx2), an 87° one on a 600 × 60 text line 60 px (layer_effects); axis-aligned angles
    // span the width / height.
    let chord = (w / c.abs().max(1e-6)).min(h / s.abs().max(1e-6)).max(1.0);
    (chord, len)
}

/// Gradient parameter `t` in `0..=1` for pixel centre `(x, y)` inside `bounds`.
#[allow(clippy::too_many_arguments)]
pub fn gradient_t(style: GradientStyle, angle: f32, scale: f32, reverse: bool, offset: (f32, f32), bounds: Rect, x: f32, y: f32) -> f32 {
    let w = bounds.width().max(1) as f32;
    let h = bounds.height().max(1) as f32;
    let cx = bounds.x0 as f32 + w / 2.0 + offset.0 * w;
    let cy = bounds.y0 as f32 + h / 2.0 + offset.1 * h;
    let (s, c) = angle.to_radians().sin_cos();
    let (dx, dy) = (x - cx, y - cy);
    // Distance along the gradient direction (y axis points down).
    let along = dx * c - dy * s;
    let across = dx * s + dy * c;
    let (chord, len) = gradient_units(angle, w, h);
    let (chord, len) = (chord * scale.max(1e-3), len * scale.max(1e-3));
    // Linear / Reflected sample the pixel's top-left corner, half a pixel before its centre
    // (with the whole-pixel end points of `fill_layout`: layer_effects' overlay 5.8 → 1.8/255,
    // shape-fx2 2.8 → 1.1/255, gradient-fill.psd 1.9 → 0.5/255).
    let corner = 0.5 * (c - s);
    let mut t = match style {
        // Shape Burst follows a stroke's outline ([`shape_burst_t`]); anywhere else it reads as Linear.
        GradientStyle::Linear | GradientStyle::ShapeBurst => (along - corner) / chord + 0.5,
        GradientStyle::Reflected => ((along - corner) / (chord / 2.0)).abs(),
        GradientStyle::Radial => (dx * dx + dy * dy).sqrt() / (len / 2.0),
        GradientStyle::Diamond => (along.abs() + across.abs()) / (len / 2.0),
        // Clockwise sweep starting at the gradient angle.
        GradientStyle::Angle => ((angle.to_radians() - (-dy).atan2(dx)) / std::f32::consts::TAU).rem_euclid(1.0),
    };
    t = t.clamp(0.0, 1.0);
    if reverse { 1.0 - t } else { t }
}

/// Shape Burst's gradient position against the distance `e` from a stroke's outer border, as
/// (`e` / stroke width, `t` in 1/255): measured with a black-to-white 20 px stroke on a
/// 150 px-tall layer, in the flattened image over the 128 grey Background (#14999). Outside and
/// Inside strokes share the first table (tops 0 6 27 53 79 106 136 168 200 230 outside, 0 6 26 51
/// 78 105 134 167 199 229 inside, at 2 px steps); the gradient is slower than a straight ramp
/// near the outer border and a little faster after the middle.
const BURST_RUN: [(f32, f32); 20] = [
    (0.5, 0.0),
    (1.5, 2.0),
    (2.5, 6.0),
    (3.5, 16.0),
    (4.5, 27.0),
    (5.5, 39.0),
    (6.5, 53.0),
    (7.5, 66.0),
    (8.5, 79.0),
    (9.5, 93.0),
    (10.5, 106.0),
    (11.5, 121.0),
    (12.5, 136.0),
    (13.5, 152.0),
    (14.5, 168.0),
    (15.5, 184.0),
    (16.5, 200.0),
    (17.5, 215.0),
    (18.5, 230.0),
    (19.5, 243.0),
];

/// The Center position's half: each side runs from its own outer border (the stroke's outer
/// border outside the layer, the inner border inside it) to the layer edge, and ends near a third
/// of the gradient there (86 at 9.5 px of a 20 px stroke, both sides).
const BURST_CENTER: [(f32, f32); 10] =
    [(0.5, 0.0), (1.5, 1.0), (2.5, 5.0), (3.5, 14.0), (4.5, 24.0), (5.5, 36.0), (6.5, 48.0), (7.5, 60.0), (8.5, 74.0), (9.5, 86.0)];

/// Gradient position `t` (`0..=1`) of a Shape Burst stroke `e` px from its outer border (for a
/// Center stroke, from the nearer of its two borders), in a stroke `width` px wide. The measured
/// 20 px profile scales with the width; other widths are not measured. A border pixel reads 0.
pub fn shape_burst_t(e: f32, width: f32, center: bool) -> f32 {
    let (table, unit): (&[(f32, f32)], f32) = if center { (&BURST_CENTER, 20.0) } else { (&BURST_RUN, 20.0) };
    let at = (e / width.max(1e-3) * unit).clamp(0.0, f32::MAX);
    let t = match table.iter().position(|&(x, _)| x >= at) {
        Some(0) => table[0].1,
        Some(i) => {
            let ((x0, y0), (x1, y1)) = (table[i - 1], table[i]);
            y0 + (y1 - y0) * (at - x0) / (x1 - x0)
        }
        // Past the last measured pixel: carry on at the last slope.
        None => {
            let ((x0, y0), (x1, y1)) = (table[table.len() - 2], table[table.len() - 1]);
            y1 + (y1 - y0) * (at - x1) / (x1 - x0)
        }
    };
    (t / 255.0).clamp(0.0, 1.0)
}

/// Paints gradient `g` through coverage `m`, sampling the position only at covered pixels.
pub(super) fn paint_burst(dst: &mut Buffer, m: &Map, g: &Gradient, position: impl Fn(usize) -> f32, blend: BlendMode, opacity: f32) {
    let prepared = PreparedGradient::new(g);
    paint(
        dst,
        m,
        |i| {
            let t = position(i);
            prepared.sample(if g.reverse { 1.0 - t } else { t })
        },
        blend,
        opacity,
    );
}

/// Samples colour and opacity stops at `t`.
pub fn sample_gradient(g: &Gradient, t: f32) -> [f32; 4] {
    PreparedGradient::new(g).sample(t)
}

// Prepared only for one paint call: CMYK conversions must use that call's active profile.
struct PreparedGradient {
    color: Vec<(f32, [f32; 3])>,
    opacity: Vec<(f32, [f32; 3])>,
}

impl PreparedGradient {
    fn new(g: &Gradient) -> Self {
        let mut color: Vec<_> = g.stops.iter().map(|(p, c)| (*p, rgb(c))).collect();
        color.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut opacity: Vec<_> = g.opacity_stops.iter().map(|(p, a)| (*p, [*a; 3])).collect();
        opacity.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { color, opacity }
    }

    fn sample(&self, t: f32) -> [f32; 4] {
        let color = sample_stops(&self.color, t);
        let alpha = if self.opacity.is_empty() { 1.0 } else { sample_stops(&self.opacity, t)[0] };
        [color[0], color[1], color[2], alpha]
    }
}

fn sample_stops(stops: &[(f32, [f32; 3])], t: f32) -> [f32; 3] {
    match stops {
        [] => [t; 3],
        [s] => s.1,
        _ => {
            if t <= stops[0].0 {
                return stops[0].1;
            }
            // Sorted in `new`: bisect rather than scan the stops for every covered pixel.
            let j = stops.partition_point(|s| s.0 < t);
            // j == 0 for a NaN position: the last stop, as a scan gave.
            if j >= stops.len() || j == 0 {
                return stops[stops.len() - 1].1;
            }
            let (a, b) = (&stops[j - 1], &stops[j]);
            let k = if b.0 > a.0 { (t - a.0) / (b.0 - a.0) } else { 0.0 };
            std::array::from_fn(|i| a.1[i] + (b.1[i] - a.1[i]) * k)
        }
    }
}

/// Composite `color × coverage` into `dst` (both over the same rectangle).
fn paint(dst: &mut Buffer, m: &Map, color: impl Fn(usize) -> [f32; 4], blend: BlendMode, opacity: f32) {
    let (x0, y0, w) = (i64::from(dst.rect.x0), i64::from(dst.rect.y0), (dst.rect.width().max(1)) as usize);
    for (i, p) in dst.px.iter_mut().enumerate() {
        let a = m.v[i] * opacity;
        if a <= 0.0 {
            continue;
        }
        let c = color(i);
        if blend == BlendMode::Dissolve {
            if dissolves_in(x0 + (i % w) as i64, y0 + (i / w) as i64, c[3] * a) {
                *p = psblend::composite(BlendMode::Normal, *p, [c[0], c[1], c[2], 1.0], 1.0);
            }
            continue;
        }
        *p = psblend::composite(blend, *p, [c[0], c[1], c[2], c[3] * a], 1.0);
    }
}

/// Whether `e` paints anything in Dissolve mode.
pub(super) fn dissolves(e: &Effect) -> bool {
    let d = |m: BlendMode| m == BlendMode::Dissolve;
    match e {
        Effect::DropShadow(s) | Effect::InnerShadow(s) => d(s.common.blend),
        Effect::OuterGlow(g) | Effect::InnerGlow(g) => d(g.common.blend),
        Effect::Stroke(s) => d(s.common.blend),
        Effect::ColorOverlay { common, .. } | Effect::GradientOverlay { common, .. } | Effect::PatternOverlay { common, .. } => d(common.blend),
        Effect::Satin(s) => d(s.common.blend),
        Effect::BevelEmboss(b) => d(b.highlight.blend) || d(b.shadow.blend),
    }
}

/// Dissolve on an effect (#6995): a pixel takes the effect fully or not at all, with probability
/// `coverage`, picked by the same document-coordinate noise as a Dissolve layer. A soft glow or
/// shadow turns into scattered speckle instead of a smooth falloff.
pub(super) fn dissolves_in(x: i64, y: i64, coverage: f32) -> bool {
    hash_noise(x, y) < coverage
}

pub(super) fn paint_color(dst: &mut Buffer, m: &Map, c: [f32; 3], blend: BlendMode, opacity: f32) {
    paint(dst, m, |_| [c[0], c[1], c[2], 1.0], blend, opacity);
}

/// Spread / choke of a soft effect: (dilation radius, blur width). The dilation is whole pixels
/// (`size × spread` rounded: a 2 % spread of a 5 px shadow doesn't grow it at all), the blur
/// keeps `size × (1 − spread)` (ag-psd effects 10.6 → 3.8 % of pixels off).
pub fn spread_split(size: f32, spread: f32) -> (f32, f32) {
    ((size * spread).round(), size * (1.0 - spread))
}

pub(super) fn shadow_map(shape: &Map, s: &Shadow, light: &GlobalLight, inner: bool, origin: (i32, i32)) -> Map {
    let angle = if s.use_global_light { light.angle } else { s.angle };
    let (dx, dy) = offset(angle, s.distance);
    // #14934 (Inner Shadow) and #14881 (Drop Shadow): an Anti-aliased shadow builds its map from
    // the shape off-centre (`aa_shift`); both measured the same third of a pixel. `aa_shift`
    // leaves every Choke / Spread that dilates and every Size whose blur is the identity.
    let aa = aa_shift(s.anti_alias, &s.contour, s.size, s.spread);
    let src = if inner { shape.clone().map(|a| 1.0 - a) } else { shape.clone() };
    let mut m = src.shifted(dx + aa, dy + aa, if inner { 1.0 } else { 0.0 });
    let (r, bw) = spread_split(s.size, s.spread);
    m = dilate(&m, r);
    if inner && s.size == 1.0 && s.spread == 0.0 {
        // #14933: a Size 1 inner shadow with Choke 0. At that width the box blur is the identity
        // (`box_width` floors it at 1 px), so the map keeps the hard inverted alpha and the clip to
        // the layer below removes the shadow completely. The reference application keeps a
        // quarter-strength shadow on the first pixel inside every edge: `SIZE_ONE_TAPS`.
        size_one_blur(&mut m);
    } else {
        blur(&mut m, bw);
    }
    let mut m = apply_contour(m, &s.contour);
    noise(&mut m, s.noise, origin.0, origin.1);
    if inner {
        for (v, a) in m.v.iter_mut().zip(&shape.v) {
            *v *= a;
        }
    }
    m
}

pub(super) fn glow_map(shape: &Map, g: &Glow, inner: bool, origin: (i32, i32)) -> Map {
    // An inner glow is built from the edge inwards; a centre-source glow is its inverse, taken
    // after the contour and Range (Photoshop 27.11, measured: the centre glow is exactly
    // 1 − the edge glow, for both techniques).
    let src = if inner { shape.clone().map(|a| 1.0 - a) } else { shape.clone() };
    let mut m = match g.technique {
        GlowTechnique::Softer if inner && g.source == GlowSource::Edge && g.size == 1.0 && g.spread == 0.0 => {
            // A width-one box blur leaves no coverage inside the edge. The Size 1 taps
            // put quarter coverage on the first pixel, which Range 50% doubles (#14924).
            let mut m = src;
            super::blur::size_one_blur(&mut m);
            m
        }
        GlowTechnique::Precise => {
            // Coverage falls linearly from 0.5 at the edge to 0 at `size + 1` px (centre to
            // centre), solid within the spread / choke: after the default 50 % Range that is
            // Photoshop's 1 − D / (size + 1) beyond the solid part (measured: outer and inner,
            // sizes 10 and 20, spread 0 and 40 %, choke 0 and 30 %: within 1 level; other Range
            // values are unmeasured). The distances here are 0.5 px short of centre to centre.
            let d = if inner { dist_inside(shape) } else { dist_outside(&src) };
            let solid = g.size * g.spread;
            let soft = (g.size + 1.0 - solid).max(1e-3);
            let mut m = Map::new(shape.w, shape.h, 0.0);
            for (o, d) in m.v.iter_mut().zip(d) {
                let d = d + 0.5;
                *o = if d <= solid { 1.0 } else { 0.5 * (1.0 - (d - solid) / soft).clamp(0.0, 1.0) };
            }
            m
        }
        GlowTechnique::Softer => {
            let (r, bw) = spread_split(g.size, g.spread);
            let mut m = dilate(&src, r);
            if !inner && g.size == 1.0 && g.spread == 0.0 {
                // #14950: a Size 1 outer glow with Spread 0. At that width the box blur is the
                // identity (`box_width` floors it at 1 px), so the glow stays the hard layer alpha
                // and no coverage ever reaches past the edge. The reference application puts half a
                // glow on the first pixel outside every edge: `SIZE_ONE_TAPS`, whose ¼ coverage the
                // Range 50 % LUT doubles to ½. Inner glows (#14924) and a spread or choked Size 1
                // keep today's map.
                size_one_blur(&mut m);
            } else {
                blur(&mut m, bw);
            }
            m
        }
    };
    m = apply_lut(m, glow_paint_lut(g, inner));
    if inner && g.source == GlowSource::Center {
        m = m.map(|v| 1.0 - v);
    }
    // #14926: an Inner Glow scatters harder at mid Noise than the shared law gives (measured
    // band: Noise 50 leaves 343 of 1620 px without glow, Noise 100 490). The square root keeps
    // Noise 0 and Noise 100 where they are and lifts Noise 50 to the law's 0.71 (about 340 px).
    // Only the measured Softer, Edge-sourced case; Centre and Precise keep the shared law.
    let measured = inner && g.technique == GlowTechnique::Softer && g.source == GlowSource::Edge;
    let amount = if measured && g.noise > 0.0 { g.noise.sqrt() } else { g.noise };
    noise(&mut m, amount, origin.0, origin.1);
    if inner {
        for (v, a) in m.v.iter_mut().zip(&shape.v) {
            *v *= a;
        }
    }
    m
}

/// Paints a pattern (looked up in `patterns`) through coverage `m`; missing patterns paint nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn paint_pattern(
    dst: &mut Buffer,
    m: &Map,
    patterns: &PreparedPatterns<'_>,
    name: &str,
    id: &str,
    place: Placement,
    big: Rect,
    blend: BlendMode,
    opacity: f32,
) {
    let Some(tile) = patterns.get(id, name) else { return };
    let w = big.width() as usize;
    paint(
        dst,
        m,
        |i| {
            let (x, y) = (f64::from(big.x0 + (i % w) as i32) + 0.5, f64::from(big.y0 + (i / w) as i32) + 0.5);
            tile.sample_area(&place, x, y)
        },
        blend,
        opacity,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn paint_fx(
    dst: &mut Buffer,
    m: &Map,
    p: &FxPaint,
    shape_bounds: Rect,
    anchor: (f64, f64),
    big: Rect,
    blend: BlendMode,
    opacity: f32,
    patterns: &PreparedPatterns<'_>,
) {
    match p {
        FxPaint::Color(c) => paint_color(dst, m, rgb(c), blend, opacity),
        FxPaint::Gradient(g) => {
            let prepared = PreparedGradient::new(g);
            let (angle, scale, offset) = crate::fill_layout::gradient_layout(g.style, g.angle, g.scale, g.offset, shape_bounds);
            let w = big.width() as usize;
            paint(
                dst,
                m,
                |i| {
                    let (x, y) = ((big.x0 + (i % w) as i32) as f32 + 0.5, (big.y0 + (i / w) as i32) as f32 + 0.5);
                    prepared.sample(gradient_t(g.style, angle, scale, g.reverse, offset, shape_bounds, x, y))
                },
                blend,
                opacity,
            )
        }
        FxPaint::Pattern { name, id, scale } => {
            paint_pattern(dst, m, patterns, name, id, Placement::anchored(anchor, true, (0.0, 0.0), *scale, 0.0), big, blend, opacity)
        }
    }
}

/// The opacity gain of a gradient glow: it is opaque from strength `range²` on (see [`paint_glow`]).
pub fn glow_gradient_gain(range: f32) -> f32 {
    let r = if range.is_finite() { range.clamp(0.01, 1.0) } else { 1.0 };
    1.0 / (r * r)
}

/// A glow's paint over its map `m`. A gradient runs along the glow rather than across the
/// canvas: Photoshop colours the glow where its (ranged, contoured) strength is `v` with the
/// gradient at `1 - v`, so the first stop hugs the edge, and the glow is opaque from `v = range²`
/// on (photoshop corpus outer-glow-gradient.psd: 1.4/255 mean, against bands across the canvas;
/// psd-tools layer_params.psd). Glows have no gradient angle, style or Reverse.
#[allow(clippy::too_many_arguments)]
pub(super) fn paint_glow(dst: &mut Buffer, m: &Map, g: &Glow, shape_bounds: Rect, anchor: (f64, f64), big: Rect, patterns: &PreparedPatterns<'_>) {
    let FxPaint::Gradient(gradient) = &g.paint else {
        return paint_fx(dst, m, &g.paint, shape_bounds, anchor, big, g.common.blend, g.common.opacity, patterns);
    };
    let prepared = PreparedGradient::new(gradient);
    let gain = glow_gradient_gain(g.range);
    let strength = Map { w: m.w, h: m.h, v: m.v.iter().map(|v| (v * gain).min(1.0)).collect() };
    paint(dst, &strength, |i| prepared.sample(1.0 - m.v.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0)), g.common.blend, g.common.opacity);
}
