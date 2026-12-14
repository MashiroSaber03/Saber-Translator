//! Dab rasterisation and stroke compositing.
//!
//! A stroke paints into a sparse, tiled *stroke buffer* (coverage plus, with Color Dynamics, a
//! premultiplied colour), exactly like a private stroke layer: dabs build up with flow up to their
//! opacity ceiling, stroke-level masks (Dual Brush, Texture) apply when the buffer is composited,
//! and the whole buffer composites onto the pre-stroke pixels at the stroke opacity. Because the
//! buffer is sparse and compositing always starts from the pre-stroke pixels, strokes can be fed in
//! chunks and re-composited incrementally for interactive painting (see [`StrokeRenderer`]).

use std::collections::HashSet;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use photocraft_color::{BlendMode, ColorMode, PixelFormat, SampleType};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba_into, to_rgba};

use crate::brush::{BrushSettings, MaskMode, Pattern, TipShape};
use crate::dynamics::{DabGenerator, grid_cell, pencil_pressure_floor_applies, pencil_pressure_minimum};
use crate::retouch::{Footprint, alpha_index, over_native};
use crate::rng::hash2;
use crate::tile::{Mips, PatternImage};
use crate::{Dab, StrokePoint, TipProfile};

/// Salt of the 8-bit dither's per-pixel noise.
const DITHER_SALT: u64 = 0x0000_6469_7468_6572;

/// Before a stroke's result is quantised to 8 bits, offset every channel of the pixel by the same
/// deterministic noise of under half a level, so fractional values round up or down in proportion
/// (a soft, low-flow stroke's fine gradient survives as grain instead of bands). A value already on
/// an 8-bit level still rounds back to itself, and because the noise depends only on the pixel's
/// position, the live preview, the commit and a replay all agree.
#[inline]
fn dither8(px: &mut [f32], x: i32, y: i32) {
    let d = (hash2(x, y, DITHER_SALT) - 0.5) / 255.0;
    for v in px.iter_mut() {
        *v += d;
    }
}

/// Edge of a stroke-buffer tile.
pub const COV_TILE: i32 = 64;

/// Work on at least this many pixels runs in parallel (rows of a dab, tiles of a stroke): below
/// it the threads cost more than they save. A large soft tip is tens of megapixels per dab, and
/// every stage of it is independent per row or tile, so the pixels come out the same.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const DEFAULT_PARALLEL_MIN_PIXELS: usize = 256 * 256;

/// The general loop (sampled tips, noise, textures, wet edges) reaches the thread pool at a quarter
/// of the pixels: at about 9-12 ns a pixel, threads already halve a dab of 16,000 pixels or more.
#[cfg(not(target_arch = "wasm32"))]
const GENERAL_LOOP_COST: usize = 4;

/// The threshold in use: [`DEFAULT_PARALLEL_MIN_PIXELS`] (tests move it).
#[cfg(not(target_arch = "wasm32"))]
static PARALLEL_MIN_PIXELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(DEFAULT_PARALLEL_MIN_PIXELS);

/// Whether `pixels` of independent work are worth the thread pool (the web has none: there every
/// stage takes its serial path).
#[cfg(not(target_arch = "wasm32"))]
fn parallel(pixels: usize) -> bool {
    pixels >= PARALLEL_MIN_PIXELS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tests: the pixel count from which work runs in parallel (`usize::MAX` keeps everything serial).
/// The static is process-wide, so brush tests on other threads see the change too; that is
/// harmless, because every stage gives the same pixels serially and in parallel (the point of
/// the test that uses this), so no test can tell which way it ran.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn set_parallel_min_pixels(n: usize) {
    PARALLEL_MIN_PIXELS.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// `f` over `items`, in parallel when `pixels` are worth it.
fn for_each_item<T: Send>(items: &mut [T], pixels: usize, f: impl Fn(&mut T) + Sync) {
    #[cfg(not(target_arch = "wasm32"))]
    if parallel(pixels) {
        use rayon::prelude::*;
        items.par_iter_mut().for_each(&f);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = pixels;
    items.iter_mut().for_each(&f);
}

/// `f` over `items`, collecting its results in order, in parallel when `pixels` are worth it.
fn map_items<T: Sync, R: Send>(items: &[T], pixels: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    #[cfg(not(target_arch = "wasm32"))]
    if parallel(pixels) {
        use rayon::prelude::*;
        return items.par_iter().map(&f).collect();
    }
    #[cfg(target_arch = "wasm32")]
    let _ = pixels;
    items.iter().map(&f).collect()
}
// Tests: scan every pixel of a sampled dab's square on this thread, as before rows were cut to
// the tip's run (`GeneralTip::sampled_run`).
#[cfg(test)]
thread_local! {
    pub(crate) static FULL_SCAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Computed tips with a smaller radius (in pixels) are rasterised by area, not at pixel centres.
const SMALL_TIP_RADIUS: f32 = 3.0;
/// Sub-pixel sample offsets (a 4×4 grid) for the area coverage of small tips.
const SUBPIXEL: [f32; 4] = [-0.375, -0.125, 0.125, 0.375];
const NOISE_SALT: u64 = 0x006E_6F69_7365;

#[inline]
/// Where an aliased (Pencil) dab of `diameter` pixels centred near (`x`, `y`) lands on the pixel
/// grid: the centre of the pixel holding the point for odd diameters, the nearest pixel corner
/// for even ones. Its footprint is then a whole-pixel block around that point, the same square
/// the Pencil cursor shows ([`grid_square`]).
pub fn grid_center(x: f64, y: f64, diameter: f32) -> (f32, f32) {
    let n = if diameter.is_finite() { diameter.round().max(1.0) as i64 } else { 1 };
    let snap = |v: f64| if n % 2 == 1 { grid_cell(v, 0.5) } else { v.round() };
    (snap(x) as f32, snap(y) as f32)
}

/// An enlarged thin ellipse can have an even major diameter but an odd minor one. Snap each
/// rotated extent independently so the old circular anchoring cannot leave every pixel outside.
/// Brush Projection retains its existing center: these extents do not include its compression.
fn aliased_dab_center(d: &Dab, enlarged: bool) -> (f32, f32) {
    if !enlarged || d.roundness >= 1.0 || d.radius <= 0.0 || d.proj_scale < 0.999 {
        return grid_center(d.center.x, d.center.y, 2.0 * d.radius);
    }
    let ro = d.roundness.max(0.5 / d.radius).min(1.0);
    let (sn, cs) = d.angle.sin_cos();
    let width = 2.0 * d.radius * cs.hypot(ro * sn);
    let height = 2.0 * d.radius * sn.hypot(ro * cs);
    (grid_center(d.center.x, d.center.y, width).0, grid_center(d.center.x, d.center.y, height).1)
}

/// The measured F32 shrink must not remove a qualifying low-pressure minimum at or just
/// above the floor. Half/full pressure retains the existing measured float-tip behavior.
fn float_radius_with_pencil_minimum(b: &BrushSettings, d: &Dab) -> Option<f32> {
    let adjusted = float_aliased_radius(d.radius)?;
    let loses_minimum = d.pressure < 0.5 && pencil_pressure_minimum(b).is_some_and(|minimum| d.radius >= minimum * 0.5 && adjusted < minimum * 0.5);
    (!loses_minimum).then_some(adjusted)
}

/// The whole-pixel square `[x0, y0, x1, y1]` an aliased dab of `diameter` pixels at (`x`, `y`)
/// can touch (see [`grid_center`]): the Pencil's cursor.
pub fn grid_square(x: f64, y: f64, diameter: f32) -> [f64; 4] {
    let n = if diameter.is_finite() { f64::from(diameter.round().clamp(1.0, 100_000.0)) } else { 1.0 };
    let (cx, cy) = grid_center(x, y, n as f32);
    let h = n / 2.0;
    [f64::from(cx) - h, f64::from(cy) - h, f64::from(cx) + h, f64::from(cy) + h]
}

/// The whole-pixel square `[x0, y0, x1, y1]` the Eraser's Block covers with the pointer at
/// (`x`, `y`), for a block `edge` of 16 screen pixels in document pixels (`16 / zoom`, not
/// rounded): the 16 screen pixels from 7 before the pointer's to 8 after it, so its edges lie
/// `7 / 16` of the edge before the pointer and `9 / 16` after it, each rounded to the nearest
/// pixel edge on its own (#17667). Its width then follows the pointer's sub-pixel position where
/// `edge` is not whole (5 or 6 pixels at 300 %). Never less than one pixel.
pub fn block_square(x: f64, y: f64, edge: f32) -> [f64; 4] {
    let e = if edge.is_finite() { f64::from(edge).clamp(1.0, 100_000.0) } else { 1.0 };
    let (before, after) = (e * 7.0 / 16.0, e * 9.0 / 16.0);
    let span = |v: f64| {
        let lo = grid_cell(v - before, 0.0);
        (lo, grid_cell(v + after, 0.0).max(lo + 1.0))
    };
    let ((x0, x1), (y0, y1)) = (span(x), span(y));
    [x0, y0, x1, y1]
}

/// The tip sizes (diameters) the reference's 32-bit aliased round tip was measured at (#17560).
const FLOAT_ALIASED_MEASURED: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 9.0, 13.0, 21.0, 50.0];

/// The radius of the aliased (Pencil) round tip of `radius` in a 32-bit RGB or Grayscale
/// document: two and a half pixels less, never below 0. A pixel is painted when its centre lies
/// within it of the dab's [`grid_center`], so sizes 2 and 4 paint nothing, 1 and 3 one pixel,
/// 9 a 5 px disc and 50 a 44 px one, as the reference measures (#17560). Only the measured sizes
/// get it: any other size returns `None` and keeps the 8 and 16-bit radius.
pub fn float_aliased_radius(radius: f32) -> Option<f32> {
    let measured = radius.is_finite() && FLOAT_ALIASED_MEASURED.iter().any(|s| (2.0 * radius - s).abs() < 1e-3);
    measured.then(|| (radius - 2.5).max(0.0))
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Apply Wet Edges at the nearest-dab depth (0 at the centre, 1 at the rim). `hardness` is the plain round tip's
/// ([`BrushContext::wet_hardness`]), and `None` keeps the profile of the other tips. The measured hard and soft
/// curves are the ends; a hardness between them blends the two, so no step of Size or Hardness jumps.
#[inline]
fn wet_coverage(coverage: f32, rn: f32, hardness: Option<f32>) -> f32 {
    let Some(hardness) = hardness else { return coverage * (0.5 + 0.5 * smoothstep(0.5, 1.0, rn)) };
    let r = rn.clamp(0.0, 1.0);
    let hard = 0.59 + 0.14 * smoothstep(0.8, 1.0, r);
    let r2 = r * r;
    let soft = (0.59 + 0.3 * r2 + 2.5 * r2 * r2).min(1.5);
    (coverage * (soft + (hard - soft) * hardness)).min(1.0)
}

/// Combine brush coverage `v` with a mask value `t` (texture/dual tip) at `depth`.
/// Every mode maps `v = 0` to 0 (a mask never adds paint where the brush has none).
pub fn mask_combine(mode: MaskMode, v: f32, t: f32, d: f32) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    let lerp = |a: f32, b: f32| a + (b - a) * d;
    let r = match mode {
        MaskMode::Multiply => v * (1.0 - d + d * t),
        MaskMode::Subtract => (v - d * (1.0 - t)).max(0.0),
        MaskMode::Darken => v.min(1.0 - d + d * t),
        MaskMode::Overlay => {
            let o = if v < 0.5 { 2.0 * v * t } else { 1.0 - 2.0 * (1.0 - v) * (1.0 - t) };
            lerp(v, o)
        }
        MaskMode::ColorDodge => lerp(v, (v / (1.0 - t).max(1e-3)).min(1.0)),
        MaskMode::ColorBurn => lerp(v, 1.0 - ((1.0 - v) / t.max(1e-3)).min(1.0)),
        MaskMode::LinearBurn => lerp(v, (v + t - 1.0).max(0.0)),
        MaskMode::HardMix => lerp(v, if v + t > 1.0 { 1.0 } else { 0.0 }),
        MaskMode::LinearHeight => v * ((t - (1.0 - d * v)) * 4.0 + 0.5).clamp(0.0, 1.0),
        MaskMode::Height => {
            if t >= 1.0 - d * v {
                v
            } else {
                0.0
            }
        }
    };
    r.clamp(0.0, 1.0)
}

/// Combine stroke coverage `v` with the Dual Brush tip's coverage `t` (Brush Settings › Dual
/// Brush). Where it differs from [`mask_combine`] it follows the reference application as measured
/// on a stroke through a soft dual tip (#17315):
/// - Hard Mix keeps a fully covered pixel even where the dual tip is absent, so a hard main dab
///   stays solid.
/// - Linear Height shows the main tip at twice its coverage, less a small dip where the dual tip's
///   edge crosses a soft main tip; a hard main dab stays solid.
fn dual_combine(mode: MaskMode, v: f32, t: f32) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    match mode {
        MaskMode::HardMix => {
            if v + t >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
        MaskMode::LinearHeight => ((2.0 * v).min(1.0) - t * (1.0 - t) * (1.0 - v).max(0.0).sqrt()).clamp(0.0, 1.0),
        _ => mask_combine(mode, v, t, 1.0),
    }
}

/// How far a Height-mode dab at full depth and coverage reaches into the pattern, in pattern
/// ranges (measured against Photoshop, #3340).
const HEIGHT_REACH: f32 = 12.0;

/// Combine brush coverage `v` with a Texture pattern value `t` at `depth` (Brush Settings ›
/// Texture). Where it differs from [`mask_combine`] it follows
/// Photoshop as measured with single dabs over a grey ramp (#3340):
/// - Subtract takes `depth × t` away, so a white pattern removes the most paint.
/// - Color Dodge and Color Burn move the pattern toward their neutral colour as depth falls.
/// - Height treats the pattern as a height field the brush presses into: the paint reaches
///   `12 × depth × v` and fills whatever lies below that, so a low depth paints only the dark
///   valleys, from about 17 % the whole pattern is under the paint, and a brighter pattern
///   takes paint away.
/// - Linear Height is Height, but where the reach stays below the top of the pattern the paint
///   fades with the pattern instead of being cut off.
pub fn texture_combine(mode: MaskMode, v: f32, t: f32, d: f32) -> f32 {
    texture_combine_for_tip(mode, v, t, d, false)
}

// Hard, sampled and aliased tips keep their existing arithmetic; the latter two ignore hardness.
// Coverage alone cannot identify their provenance. The public four-argument API is unchanged.
fn texture_combine_for_tip(mode: MaskMode, v: f32, t: f32, d: f32, legacy_tip: bool) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    let r = match mode {
        MaskMode::Subtract => v - d * t,
        MaskMode::ColorDodge => {
            // A small soft-coverage headroom matches the measured shoulder without changing solid tips.
            let texture = if legacy_tip { t } else { t * (1.0 - (1.0 - v) / 32.0) };
            v / (1.0 - d * texture).max(1e-3)
        }
        MaskMode::ColorBurn => 1.0 - (1.0 - v) / (1.0 - d + d * t).max(1e-3),
        // Photoshop steps the depth in 1/255ths here, which shows at the lowest depths.
        MaskMode::Height => HEIGHT_REACH * (d * 255.0).round() / 255.0 * v - t,
        MaskMode::LinearHeight => {
            let reach = HEIGHT_REACH * (d * 255.0).round() / 255.0 * v;
            if reach < 1.0 { reach * (1.0 - t) } else { reach - t }
        }
        MaskMode::HardMix => {
            const NEAR_BLACK: f32 = 1.0 / 255.0;
            const DARKEST_MEASURED: f32 = 64.0 / 255.0;
            if legacy_tip || v >= 1.0 || t <= NEAR_BLACK {
                // Preserve the hard-tip endpoints and the legacy threshold for near-black textures.
                mask_combine(mode, v, t, d)
            } else {
                let mixed = if t < DARKEST_MEASURED {
                    // Narrow the measured ramp around the legacy threshold as the pattern approaches black.
                    let width = (t - NEAR_BLACK) / (DARKEST_MEASURED - NEAR_BLACK);
                    let threshold = 1.0 - t;
                    threshold + 4.0 * (v - threshold) / width
                } else {
                    4.0 * v - 3.0 * (1.0 - t)
                };
                let mixed = mixed.clamp(0.0, 1.0);
                v + (mixed - v) * d
            }
        }
        _ => mask_combine(mode, v, t, d),
    };
    if r.is_finite() { r.clamp(0.0, 1.0) } else { 0.0 }
}

/// A stroke-ready brush: the settings plus prepared tip mips and texture.
#[derive(Clone, Debug)]
pub struct BrushContext {
    pub brush: BrushSettings,
    tip: Option<Arc<Mips>>,
    dual_tip: Option<Arc<Mips>>,
    texture: Option<Arc<PatternImage>>,
    pixel_hotspot: bool,
    /// The target is a 32-bit RGB or Grayscale document, where the reference's aliased round tip
    /// is smaller ([`float_aliased_radius`]).
    float_target: bool,
    /// The target stores 8-bit samples, the only depth the Eraser's soft build-up falloff is measured at (#17663).
    u8_target: bool,
}

fn prepare_pattern(b: &BrushSettings) -> Option<Arc<PatternImage>> {
    let t = &b.texture;
    if !t.enabled {
        return None;
    }
    if let Pattern::Procedural { style, size, seed } = &t.pattern {
        return Some(crate::pattern_cache::procedural_pattern(*style, *size, *seed, t));
    }
    let mut img = match t.pattern.bitmap() {
        Some(g) if g.is_valid() => PatternImage { width: g.width as usize, height: g.height as usize, data: g.to_f32() },
        _ => return None,
    };
    for v in &mut img.data {
        *v = t.level(*v);
    }
    Some(Arc::new(img))
}

/// The pixel rectangle `reach` (plus 1 px of anti-aliasing slack) around a dab's centre. The casts
/// saturate and the arithmetic saturates, so a far or non-finite centre or reach from a direct
/// caller gives a (possibly empty) rectangle instead of an `i32` overflow (#977).
pub(crate) fn rect_around(d: &Dab, reach: f32) -> Rect {
    let rr = (reach.ceil() as i32).saturating_add(1);
    let (cx, cy) = (d.center.x.floor() as i32, d.center.y.floor() as i32);
    Rect::new(cx.saturating_sub(rr), cy.saturating_sub(rr), cx.saturating_add(rr).saturating_add(1), cy.saturating_add(rr).saturating_add(1))
}

impl BrushContext {
    /// This context for a target of `fmt`: a 32-bit RGB or Grayscale target gets the smaller
    /// aliased round tip the reference paints there (#17560). Only measured 8/16-bit painting
    /// opts into the sampled-tip pixel hotspot; formatless coverage and float keep their mapping.
    pub fn for_format(mut self, fmt: Option<PixelFormat>) -> Self {
        self.pixel_hotspot = fmt.is_some_and(|f| matches!(f.sample, SampleType::U8 | SampleType::U16));
        self.u8_target = fmt.is_some_and(|f| f.sample == SampleType::U8);
        self.float_target = fmt.is_some_and(|f| f.sample == SampleType::F32 && matches!(f.mode, ColorMode::Rgb | ColorMode::Grayscale));
        self
    }

    pub fn new(brush: &BrushSettings) -> Self {
        let brush = brush.bounded_for_render();
        let mips = |t: &TipShape| match t.bitmap() {
            Some(g) if g.is_valid() => Some(crate::mip_cache::tip_mips(g)),
            _ => None,
        };
        Self {
            tip: mips(&brush.tip),
            dual_tip: if brush.dual_brush.enabled { mips(&brush.dual_brush.tip) } else { None },
            texture: prepare_pattern(&brush),
            pixel_hotspot: false,
            brush,
            float_target: false,
            u8_target: false,
        }
    }

    fn uses_pixel_hotspot(&self, m: &Mips, d: &Dab, dual: bool) -> bool {
        // Only binary, untransformed native/enlarged primary tips were measured. Keep grey,
        // transformed, jittered, dual and reduced-size mip sampling on their existing mapping.
        let b = &self.brush;
        let sd = &b.shape_dynamics;
        self.pixel_hotspot
            && m.binary
            && !dual
            && !b.dual_brush.enabled
            && !b.aliased
            && !b.pressure_size
            && d.angle == 0.0
            && d.roundness == 1.0
            && !d.flip_x
            && !d.flip_y
            && d.proj_scale >= 0.999
            // Eligibility belongs to the stroke, not an accidentally axis-aligned dab. Otherwise
            // Direction or flip jitter switches between anchors by half a scaled source pixel.
            && (!sd.enabled
                || (sd.size.control == crate::Control::Off
                    && sd.size.jitter == 0.0
                    && sd.angle.control == crate::Control::Off
                    && sd.angle.jitter == 0.0
                    && sd.roundness.control == crate::Control::Off
                    && sd.roundness.jitter == 0.0
                    && !sd.flip_x_jitter
                    && !sd.flip_y_jitter
                    && !sd.brush_projection))
            && m.levels.first().is_some_and(|(w, h, _)| 2.0 * d.radius >= *w.max(h) as f32)
    }

    fn sampled_hotspot(&self, m: &Mips, d: &Dab, dual: bool) -> (f32, f32) {
        let (w, h, _) = &m.levels[0];
        let (x, y) = (*w as f32 * 0.5, *h as f32 * 0.5);
        if self.uses_pixel_hotspot(m, d, dual) { (x.floor() + 0.5, y.floor() + 0.5) } else { (x, y) }
    }

    /// The hardness the Wet Edges profile follows: #17316 measured a plain round brush at full flow and opacity,
    /// with no size dynamics, hard at 30 and 60 px and soft at 60 px. The profile is in radii, so every size of
    /// that brush takes it. `None` for any other brush.
    #[inline]
    fn wet_hardness(&self) -> Option<f32> {
        let b = &self.brush;
        // Like the stroke smoother, treat zero strength as off even when the toggle is on.
        let smoothing_active = b.smoothing.enabled && b.smoothing.amount > 0.0;
        (matches!(&*b.tip, TipShape::Round)
            && !b.aliased
            && b.roundness == 1.0
            && b.opacity == 1.0
            && b.flow == 1.0
            && b.mode == BlendMode::Normal
            && !b.erase
            && !b.behind
            && !b.pressure_size
            && !b.pressure_opacity
            && !b.shape_dynamics.enabled
            && !b.scattering.enabled
            && !b.texture.enabled
            && !b.dual_brush.enabled
            && !b.color_dynamics.enabled
            && !b.transfer.enabled
            && !b.pose.enabled
            && !b.noise
            && !b.build_up
            && !smoothing_active)
            .then_some(b.hardness.clamp(0.0, 1.0))
    }

    /// Texture value at a document pixel (bilinear, tiled).
    #[inline]
    pub fn texture_at(&self, x: i32, y: i32) -> f32 {
        let Some(p) = &self.texture else { return 1.0 };
        let s = self.brush.texture.scale.max(0.01);
        if s == 1.0 {
            // Pixel centres land exactly on texels at 100 %.
            return p.data[y.rem_euclid(p.height as i32) as usize * p.width + x.rem_euclid(p.width as i32) as usize];
        }
        let (fx, fy) = ((x as f32 + 0.5) / s - 0.5, (y as f32 + 0.5) / s - 0.5);
        let (x0, y0) = (crate::tile::fast_floor(fx), crate::tile::fast_floor(fy));
        let (tx, ty) = (fx - x0, fy - y0);
        p.sample_bilinear_wrap(x0, y0, tx, ty)
    }

    /// Bounding rectangle of a dab (rotated sampled tips need the corner reach).
    pub fn dab_rect(&self, d: &Dab, dual: bool) -> Rect {
        let sampled = if dual { self.dual_tip.is_some() } else { self.tip.is_some() };
        let hardness = if dual { self.brush.dual_brush.hardness } else { self.brush.hardness };
        // A computed soft tip paints past its nominal radius (see `tip_shape`).
        let aliased = self.brush.aliased && !dual;
        if aliased && self.brush.square {
            // The Block fills its square whatever the tip is, so a sampled tip's extent must not
            // trim it (#17667).
            let [x0, y0, x1, y1] = block_square(d.center.x, d.center.y, 2.0 * d.radius).map(|v| v as i32);
            return Rect::new(x0, y0, x1, y1);
        }
        let reach = if sampled {
            d.radius * std::f32::consts::SQRT_2
        } else if aliased {
            d.radius
        } else {
            crate::tip_reach(d.radius, hardness).max(d.radius)
        };
        let mips = if dual { self.dual_tip.as_deref() } else { self.tip.as_deref() };
        let reach = if let Some(m) = mips.filter(|m| self.uses_pixel_hotspot(m, d, dual)) {
            // Bilinear sampling reaches half a source texel beyond the tile. With an enlarged
            // small source, that fringe plus the pixel hotspot can exceed the centered square.
            // This path is axis-aligned and unprojected; all other tips keep their old bound.
            let (w, h, _) = &m.levels[0];
            let (w, h) = (*w as f32, *h as f32);
            let (hx, hy) = self.sampled_hotspot(m, d, dual);
            if hx != w * 0.5 || hy != h * 0.5 {
                let source_reach = hx.max(w - hx).max(hy.max(h - hy)) + 0.5;
                reach.max(source_reach * (2.0 * d.radius / w.max(h)))
            } else {
                // Odd axes keep the geometric anchor. Expanding their old bounds would
                // expose previously clipped bilinear support (notably an enlarged 1×1 tip).
                reach
            }
        } else {
            reach
        };
        let square = rect_around(d, reach);
        match mips.and_then(|m| self.sampled_extent(m, d, dual)) {
            // The square contains the sampled support; the rotated tip's own box can trim its
            // empty parts (a long or squashed tip, or an angle near a right angle).
            Some((rx, ry)) => {
                let (rx, ry) = ((rx.ceil() as i32).saturating_add(2), (ry.ceil() as i32).saturating_add(2));
                let (cx, cy) = (d.center.x.floor() as i32, d.center.y.floor() as i32);
                Rect::new(cx.saturating_sub(rx), cy.saturating_sub(ry), cx.saturating_add(rx).saturating_add(1), cy.saturating_add(ry).saturating_add(1))
                    .intersect(&square)
            }
            None => square,
        }
    }

    /// Half the width and height of the pixels a sampled dab can paint: the tip's sampled area
    /// (its texels and one more each side, see `rasterize_into`) rotated and flipped as the dab is.
    /// `None` with Brush Projection or values that aren't finite (the dab keeps its square).
    fn sampled_extent(&self, m: &Mips, d: &Dab, dual: bool) -> Option<(f32, f32)> {
        if !dual && d.proj_scale < 0.999 {
            return None;
        }
        let (w0, h0, _) = &m.levels[0];
        let (tw, th) = (*w0 as f32, *h0 as f32);
        let r = d.radius;
        let ro = d.roundness.max(0.5 / r).min(1.0);
        let inv_scale = tw.max(th) / (2.0 * r);
        // |u| and |v| in the dab's pixels (`px`, `py` of `rasterize_into` within [-1, size + 1]).
        let (hx, hy) = self.sampled_hotspot(m, d, dual);
        let (u, v) = ((hx.max(tw - hx) + 1.0) / inv_scale, (hy.max(th - hy) + 1.0) * ro / inv_scale);
        let (sn, cs) = d.angle.sin_cos();
        let (rx, ry) = (u * cs.abs() + v * sn.abs(), u * sn.abs() + v * cs.abs());
        (rx.is_finite() && ry.is_finite()).then_some((rx, ry))
    }

    /// Rasterise a dab over `rect` into `out` (tip shape × noise × per-tip texture × wet edges × flow).
    /// Wet Edges shapes this one dab; a stroke applies it to its accumulated coverage instead.
    pub fn rasterize(&self, d: &Dab, dual: bool, rect: Rect, out: &mut Vec<f32>) {
        self.rasterize_into(d, dual, rect, out, None);
    }

    /// [`rasterize`](Self::rasterize); with `depth`, Wet Edges is left out of `out` and each
    /// painted pixel's depth inside the dab (`1 − rn`) goes to `depth`, for the stroke to apply it.
    pub fn rasterize_into(&self, d: &Dab, dual: bool, rect: Rect, out: &mut Vec<f32>, mut depth: Option<&mut Vec<f32>>) {
        let (w, h) = (rect.width() as usize, rect.height() as usize);
        out.clear();
        out.resize(w * h, 0.0);
        if let Some(dp) = depth.as_deref_mut() {
            dp.clear();
            dp.resize(w * h, 0.0);
        }
        let b = &self.brush;
        let (hardness, mips) = if dual { (b.dual_brush.hardness, self.dual_tip.as_deref()) } else { (b.hardness, self.tip.as_deref()) };
        let aliased = b.aliased && !dual;
        let wet = b.wet_edges && !dual && depth.is_none();
        let noise = b.noise && !dual;
        let tex_tip = !dual && b.texture.enabled && b.texture.each_tip && self.texture.is_some();
        let (cx, cy) = if aliased { aliased_dab_center(d, pencil_pressure_floor_applies(b, d.pressure)) } else { (d.center.x as f32, d.center.y as f32) };
        // The Block's square is anchored on the pointer, not centred on the grid (#17667).
        let block = if aliased && b.square { block_square(d.center.x, d.center.y, 2.0 * d.radius).map(|v| v as i32) } else { [0; 4] };
        let (sn, cs) = d.angle.sin_cos();
        let (fx, fy) = (if d.flip_x { -1.0 } else { 1.0 }, if d.flip_y { -1.0 } else { 1.0 });
        // Brush Projection: stretch the sampling coordinates along the tilt direction, which
        // foreshortens the tip there by `proj_scale`.
        let proj = (!dual && d.proj_scale < 0.999).then(|| {
            let (ps, pc) = d.proj_angle.sin_cos();
            (pc, ps, 1.0 / d.proj_scale.max(0.05) - 1.0)
        });
        let r = d.radius;
        let (ro, axis_rm) = dab_axes(d, aliased, mips.is_some());
        let float_round = aliased
            && self.float_target
            && mips.is_none()
            && !b.square
            && d.roundness.max(0.5 / r).min(1.0) >= 1.0
            && d.angle == 0.0
            && !pencil_pressure_floor_applies(b, d.pressure);
        let rm = float_round.then(|| float_radius_with_pencil_minimum(b, d)).flatten().unwrap_or(axis_rm);
        let profile = if b.erase && b.build_up && !dual && self.u8_target {
            TipProfile::eraser_build_up(rm.max(0.5), hardness)
        } else {
            TipProfile::new(rm.max(0.5), hardness)
        };
        let reach = if aliased || mips.is_some() { rm } else { profile.reach().max(rm) };
        let reach2 = (reach + 0.5) * (reach + 0.5);
        // Sampled-tip mapping.
        let (level, inv_scale, tw, th) = match mips {
            Some(m) => {
                let (w0, h0, _) = &m.levels[0];
                let big = *w0.max(h0) as f32;
                (m.level_for(2.0 * r * ro.max(0.25)), big / (2.0 * r), *w0 as f32, *h0 as f32)
            }
            None => (0, 1.0, 1.0, 1.0),
        };
        let (hot_x, hot_y) = mips.map_or((tw / 2.0, th / 2.0), |m| self.sampled_hotspot(m, d, dual));
        // A tip a few pixels across takes each pixel's covered area (a 4×4 grid inside it):
        // sampling only the pixel centre made a tiny dab's total coverage swing with its sub-pixel
        // position, and thin lines beaded.
        let small = mips.is_none() && !aliased && rm < SMALL_TIP_RADIUS;
        let small_reach2 = (reach + 0.75) * (reach + 0.75);
        // Keep ordinary computed tips separate from the feature loop, so their dense rows
        // can be vectorised without the per-pixel sampled-mask and stroke-depth branches.
        if !(mips.is_some() || small || (aliased && b.square) || noise || tex_tip || wet)
            && depth.is_none()
            && proj.is_none()
            // Rotation preserves a circle's distance; ellipses still need the transform.
            && (d.angle == 0.0 || ro == 1.0)
            && d.angle.is_finite()
            && d.radius.is_finite()
            && d.roundness.is_finite()
            && rm.is_finite()
            && cx.is_finite()
            && cy.is_finite()
            && hardness.is_finite()
            && d.alpha.is_finite()
            && w > 0
        {
            rasterize_round(d, rect, out, profile, aliased, rm, (cx, cy));
            return;
        }
        if w == 0 {
            return;
        }
        let tip = GeneralTip {
            ctx: self,
            d,
            mips,
            x0: rect.x0,
            y0: rect.y0,
            aliased,
            small,
            noise,
            tex_tip,
            wet,
            cx,
            cy,
            sn,
            cs,
            fx,
            fy,
            proj,
            ro,
            rm,
            profile,
            reach2,
            small_reach2,
            level,
            inv_scale,
            tw,
            th,
            hot_x,
            hot_y,
            block,
            full_scan: full_scan(),
        };
        // Rows are independent (noise is a pure hash of position, everything else is read-only),
        // so the pixels are the same whether they run in parallel or not. The serial path stays a
        // plain loop over an inlined row (a closure called from several sites cost a small dab a
        // tenth of its time).
        #[cfg(not(target_arch = "wasm32"))]
        if parallel(out.len().saturating_mul(GENERAL_LOOP_COST)) {
            use rayon::prelude::*;
            if let Some(dp) = depth.as_deref_mut() {
                out.par_chunks_exact_mut(w).zip(dp.par_chunks_exact_mut(w)).enumerate().for_each(|(yy, (row, drow))| tip.row(yy, row, Some(drow)));
            } else {
                out.par_chunks_exact_mut(w).enumerate().for_each(|(yy, row)| tip.row(yy, row, None));
            }
            return;
        }
        if let Some(dp) = depth {
            for (yy, (row, drow)) in out.chunks_exact_mut(w).zip(dp.chunks_exact_mut(w)).enumerate() {
                tip.row(yy, row, Some(drow));
            }
        } else {
            for (yy, row) in out.chunks_exact_mut(w).enumerate() {
                tip.row(yy, row, None);
            }
        }
    }

    /// One dab's dense footprint (for the sequential retouch tools). It carries no modulation map
    /// ([`Footprint::mods`] is `None`): only a tool that hardens the tip's edge asks for one.
    pub fn footprint(&self, d: &Dab, index: usize) -> Footprint {
        let rect = self.dab_rect(d, false);
        let mut cov = Vec::new();
        self.rasterize(d, false, rect, &mut cov);
        Footprint { dab: *d, index, rect, cov, mods: None }
    }

    /// [`footprint`](Self::footprint), additionally building the dab's [`Footprint::mods`] map for
    /// an effect that hardens the tip's edge and must keep the rest of the dab's strength
    /// (Color Replacement with Anti-alias off, #13160). That is a second rasterising pass, so it is
    /// asked for only where it is read; the map stays `None` for a brush without Wet Edges or
    /// per-tip Texture, whose fully covered pixels take exactly the dab's alpha.
    pub fn footprint_with_mods(&self, d: &Dab, index: usize) -> Footprint {
        let rect = self.dab_rect(d, false);
        let mut cov = Vec::new();
        self.rasterize(d, false, rect, &mut cov);
        let mods = self.dab_modulations(d, rect);
        Footprint { dab: *d, index, rect, cov, mods }
    }

    /// The dab's strength at each pixel it covers once its own tip edge is forced to full coverage
    /// (the `mods` map of [`Footprint`], #13160): the per-tip Texture combine and the Wet Edges
    /// factor at the dab's depth, times the dab's alpha. `None` when the brush carries neither
    /// modulation — then the value the dab leaves at a fully covered pixel is just its alpha.
    fn dab_modulations(&self, d: &Dab, rect: Rect) -> Option<Vec<f32>> {
        let b = &self.brush;
        let wet = b.wet_edges;
        let tex_tip = b.texture.enabled && b.texture.each_tip && self.texture.is_some();
        if !wet && !tex_tip {
            return None;
        }
        // With `depth` the rasteriser leaves Wet Edges out of the coverage and reports each painted
        // pixel's depth (1 − rn) inside the dab, which is exactly the rn the wet factor takes. A
        // brush carrying one of the modulations takes the general loop either way. Both maps are
        // w × h dense: rasterize_into sizes every output it is given from `rect`.
        let mut scratch = Vec::new();
        let mut depth = Vec::new();
        self.rasterize_into(d, false, rect, &mut scratch, Some(&mut depth));
        let w = rect.width() as usize;
        let mut mods = vec![0.0f32; scratch.len()];
        let hardness = self.wet_hardness();
        for (i, (sc, dp)) in scratch.iter().zip(depth.iter()).enumerate() {
            if *sc <= 0.0 {
                continue;
            }
            let mut val = 1.0f32;
            if tex_tip {
                // The same combine the row applies, at full tip coverage; `d.depth` is the dab's
                // own texture depth, what the combine takes there too.
                val = texture_combine(b.texture.mode, 1.0, self.texture_at(rect.x0 + (i % w) as i32, rect.y0 + (i / w) as i32), d.depth);
            }
            if wet {
                val = wet_coverage(val, 1.0 - *dp, hardness);
            }
            mods[i] = val * d.alpha;
        }
        Some(mods)
    }

    /// Stroke-level masks applied to accumulated coverage `c` at a pixel.
    #[inline]
    pub fn stroke_mask(&self, c: f32, dual: Option<f32>, x: i32, y: i32) -> f32 {
        self.stroke_mask_wet(c, None, dual, x, y)
    }

    /// [`stroke_mask`](Self::stroke_mask) with Wet Edges from the stroke's depth at the pixel
    /// (the deepest any dab reaches it, see [`CoverageMap::depth`]).
    #[inline]
    pub fn stroke_mask_wet(&self, c: f32, depth: Option<f32>, dual: Option<f32>, x: i32, y: i32) -> f32 {
        let b = &self.brush;
        let mut m = match depth {
            Some(dp) => wet_coverage(c, 1.0 - dp, self.wet_hardness()),
            None => c,
        };
        if let Some(dv) = dual {
            let db = &b.dual_brush;
            // Only a plain round dual tip was measured (#17315); Flip, Count with Both Axes and other
            // tip shapes keep the previous combine.
            let measured = matches!(db.tip, TipShape::Round) && db.roundness >= 1.0 && !db.flip && !(db.both_axes && db.count > 1);
            m = if measured { dual_combine(db.mode, m, dv) } else { mask_combine(db.mode, m, dv, 1.0) };
        }
        if self.texture.is_some() && !b.texture.each_tip {
            m = texture_combine_for_tip(
                b.texture.mode,
                m,
                self.texture_at(x, y),
                b.texture.depth.clamp(0.0, 1.0),
                self.tip.is_some() || b.aliased || b.hardness >= 1.0,
            );
        }
        m
    }
}

// ---------------------------------------------------------------------------
// Sparse stroke buffer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CovTile {
    cov: Vec<f32>,
    /// Wet Edges: the deepest any dab reaches each pixel (`1 − rn` of the nearest dab), empty
    /// without Wet Edges. The stroke's interior is deep, its rim shallow, whatever the dabs' overlap.
    depth: Vec<f32>,
    /// Premultiplied native colour channels (`nc` per pixel), empty without per-dab colour.
    col: Vec<f32>,
}

impl CovTile {
    fn new() -> Self {
        Self { cov: vec![0.0; (COV_TILE * COV_TILE) as usize], depth: Vec::new(), col: Vec::new() }
    }
}

/// Preserve both signed coordinates without collisions. FxHash mixes the packed word so
/// horizontal and vertical runs both distribute across the table's buckets.
#[inline]
fn tile_key((tx, ty): (i32, i32)) -> u64 {
    (u64::from(tx as u32) << 32) | u64::from(ty as u32)
}

#[inline]
fn tile_coords(key: u64) -> (i32, i32) {
    ((key >> 32) as i32, key as i32)
}

/// A sparse tiled coverage (+ optional colour) buffer.
#[derive(Clone, Debug, Default)]
pub struct CoverageMap {
    tiles: FxHashMap<u64, CovTile>,
    nc: usize,
    bounds: Rect,
    dirty: HashSet<(i32, i32)>,
}

impl CoverageMap {
    pub fn new(color_channels: usize) -> Self {
        Self { nc: color_channels, ..Default::default() }
    }
    pub fn bounds(&self) -> Rect {
        self.bounds
    }
    #[inline]
    pub fn get(&self, x: i32, y: i32) -> f32 {
        let (tx, ty) = (x.div_euclid(COV_TILE), y.div_euclid(COV_TILE));
        self.tiles.get(&tile_key((tx, ty))).map_or(0.0, |t| t.cov[((y - ty * COV_TILE) * COV_TILE + (x - tx * COV_TILE)) as usize])
    }

    /// Wet Edges depth at a pixel (see [`CovTile::depth`]); `None` when the stroke has none.
    #[inline]
    pub fn depth(&self, x: i32, y: i32) -> Option<f32> {
        let (tx, ty) = (x.div_euclid(COV_TILE), y.div_euclid(COV_TILE));
        self.tiles.get(&tile_key((tx, ty))).and_then(|t| t.depth.get(((y - ty * COV_TILE) * COV_TILE + (x - tx * COV_TILE)) as usize).copied())
    }

    /// Accumulate dab values over `rect`: flow builds up towards the dab's opacity ceiling
    /// (`c ← c + v·(ceil − c)`). `color` = native colour for per-dab colour. `depth` (Wet Edges, one
    /// value per pixel of `rect`) keeps the deepest any dab reaches each pixel.
    pub fn accumulate(&mut self, rect: Rect, vals: &[f32], ceil: f32, color: Option<&[f32]>, depth: Option<&[f32]>) {
        if rect.is_empty() {
            return;
        }
        self.bounds = self.bounds.union(&rect);
        let w = rect.width() as usize;
        let nc = self.nc;
        let (t0x, t0y) = (rect.x0.div_euclid(COV_TILE), rect.y0.div_euclid(COV_TILE));
        let (t1x, t1y) = ((rect.x1 - 1).div_euclid(COV_TILE), (rect.y1 - 1).div_euclid(COV_TILE));
        let want_col = color.is_some() && nc > 0;
        let dab = DabValues { vals, rect, w, ceil, color: if want_col { color } else { None }, depth, nc };
        // Iterate directly for small dabs: no work-list allocations or removing existing tiles.
        let keys = (t0y..=t1y).flat_map(|ty| {
            (t0x..=t1x).map(move |tx| {
                let tr = Rect::new(tx * COV_TILE, ty * COV_TILE, (tx + 1) * COV_TILE, (ty + 1) * COV_TILE).intersect(&rect);
                ((tx, ty), tr)
            })
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n = (COV_TILE * COV_TILE) as usize;
            let count = (i64::from(t1x) - i64::from(t0x) + 1) as usize;
            let count = count.saturating_mul((i64::from(t1y) - i64::from(t0y) + 1) as usize);
            if parallel(count.saturating_mul(n)) {
                let keys: Vec<_> = keys.collect();
                let touched = map_items(&keys, count.saturating_mul(n), |(_, tr)| dab.touches(*tr));
                let keys: Vec<_> = keys.into_iter().zip(touched).filter_map(|(key, touched)| touched.then_some(key)).collect();
                if parallel(keys.len().saturating_mul(n)) {
                    use rayon::prelude::*;
                    // Only genuinely parallel work takes ownership of tiles out of the map. A new tile's
                    // zeroing is the expensive part of a large dab, so it happens on the workers.
                    let mut tiles: Vec<_> = keys
                        .into_iter()
                        .map(|(key, tr)| {
                            self.dirty.insert(key);
                            (key, tr, self.tiles.remove(&tile_key(key)))
                        })
                        .collect();
                    tiles.par_iter_mut().for_each(|(key, tr, slot)| {
                        let tile = slot.get_or_insert_with(CovTile::new);
                        dab.prepare(tile);
                        dab.tile(*tr, *key, tile);
                    });
                    for (key, _, tile) in tiles {
                        if let Some(tile) = tile {
                            self.tiles.insert(tile_key(key), tile);
                        }
                    }
                } else {
                    self.accumulate_serial(keys.into_iter(), dab);
                }
                return;
            }
        }
        self.accumulate_serial(keys.filter(|(_, tr)| dab.touches(*tr)), dab);
    }

    fn accumulate_serial(&mut self, keys: impl Iterator<Item = ((i32, i32), Rect)>, dab: DabValues<'_>) {
        for (key, tr) in keys {
            let tile = self.tiles.entry(tile_key(key)).or_insert_with(CovTile::new);
            dab.prepare(tile);
            dab.tile(tr, key, tile);
            self.dirty.insert(key);
        }
    }

    fn take_dirty(&mut self) -> Vec<(i32, i32)> {
        let mut v: Vec<_> = self.dirty.drain().collect();
        v.sort_unstable();
        v
    }

    /// The finished coverage over the tiles `keys`: `tail`'s copy of a tile where finishing the
    /// stroke changes it (see [`StrokeRenderer::tail_preview`]), else this map's own.
    fn finished_subset(&self, tail: Option<&Self>, keys: &HashSet<(i32, i32)>) -> Self {
        let tile = |k: &(i32, i32)| tail.and_then(|t| t.tiles.get(&tile_key(*k))).or_else(|| self.tiles.get(&tile_key(*k))).map(|t| (tile_key(*k), t.clone()));
        Self { tiles: keys.iter().filter_map(tile).collect(), nc: self.nc, bounds: tail.map_or(self.bounds, |t| t.bounds), dirty: HashSet::new() }
    }

    /// Union two passes of the same brush stroke without applying opacity twice where they
    /// overlap. The stronger coverage wins, including its per-dab colour when present.
    fn union_max(&mut self, other: &Self) {
        self.bounds = self.bounds.union(&other.bounds);
        for (&key, source) in &other.tiles {
            let Some(target) = self.tiles.get_mut(&key) else {
                self.tiles.insert(key, source.clone());
                self.dirty.insert(tile_coords(key));
                continue;
            };
            if target.depth.is_empty() {
                target.depth.clone_from(&source.depth);
            } else {
                for (dst, src) in target.depth.iter_mut().zip(&source.depth) {
                    *dst = dst.max(*src);
                }
            }
            for (index, (dst, src)) in target.cov.iter_mut().zip(&source.cov).enumerate() {
                if *src > *dst {
                    *dst = *src;
                    let start = index.saturating_mul(self.nc);
                    let end = start.saturating_add(self.nc);
                    if let (Some(dst_color), Some(src_color)) = (target.col.get_mut(start..end), source.col.get(start..end)) {
                        dst_color.copy_from_slice(src_color);
                    }
                }
            }
            self.dirty.insert(tile_coords(key));
        }
    }
}

// ---------------------------------------------------------------------------
// Stroke renderer
// ---------------------------------------------------------------------------

/// What [`StrokeRenderer::composite_union_live`] drew last: the coverage tiles of the passes'
/// smoothing tails (redrawn without them next time) and the merged bounds.
#[derive(Clone, Debug, Default)]
pub struct UnionLive {
    tail_keys: HashSet<(i32, i32)>,
    bounds: Rect,
}

impl UnionLive {
    /// The merged bounds of the finished passes, as last drawn.
    pub fn bounds(&self) -> Rect {
        self.bounds
    }
}

/// One dab's coverage (`vals` over `rect`, `w` wide) as [`CoverageMap::accumulate`] adds it to
/// a tile: the dab's opacity ceiling, its colour when the stroke has per-dab colour (`nc` channels),
/// its Wet Edges depth.
#[derive(Clone, Copy)]
struct DabValues<'a> {
    vals: &'a [f32],
    rect: Rect,
    w: usize,
    ceil: f32,
    color: Option<&'a [f32]>,
    depth: Option<&'a [f32]>,
    nc: usize,
}

impl DabValues<'_> {
    fn touches(self, tr: Rect) -> bool {
        (tr.y0..tr.y1).any(|y| {
            let row = (y - self.rect.y0) as usize * self.w;
            self.vals[row + (tr.x0 - self.rect.x0) as usize..row + (tr.x1 - self.rect.x0) as usize].iter().any(|&v| v > 0.0)
        })
    }

    fn prepare(self, tile: &mut CovTile) {
        let n = (COV_TILE * COV_TILE) as usize;
        if self.color.is_some() && tile.col.is_empty() {
            tile.col = vec![0.0; n * self.nc];
        }
        if self.depth.is_some() && tile.depth.is_empty() {
            tile.depth = vec![0.0; n];
        }
    }

    /// Adds the dab over `tr` (within tile `(tx, ty)`) to `tile`.
    #[inline(always)]
    fn tile(self, tr: Rect, (tx, ty): (i32, i32), tile: &mut CovTile) {
        let DabValues { vals, rect, w, ceil, color, depth, nc } = self;
        for y in tr.y0..tr.y1 {
            let row = (y - rect.y0) as usize * w;
            let trow = ((y - ty * COV_TILE) * COV_TILE) as usize;
            for x in tr.x0..tr.x1 {
                let v = vals[row + (x - rect.x0) as usize];
                if v <= 0.0 {
                    continue;
                }
                let ti = trow + (x - tx * COV_TILE) as usize;
                if let (Some(dv), Some(slot)) = (depth.and_then(|dp| dp.get(row + (x - rect.x0) as usize)), tile.depth.get_mut(ti)) {
                    *slot = slot.max(*dv);
                }
                let c = tile.cov[ti];
                let nv = if ceil > c { c + v * (ceil - c) } else { c };
                if let Some(col) = color {
                    // The dab lies over the stroke's earlier dabs with its own strength `v`, also
                    // where coverage is already at the ceiling: a later colour paints on top. The
                    // earlier dabs' strength is the coverage before the ceiling (`c / ceil`), so the
                    // mix does not depend on the opacity and does not jump at the ceiling. A dab whose
                    // ceiling is below the coverage counts only by that part (none at 0 %).
                    let (under_a, w) = if ceil > c { (c / ceil, v) } else { (1.0, if c > 0.0 { v * ceil.max(0.0) / c } else { 0.0 }) };
                    let k = if c > 0.0 { w / (w + under_a * (1.0 - w)) } else { 1.0 };
                    let p = &mut tile.col[ti * nc..(ti + 1) * nc];
                    for i in 0..nc {
                        let under = if c > 0.0 { p[i] / c } else { 0.0 };
                        p[i] = (under + (col[i] - under) * k) * nv;
                    }
                } else if nv <= c {
                    continue;
                }
                tile.cov[ti] = nv;
            }
        }
    }
}

/// Incremental stroke rendering: feed points, composite dirty tiles from the pre-stroke pixels.
#[derive(Clone, Debug)]
pub struct StrokeRenderer {
    pub ctx: BrushContext,
    generator: DabGenerator,
    cov: CoverageMap,
    dual: Option<CoverageMap>,
    fmt: Option<PixelFormat>,
    per_dab_color: bool,
    dabs_done: usize,
    scratch: Vec<f32>,
    /// Wet Edges depth of the dab being accumulated (see [`CovTile::depth`]).
    depth_scratch: Vec<f32>,
    dab_buf: Vec<Dab>,
    dual_buf: Vec<Dab>,
    all_dabs: Option<Vec<Dab>>,
    regions: RegionPool,
    /// Dabs whose rectangle misses this one are not rasterized (see [`with_clip`](Self::with_clip)).
    clip: Option<Rect>,
    /// Dab-rectangle pixels the stroke may still rasterize (see [`MAX_STROKE_DAB_AREA`]).
    area_left: u64,
    /// The same budget for the Dual Brush's dabs, so primary and dual dabs are charged apart and
    /// the result does not depend on how the input was chunked.
    dual_area_left: u64,
    /// A dab was left out for want of budget.
    refused: bool,
}

/// Most dab-rectangle pixels one stroke rasterizes: past it the stroke stops painting, so a very
/// large brush at the finest spacing over a very long path costs bounded time and memory instead
/// of growing with path length times brush area. A soft round dab costs about 1.2 ns per pixel on
/// an idle four-thread machine, so the limit is a few seconds of work. 2^31 pixels is, for
/// example, 8 000 dabs of a 500 px brush (about a 40 000 px path at 1 % spacing) or 50 000 dabs of a
/// 200 px brush; a 20 000 px scribble with a 500 px brush at 5 % spacing uses a fifth of it.
pub const MAX_STROKE_DAB_AREA: u64 = 1 << 31;

/// Whether a dab with rectangle `rect` is painted: it reaches `clip` and fits `area_left`, which
/// it is charged against.
fn admit(clip: Option<Rect>, area_left: &mut u64, refused: &mut bool, rect: Rect) -> bool {
    if rect.is_empty() || clip.is_some_and(|c| c.intersect(&rect).is_empty()) {
        return false;
    }
    let area = u64::from(rect.width()) * u64::from(rect.height());
    // A dab that does not fit is skipped; a smaller later one (pressure) may still fit.
    if area > *area_left {
        *refused = true;
        return false;
    }
    *area_left -= area;
    true
}

/// The tile buffers [`StrokeRenderer::composite`] works in, kept from one composite to the next:
/// a small stroke's few tiles reuse theirs instead of growing and trimming the heap every frame
/// (that cost a 50 px stroke a third of its time). A clone starts with none.
#[derive(Debug, Default)]
struct RegionPool(Vec<Vec<f32>>);

impl Clone for RegionPool {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl StrokeRenderer {
    /// History Brush coverage, including its measured very-light hard pressure-size drop-off.
    /// Keep this opt-in separate from Brush, Eraser, and other retouching tools.
    pub fn for_history_brush(brush: &BrushSettings) -> Self {
        let mut renderer = Self::new(brush, None, 1.0);
        renderer.generator = renderer.generator.for_history_brush();
        renderer
    }

    /// Composite the union of this stroke and a mirrored pass as one stroke. This keeps
    /// overlapping dabs on a symmetry axis under one opacity ceiling at every bit depth.
    pub fn composite_union(&self, other: &Self, pre: &Surface, target: &mut Surface, selection: Option<&Surface>, lock_transparency: bool) -> Rect {
        self.composite_union_many(std::iter::once(other), pre, target, selection, lock_transparency)
    }

    /// Combine all symmetry passes before applying brush opacity and selection once.
    pub fn composite_union_many<'a>(
        &self,
        others: impl IntoIterator<Item = &'a Self>,
        pre: &Surface,
        target: &mut Surface,
        selection: Option<&Surface>,
        lock_transparency: bool,
    ) -> Rect {
        let mut merged = self.clone();
        for other in others {
            merged.cov.union_max(&other.cov);
            if let (Some(to), Some(from)) = (&mut merged.dual, &other.dual) {
                to.union_max(from);
            }
        }
        merged.composite(pre, target, selection, lock_transparency, true)
    }

    /// Coverage tiles (stroke and Dual Brush) changed since the last call or composite, into
    /// `keys`; forgets them.
    fn drain_dirty_into(&mut self, keys: &mut HashSet<(i32, i32)>) {
        keys.extend(self.cov.dirty.drain());
        if let Some(d) = self.dual.as_mut() {
            keys.extend(d.dirty.drain());
        }
    }

    /// Every coverage tile (stroke and Dual Brush), into `keys`.
    fn keys_into(&self, keys: &mut HashSet<(i32, i32)>) {
        keys.extend(self.cov.tiles.keys().copied().map(tile_coords));
        if let Some(d) = &self.dual {
            keys.extend(d.tiles.keys().copied().map(tile_coords));
        }
    }

    /// Live preview of a stroke painted as several passes (the stroke, then its symmetry
    /// mirrors): leaves `target` as finishing every pass now and compositing them with
    /// [`composite_union_many`](Self::composite_union_many) over `pre` would, but redraws only the
    /// coverage tiles that changed since the previous call (new dabs, and the smoothing tail now
    /// and before). `full` redraws every tile: on the first call, or when a pass joins. Returns
    /// the damaged rectangle.
    pub fn composite_union_live(
        passes: &mut [&mut Self],
        live: &mut UnionLive,
        full: bool,
        pre: &Surface,
        target: &mut Surface,
        selection: Option<&Surface>,
        lock_transparency: bool,
    ) -> Rect {
        let mut keys = std::mem::take(&mut live.tail_keys);
        for p in passes.iter_mut() {
            p.drain_dirty_into(&mut keys);
            if full {
                p.keys_into(&mut keys);
            }
        }
        let tails: Vec<_> = passes.iter().map(|p| p.tail_preview()).collect();
        let mut tail_keys = HashSet::new();
        for t in tails.iter().flatten() {
            t.keys_into(&mut tail_keys);
        }
        keys.extend(&tail_keys);
        let mut merged: Option<Self> = None;
        for (p, t) in passes.iter().zip(&tails) {
            let cov = p.cov.finished_subset(t.as_ref().map(|t| &t.cov), &keys);
            let dual = p.dual.as_ref().map(|d| d.finished_subset(t.as_ref().and_then(|t| t.dual.as_ref()), &keys));
            match merged.as_mut() {
                None => {
                    merged = Some(Self {
                        ctx: p.ctx.clone(),
                        generator: p.generator.clone(),
                        cov,
                        dual,
                        fmt: p.fmt,
                        per_dab_color: p.per_dab_color,
                        dabs_done: p.dabs_done,
                        scratch: Vec::new(),
                        depth_scratch: Vec::new(),
                        dab_buf: Vec::new(),
                        dual_buf: Vec::new(),
                        all_dabs: None,
                        regions: RegionPool::default(),
                        clip: p.clip,
                        area_left: p.area_left,
                        dual_area_left: p.dual_area_left,
                        refused: p.refused,
                    })
                }
                Some(m) => {
                    m.cov.union_max(&cov);
                    if let (Some(to), Some(from)) = (&mut m.dual, &dual) {
                        to.union_max(from);
                    }
                }
            }
        }
        let Some(mut merged) = merged else { return Rect::EMPTY };
        let (before, after) = (live.bounds, merged.bounds());
        // Back to the pre-stroke pixels where the previous call drew and nothing covers now.
        let mut keys: Vec<_> = keys.into_iter().collect();
        keys.sort_unstable();
        let mut dmg = Rect::EMPTY;
        let mut region = Vec::new();
        for &(tx, ty) in &keys {
            let tile = Rect::new(tx * COV_TILE, ty * COV_TILE, (tx + 1) * COV_TILE, (ty + 1) * COV_TILE);
            let old = tile.intersect(&before);
            if !old.is_empty() {
                pre.read_region_into(old, &mut region);
                target.write_region(old, &region);
                dmg = dmg.union(&old);
            }
            if merged.cov.tiles.contains_key(&tile_key((tx, ty))) {
                dmg = dmg.union(&tile.intersect(&after));
            }
        }
        merged.composite(pre, target, selection, lock_transparency, true);
        live.tail_keys = tail_keys;
        live.bounds = after;
        dmg
    }
    /// `fmt` = target pixel format (needed for per-dab colour); `zoom` for smoothing.
    pub fn new(brush: &BrushSettings, fmt: Option<PixelFormat>, zoom: f32) -> Self {
        let per_dab_color = brush.color_dynamics.enabled && !brush.erase && fmt.is_some();
        let nc = if per_dab_color { fmt.map_or(0, |f| f.mode.color_channels()) } else { 0 };
        Self {
            ctx: BrushContext::new(brush).for_format(fmt),
            generator: DabGenerator::new(brush, zoom),
            cov: CoverageMap::new(nc),
            dual: brush.dual_brush.enabled.then(|| CoverageMap::new(0)),
            fmt,
            per_dab_color,
            dabs_done: 0,
            scratch: Vec::new(),
            depth_scratch: Vec::new(),
            dab_buf: Vec::new(),
            dual_buf: Vec::new(),
            all_dabs: None,
            regions: RegionPool::default(),
            clip: None,
            area_left: MAX_STROKE_DAB_AREA,
            dual_area_left: MAX_STROKE_DAB_AREA,
            refused: false,
        }
    }

    /// Keep the geometric sampled-tip anchor for a symmetry pass. Reflecting input points
    /// without reflecting the off-centre pixel hotspot would translate both passes in the same
    /// direction. All passes, including the original and an axis-coincident stroke, must agree.
    /// Set this before pushing any points; the ordinary measured single-tip mapping is unchanged.
    pub fn with_geometric_sampled_anchor(mut self) -> Self {
        self.ctx.pixel_hotspot = false;
        self
    }

    /// Only paint where a dab can reach inside `clip` (the target's paintable area): a dab whose
    /// rectangle misses it is counted but not rasterized, and allocates no coverage tiles. Pixels
    /// inside `clip` come out exactly as without it.
    pub fn with_clip(mut self, clip: Rect) -> Self {
        self.clip = Some(clip);
        self
    }

    /// Override the dab-area budget ([`MAX_STROKE_DAB_AREA`]) for this stroke. Set it before the first
    /// dab: it replaces what is left, so pixels already charged are not carried over.
    pub fn with_dab_area_budget(mut self, pixels: u64) -> Self {
        self.area_left = pixels;
        self.dual_area_left = pixels;
        self
    }

    /// Whether a dab was left out because the stroke used up its dab-area budget.
    pub fn budget_exhausted(&self) -> bool {
        self.refused
    }

    /// Keep a copy of every primary dab (for tests and sequential tools).
    pub fn record_dabs(mut self) -> Self {
        self.all_dabs = Some(Vec::new());
        self
    }
    pub fn dabs(&self) -> &[Dab] {
        self.all_dabs.as_deref().unwrap_or(&[])
    }
    pub fn dab_count(&self) -> usize {
        self.dabs_done
    }
    /// Union of the dab rectangles so far.
    pub fn bounds(&self) -> Rect {
        self.cov.bounds
    }

    fn raster_pending(&mut self) {
        let mut dabs = std::mem::take(&mut self.dab_buf);
        let mut duals = std::mem::take(&mut self.dual_buf);
        let wet = self.ctx.brush.wet_edges;
        let mut native = [0.0f32; 8];
        for d in &dabs {
            let rect = self.ctx.dab_rect(d, false);
            if !admit(self.clip, &mut self.area_left, &mut self.refused, rect) {
                continue;
            }
            // Wet Edges acts on the whole stroke (#2088): the dab records how deep it reaches each
            // pixel and the stroke darkens its own rim when composited, not every dab's.
            self.ctx.rasterize_into(d, false, rect, &mut self.scratch, wet.then_some(&mut self.depth_scratch));
            let col = match (self.per_dab_color, self.fmt) {
                (true, Some(f)) => {
                    from_rgba_into(&f, d.color, &mut native);
                    Some(&native[..f.mode.color_channels()])
                }
                _ => None,
            };
            self.cov.accumulate(rect, &self.scratch, d.opacity, col, wet.then_some(&self.depth_scratch[..]));
            // Bounds track the full dab rectangle (even fully transparent parts), like the damage.
            self.cov.bounds = self.cov.bounds.union(&rect);
        }
        if let Some(dm) = self.dual.as_mut() {
            for d in &duals {
                let rect = self.ctx.dab_rect(d, true);
                if !admit(self.clip, &mut self.dual_area_left, &mut self.refused, rect) {
                    continue;
                }
                self.ctx.rasterize(d, true, rect, &mut self.scratch);
                dm.accumulate(rect, &self.scratch, 1.0, None, None);
            }
        }
        self.dabs_done += dabs.len();
        if let Some(all) = self.all_dabs.as_mut() {
            all.extend_from_slice(&dabs);
        }
        dabs.clear();
        duals.clear();
        self.dab_buf = dabs;
        self.dual_buf = duals;
    }

    /// See [`DabGenerator::wants_time`].
    pub fn wants_time(&self) -> bool {
        self.generator.wants_time()
    }

    /// The string between the brush and the pointer while smoothing lags (see
    /// [`Smoother::string`](crate::dynamics::Smoother::string)).
    pub fn smoothing_string(&self) -> Option<([f64; 2], [f64; 2])> {
        self.generator.smoothing_string()
    }

    /// Pulled String Mode's brush end and string length (see
    /// [`Smoother::pulled_string`](crate::dynamics::Smoother::pulled_string)).
    pub fn pulled_string(&self) -> Option<([f64; 2], f64)> {
        self.generator.pulled_string()
    }

    /// Feed input points (any chunking gives the same result).
    pub fn push(&mut self, pts: &[StrokePoint]) {
        self.generator.push(pts, &mut self.dab_buf, &mut self.dual_buf);
        self.raster_pending();
    }

    /// End of stroke (smoothing catch-up, a lone first point).
    pub fn finish(&mut self) {
        self.generator.finish(&mut self.dab_buf, &mut self.dual_buf);
        self.raster_pending();
    }

    /// The primary dabs finishing the stroke now would add, without finishing it: for live
    /// previews of sequential-dab tools, which run each dab themselves (see [`tail_preview`](Self::tail_preview)).
    pub fn tail_dabs(&self) -> Vec<Dab> {
        let mut generator = self.generator.clone();
        let (mut dabs, mut duals) = (Vec::new(), Vec::new());
        generator.finish(&mut dabs, &mut duals);
        dabs
    }

    /// What finishing the stroke now would add (the smoothing catch-up tail to the last point, or
    /// a lone first dab), for live previews: a renderer holding copies of the coverage tiles the
    /// tail touches with the tail rendered in, so its `composite` draws exactly those tiles as
    /// [`finish`](Self::finish) would leave them. `None` when finishing adds nothing.
    pub fn tail_preview(&self) -> Option<StrokeRenderer> {
        let mut generator = self.generator.clone();
        let (mut dabs, mut duals) = (Vec::new(), Vec::new());
        generator.finish(&mut dabs, &mut duals);
        if dabs.is_empty() && duals.is_empty() {
            return None;
        }
        let mut keys = HashSet::new();
        for r in dabs.iter().map(|d| self.ctx.dab_rect(d, false)).chain(duals.iter().map(|d| self.ctx.dab_rect(d, true))) {
            if r.is_empty() {
                continue;
            }
            for ty in r.y0.div_euclid(COV_TILE)..=(r.y1 - 1).div_euclid(COV_TILE) {
                for tx in r.x0.div_euclid(COV_TILE)..=(r.x1 - 1).div_euclid(COV_TILE) {
                    keys.insert((tx, ty));
                }
            }
        }
        let subset = |m: &CoverageMap| CoverageMap {
            tiles: keys.iter().filter_map(|k| m.tiles.get(&tile_key(*k)).map(|t| (tile_key(*k), t.clone()))).collect(),
            nc: m.nc,
            bounds: m.bounds,
            dirty: HashSet::new(),
        };
        let mut t = StrokeRenderer {
            ctx: self.ctx.clone(),
            generator,
            cov: subset(&self.cov),
            dual: self.dual.as_ref().map(subset),
            fmt: self.fmt,
            per_dab_color: self.per_dab_color,
            dabs_done: self.dabs_done,
            scratch: Vec::new(),
            depth_scratch: Vec::new(),
            dab_buf: dabs,
            dual_buf: duals,
            all_dabs: None,
            regions: RegionPool::default(),
            clip: self.clip,
            area_left: self.area_left,
            dual_area_left: self.dual_area_left,
            refused: self.refused,
        };
        t.raster_pending();
        // Tiles whose coverage the tail doesn't change still composite the same: redraw them all.
        t.cov.dirty.extend(t.cov.tiles.keys().copied().map(tile_coords));
        Some(t)
    }

    /// One step of a live preview that shows the stroke as finishing it now would (see
    /// [`tail_preview`](Self::tail_preview)): takes back the previous step's tail `old`, composites
    /// the tiles that changed, then the new tail. Returns the damage and the new tail's rectangle
    /// (the next step's `old`).
    ///
    /// A tile the tail redraws is composited once, by the tail: it starts from `pre` and covers
    /// at least what the stroke's own composite would write there. And `old` is copied back from
    /// `pre` only where no tile composite rewrites it anyway. Big brushes' tails span hundreds
    /// of tiles, so doing both twice cost as much as the rest of the frame.
    pub fn composite_live(&mut self, old: Rect, pre: &Surface, target: &mut Surface, selection: Option<&Surface>, lock_transparency: bool) -> (Rect, Rect) {
        let mut tail = self.tail_preview();
        let redrawn_by_tail: HashSet<u64> = tail.as_ref().map(|t| t.cov.tiles.keys().copied().collect()).unwrap_or_default();
        if !old.is_empty() {
            self.mark_dirty(old);
            let bounds = self.bounds();
            let tail_bounds = tail.as_ref().map_or(Rect::EMPTY, |t| t.bounds());
            let mut region = Vec::new();
            for ty in old.y0.div_euclid(COV_TILE)..=(old.y1 - 1).div_euclid(COV_TILE) {
                for tx in old.x0.div_euclid(COV_TILE)..=(old.x1 - 1).div_euclid(COV_TILE) {
                    let tile = Rect::new(tx * COV_TILE, ty * COV_TILE, (tx + 1) * COV_TILE, (ty + 1) * COV_TILE);
                    let part = tile.intersect(&old);
                    let written = if redrawn_by_tail.contains(&tile_key((tx, ty))) {
                        tile.intersect(&tail_bounds)
                    } else if self.cov.tiles.contains_key(&tile_key((tx, ty))) {
                        tile.intersect(&bounds)
                    } else {
                        Rect::EMPTY
                    };
                    if part.is_empty() || written.contains_rect(&part) {
                        continue;
                    }
                    pre.read_region_into(part, &mut region);
                    target.write_region(part, &region);
                }
            }
        }
        self.cov.dirty.retain(|k| !redrawn_by_tail.contains(&tile_key(*k)));
        let mut dmg = old.union(&self.composite(pre, target, selection, lock_transparency, false));
        let tail_rect = tail.as_mut().map_or(Rect::EMPTY, |t| t.composite(pre, target, selection, lock_transparency, false));
        dmg = dmg.union(&tail_rect);
        (dmg, tail_rect)
    }

    /// Mark the coverage tiles over `r` for the next `composite` (e.g. to redraw over a preview).
    pub fn mark_dirty(&mut self, r: Rect) {
        if r.is_empty() {
            return;
        }
        for ty in r.y0.div_euclid(COV_TILE)..=(r.y1 - 1).div_euclid(COV_TILE) {
            for tx in r.x0.div_euclid(COV_TILE)..=(r.x1 - 1).div_euclid(COV_TILE) {
                if self.cov.tiles.contains_key(&tile_key((tx, ty))) {
                    self.cov.dirty.insert((tx, ty));
                }
            }
        }
    }

    /// The coverage tiles touched since the last call (or `composite`), as one rectangle clipped to
    /// the stroke bounds, and forget them: what a live preview that composites its own paint has
    /// to redraw.
    pub fn take_dirty_rect(&mut self) -> Rect {
        let r = self
            .cov
            .take_dirty()
            .into_iter()
            .fold(Rect::EMPTY, |acc, (tx, ty)| acc.union(&Rect::new(tx * COV_TILE, ty * COV_TILE, (tx + 1) * COV_TILE, (ty + 1) * COV_TILE)));
        if let Some(d) = self.dual.as_mut() {
            d.dirty.clear();
        }
        r.intersect(&self.bounds())
    }

    /// Final coverage over `r`, one value per pixel in rows (as [`dense_coverage`](Self::dense_coverage)
    /// over its bounds).
    pub fn coverage_in(&self, r: Rect) -> Vec<f32> {
        (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).map(move |x| (x, y))).map(|(x, y)| self.coverage_at(x, y)).collect()
    }

    /// Final stroke coverage at a pixel (stroke-level masks applied, before opacity/selection).
    pub fn coverage_at(&self, x: i32, y: i32) -> f32 {
        let c = self.cov.get(x, y);
        if c <= 0.0 {
            return 0.0;
        }
        self.ctx.stroke_mask_wet(c, self.cov.depth(x, y), self.dual.as_ref().map(|d| d.get(x, y)), x, y)
    }

    /// Whether any coverage tile overlaps `r`: outside them [`coverage_at`](Self::coverage_at) is
    /// 0, so a caller scanning a big area can skip it.
    pub fn touches(&self, r: Rect) -> bool {
        if r.is_empty() {
            return false;
        }
        let (t0x, t0y) = (r.x0.div_euclid(COV_TILE), r.y0.div_euclid(COV_TILE));
        let (t1x, t1y) = ((r.x1 - 1).div_euclid(COV_TILE), (r.y1 - 1).div_euclid(COV_TILE));
        let span = (i64::from(t1x) - i64::from(t0x) + 1).saturating_mul(i64::from(t1y) - i64::from(t0y) + 1);
        if span > self.cov.tiles.len() as i64 {
            return self.cov.tiles.keys().copied().map(tile_coords).any(|(tx, ty)| (t0x..=t1x).contains(&tx) && (t0y..=t1y).contains(&ty));
        }
        (t0y..=t1y).any(|ty| (t0x..=t1x).any(|tx| self.cov.tiles.contains_key(&tile_key((tx, ty)))))
    }

    /// Dense final coverage over the stroke bounds.
    pub fn dense_coverage(&self) -> (Rect, Vec<f32>) {
        let b = self.bounds();
        let w = b.width() as usize;
        let mut out = vec![0.0f32; w * b.height() as usize];
        for (&key, t) in &self.cov.tiles {
            let (tx, ty) = tile_coords(key);
            let tr = Rect::new(tx * COV_TILE, ty * COV_TILE, (tx + 1) * COV_TILE, (ty + 1) * COV_TILE).intersect(&b);
            for y in tr.y0..tr.y1 {
                for x in tr.x0..tr.x1 {
                    let ti = ((y - ty * COV_TILE) * COV_TILE + (x - tx * COV_TILE)) as usize;
                    let c = t.cov[ti];
                    if c > 0.0 {
                        out[(y - b.y0) as usize * w + (x - b.x0) as usize] =
                            self.ctx.stroke_mask_wet(c, t.depth.get(ti).copied(), self.dual.as_ref().map(|d| d.get(x, y)), x, y);
                    }
                }
            }
        }
        (b, out)
    }

    /// Composite the stroke buffer onto `target`, reading original pixels from `pre` (the
    /// pre-stroke surface; pass a clone of the target taken before the first `push`). With
    /// `all = false` only tiles touched since the last composite are processed (interactive use).
    /// Returns the damaged rectangle.
    pub fn composite(&mut self, pre: &Surface, target: &mut Surface, selection: Option<&Surface>, lock_transparency: bool, all: bool) -> Rect {
        let keys: Vec<(i32, i32)> = if all {
            self.cov.dirty.clear();
            let mut k: Vec<_> = self.cov.tiles.keys().copied().map(tile_coords).collect();
            k.sort_unstable();
            k
        } else {
            self.cov.take_dirty()
        };
        if let Some(d) = self.dual.as_mut() {
            d.dirty.clear();
        }
        let bounds = self.bounds();
        let fmt = target.format();
        let n = fmt.channels();
        let a_idx = alpha_index(&fmt);
        let nc = fmt.mode.color_channels();
        let b = &self.ctx.brush;
        let opacity = b.opacity.clamp(0.0, 1.0);
        let mut src = [0.0f32; 8];
        from_rgba_into(&fmt, b.color, &mut src);
        // A colour picked as CMYK paints its inks as they are in a CMYK target (#4344).
        if let (ColorMode::Cmyk, Some((rgb, inks))) = (fmt.mode, b.color_cmyk)
            && rgb == [b.color[0], b.color[1], b.color[2]]
        {
            src[..4].copy_from_slice(&inks);
        }
        if let Some(a) = a_idx {
            src[a] = b.color[3];
        }
        // 8-bit targets: the pixels the stroke changes are dithered as they are quantised, so
        // soft, low-flow strokes don't band (see `dither8`). Aliased strokes (the Pencil, the
        // Eraser's Pencil and Block modes) paint every pixel by the same amount, so they have no
        // gradient to band and are not dithered: a Pencil line at partial opacity is one flat
        // colour, as in Photoshop, not grain that a tolerance-0 Magic Wand or Paint Bucket trips on.
        let dither = fmt.sample == SampleType::U8 && !b.aliased;
        let mut dmg = Rect::EMPTY;
        // Each tile composites into a buffer of its own (a large stroke's tiles in parallel, to
        // the same pixels); the writes to the target go one by one, in order. Batches keep the
        // pending buffers few, and the pool keeps them from one composite to the next.
        const BATCH: usize = 256;
        let mut pool = std::mem::take(&mut self.regions.0);
        // The document's CMYK profile is active per thread: the workers enter the caller's, or a
        // blend mode other than Normal would convert their tiles through the built-in coated CMYK.
        let cmyk = photocraft_color::convert::active_cmyk_space();
        for batch in keys.chunks(BATCH) {
            let mut items: Vec<((i32, i32), Rect, Vec<f32>)> = batch.iter().map(|&key| (key, Rect::EMPTY, pool.pop().unwrap_or_default())).collect();
            let composite_tile = |(key, done, region): &mut ((i32, i32), Rect, Vec<f32>)| {
                let (tx, ty) = *key;
                let Some(tile) = self.cov.tiles.get(&tile_key((tx, ty))) else { return };
                let tr = Rect::new(tx * COV_TILE, ty * COV_TILE, (tx + 1) * COV_TILE, (ty + 1) * COV_TILE).intersect(&bounds);
                if tr.is_empty() {
                    return;
                }
                pre.read_region_into(tr, region);
                let sel = selection.map(|s| (s.channels(), s.read_region(tr)));
                // The Dual Brush's coverage lies on the same tile grid: one lookup per tile, not
                // one per pixel (`CoverageMap::get` reads 0 where it has no tile).
                let dual = self.dual.as_ref().map(|d| d.tiles.get(&tile_key((tx, ty))));
                // Per-dab colour rewrites the source per pixel, so each tile works on its own copy
                // that starts from the brush colour. (Before the tiles ran in parallel, one `src`
                // carried over from tile to tile; a tile without per-dab colour then painted with
                // whatever colour the previous tile's last pixel had left in it. Such a tile only
                // occurs when the stroke has no per-dab colour at all, and then `src` is never
                // rewritten, so the pixels are the same either way; the copy per tile is the
                // intended reading.)
                let mut src = src;
                let w = tr.width() as usize;
                for y in tr.y0..tr.y1 {
                    for x in tr.x0..tr.x1 {
                        let ti = ((y - ty * COV_TILE) * COV_TILE + (x - tx * COV_TILE)) as usize;
                        let c = tile.cov[ti];
                        if c <= 0.0 {
                            continue;
                        }
                        let i = (y - tr.y0) as usize * w + (x - tr.x0) as usize;
                        let m = self.ctx.stroke_mask_wet(c, tile.depth.get(ti).copied(), dual.map(|t| t.map_or(0.0, |t| t.cov[ti])), x, y);
                        let s = sel.as_ref().map_or(1.0, |(sc, v)| v[i * sc]);
                        let mut k = (m * opacity * s).min(1.0);
                        if k <= 0.0 {
                            continue;
                        }
                        if b.mode == BlendMode::Dissolve {
                            k = if hash2(x, y, b.seed) < k { 1.0 } else { 0.0 };
                            if k == 0.0 {
                                continue;
                            }
                        }
                        let px = &mut region[i * n..(i + 1) * n];
                        if b.erase {
                            if let (Some(a), false) = (a_idx, lock_transparency) {
                                px[a] *= 1.0 - k;
                            }
                            if dither {
                                dither8(px, x, y);
                            }
                            continue;
                        }
                        if lock_transparency && a_idx.is_some_and(|a| px[a] <= 0.0) {
                            continue;
                        }
                        if self.per_dab_color && !tile.col.is_empty() {
                            let p = &tile.col[ti * nc..(ti + 1) * nc];
                            for ch in 0..nc {
                                src[ch] = p[ch] / c;
                            }
                        }
                        if b.behind {
                            let Some(a) = a_idx else { continue };
                            let da = px[a];
                            if lock_transparency || da >= 1.0 {
                                continue;
                            }
                            let underneath = src[a] * k * (1.0 - da);
                            let alpha = da + underneath;
                            if alpha > 0.0 {
                                for channel in 0..a {
                                    px[channel] = (px[channel] * da + src[channel] * underneath) / alpha;
                                }
                                px[a] = alpha;
                            }
                        } else if matches!(b.mode, BlendMode::Normal | BlendMode::Dissolve) {
                            over_native(&fmt, px, &src[..n], k, lock_transparency);
                        } else {
                            let d = to_rgba(&fmt, px);
                            let sr = to_rgba(&fmt, &src[..n]);
                            let o = if lock_transparency {
                                photocraft_color::blend::composite_atop(b.mode, d, sr, k)
                            } else {
                                photocraft_color::blend::composite(b.mode, d, sr, k)
                            };
                            let mut enc = [0.0f32; 8];
                            from_rgba_into(&fmt, o, &mut enc);
                            px.copy_from_slice(&enc[..n]);
                        }
                        if dither {
                            dither8(px, x, y);
                        }
                    }
                }
                *done = tr;
            };
            for_each_item(&mut items, batch.len() * (COV_TILE * COV_TILE) as usize, |item| {
                photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || composite_tile(item))
            });
            for (_, tr, region) in items {
                if !tr.is_empty() {
                    target.write_region(tr, &region);
                    dmg = dmg.union(&tr);
                }
                pool.push(region);
            }
        }
        self.regions.0 = pool;
        if all { bounds } else { dmg }
    }
}

/// Render a whole stroke onto `target` (one-shot). Returns the damaged rectangle.
pub fn render_stroke(
    target: &mut Surface,
    brush: &BrushSettings,
    points: &[StrokePoint],
    selection: Option<&Surface>,
    lock_transparency: bool,
    zoom: f32,
) -> Rect {
    render_stroke_clipped(target, brush, points, selection, lock_transparency, zoom, None)
}

/// [`render_stroke`] that only rasterizes dabs reaching `clip` (see [`StrokeRenderer::with_clip`]).
pub fn render_stroke_clipped(
    target: &mut Surface,
    brush: &BrushSettings,
    points: &[StrokePoint],
    selection: Option<&Surface>,
    lock_transparency: bool,
    zoom: f32,
    clip: Option<Rect>,
) -> Rect {
    if points.is_empty() {
        return Rect::EMPTY;
    }
    let pre = target.clone();
    let mut r = StrokeRenderer::new(brush, Some(target.format()), zoom);
    if let Some(c) = clip {
        r = r.with_clip(c);
    }
    r.push(points);
    r.finish();
    r.composite(&pre, target, selection, lock_transparency, true)
}

/// Effective roundness and minor semi-axis of `d` (#17758: a 2 or 3 px computed Pencil tip is always the full square).
fn dab_axes(d: &Dab, aliased: bool, sampled: bool) -> (f32, f32) {
    let small_pencil = aliased && !sampled && (2.0..=3.0).contains(&(2.0 * d.radius).round());
    let ro = if small_pencil { 1.0 } else { d.roundness.max(0.5 / d.radius).min(1.0) };
    let rm = if small_pencil { d.radius.max(0.5) } else { (d.radius * ro).max(0.5) };
    (ro, rm)
}

// With zero angle, the transform only changes signs. For circles, any rotation preserves
// radial distance. Both cases can omit the transform (projection is excluded by the caller).
#[inline(never)]
fn rasterize_round(d: &Dab, rect: Rect, out: &mut [f32], profile: TipProfile, aliased: bool, rm: f32, center: (f32, f32)) {
    let (cx, cy) = center;
    let (ro, _) = dab_axes(d, aliased, false);
    let w = rect.width() as usize;
    if w == 0 {
        return;
    }
    let reach = if aliased { rm } else { profile.reach().max(rm) };
    let tip = RoundTip { cx, cy, ro, rm, reach2: (reach + 0.5) * (reach + 0.5), profile, alpha: d.alpha, aliased, x0: rect.x0, y0: rect.y0 };
    // Rows are independent: a large tip's rows run in parallel, to the same values. The serial
    // path stays a plain loop over an inlined row: the same code as before the threads (a closure
    // passed to a helper cost a small tip half its rasterization time).
    #[cfg(not(target_arch = "wasm32"))]
    if parallel(out.len()) {
        use rayon::prelude::*;
        out.par_chunks_exact_mut(w).enumerate().for_each(|(yy, row)| tip.row(yy, row));
        return;
    }
    for (yy, row) in out.chunks_exact_mut(w).enumerate() {
        tip.row(yy, row);
    }
}

/// A round tip's coverage, computed row by row (see [`rasterize_round`]).
#[derive(Clone, Copy)]
struct RoundTip {
    cx: f32,
    cy: f32,
    ro: f32,
    rm: f32,
    reach2: f32,
    profile: TipProfile,
    alpha: f32,
    aliased: bool,
    x0: i32,
    y0: i32,
}

impl RoundTip {
    /// Row `yy` of the tip's rectangle into `row`.
    #[inline(always)]
    fn row(self, yy: usize, row: &mut [f32]) {
        let dy = (self.y0 + yy as i32) as f32 + 0.5 - self.cy;
        if self.aliased {
            for (xx, dst) in row.iter_mut().enumerate() {
                let dx = (self.x0 + xx as i32) as f32 + 0.5 - self.cx;
                let d2 = (dx * self.ro).powi(2) + dy * dy;
                *dst = if d2 < self.reach2 && d2.sqrt() <= self.rm { self.alpha } else { 0.0 };
            }
        } else {
            for (xx, dst) in row.iter_mut().enumerate() {
                let dx = (self.x0 + xx as i32) as f32 + 0.5 - self.cx;
                let d2 = (dx * self.ro).powi(2) + dy * dy;
                let val = if d2 >= self.reach2 { 0.0 } else { self.profile.falloff(d2.sqrt()) };
                *dst = if val <= 0.0 { 0.0 } else { val * self.alpha };
            }
        }
    }
}

/// The general rasterizer's per-dab state, one row at a time (see [`BrushContext::rasterize_into`]).
#[derive(Clone, Copy)]
struct GeneralTip<'a> {
    ctx: &'a BrushContext,
    d: &'a Dab,
    mips: Option<&'a Mips>,
    x0: i32,
    y0: i32,
    aliased: bool,
    small: bool,
    noise: bool,
    tex_tip: bool,
    wet: bool,
    cx: f32,
    cy: f32,
    sn: f32,
    cs: f32,
    fx: f32,
    fy: f32,
    proj: Option<(f32, f32, f32)>,
    ro: f32,
    rm: f32,
    profile: TipProfile,
    reach2: f32,
    small_reach2: f32,
    level: usize,
    inv_scale: f32,
    tw: f32,
    th: f32,
    hot_x: f32,
    hot_y: f32,
    /// The Eraser's Block square `[x0, y0, x1, y1]` (see [`block_square`]), with a square tip.
    block: [i32; 4],
    /// Tests: scan every pixel of the row (read on the calling thread, see [`FULL_SCAN`]).
    full_scan: bool,
}

#[cfg(test)]
fn full_scan() -> bool {
    FULL_SCAN.with(std::cell::Cell::get)
}
#[cfg(not(test))]
fn full_scan() -> bool {
    false
}

impl GeneralTip<'_> {
    /// The pixels `first..end` of a row `w` wide (at `dy` from the centre) that a sampled tip can
    /// cover. The tip covers only part of its dab's square (the square fits any rotation), and
    /// pixel to tip is affine, so they are one run, solved from two points of the row. The run is
    /// solved for a tip grown by `SLACK` texels and two more pixels each side (rounding, at any
    /// angle), and every pixel in it still takes the exact per-pixel test in [`row`](Self::row).
    #[inline(always)]
    fn sampled_run(self, dy: f32, w: usize) -> (usize, usize) {
        const SLACK: f64 = 0.05;
        if self.full_scan || self.mips.is_none() || (self.aliased && self.ctx.brush.square) {
            return (0, w);
        }
        let at = |dx: f32| {
            let (u, v) = self.to_tip(dx, dy);
            (f64::from(u * self.inv_scale + self.hot_x), f64::from(-(v / self.ro) * self.inv_scale + self.hot_y))
        };
        let ((p0, q0), (p1, q1)) = (at(0.0), at(1.0));
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        let (min, maxs) = (-1.0 - SLACK, [f64::from(self.tw) + 1.0 + SLACK, f64::from(self.th) + 1.0 + SLACK]);
        for ((a, slope), max) in [(p0, p1 - p0), (q0, q1 - q0)].into_iter().zip(maxs) {
            if !(a.is_finite() && slope.is_finite()) {
                return (0, w);
            }
            if slope == 0.0 {
                if a < min || a > max {
                    return (0, 0);
                }
            } else {
                let (t0, t1) = ((min - a) / slope, (max - a) / slope);
                lo = lo.max(t0.min(t1));
                hi = hi.min(t0.max(t1));
            }
        }
        if lo > hi {
            return (0, 0);
        }
        // dx = x + 0.5 − cx with x = x0 + xx.
        let off = f64::from(self.cx) - 0.5 - f64::from(self.x0);
        let first = (lo + off).floor() - 2.0;
        let end = (hi + off).ceil() + 3.0;
        (first.clamp(0.0, w as f64) as usize, end.clamp(0.0, w as f64) as usize)
    }

    /// A pixel offset from the dab centre in tip space: to y-up, project, rotate by -angle, flip.
    #[inline(always)]
    fn to_tip(self, dx: f32, dy: f32) -> (f32, f32) {
        let (mut ux, mut uy) = (dx, -dy);
        if let Some((ax, ay, k)) = self.proj {
            let t = (ux * ax + uy * ay) * k;
            ux += t * ax;
            uy += t * ay;
        }
        ((ux * self.cs + uy * self.sn) * self.fx, (-ux * self.sn + uy * self.cs) * self.fy)
    }

    /// Row `yy` of the dab's rectangle into `row` (and its depth into `depth_row`).
    #[inline(always)]
    fn row(self, yy: usize, row: &mut [f32], mut depth_row: Option<&mut [f32]>) {
        let Self {
            ctx,
            d,
            mips,
            x0,
            y0,
            aliased,
            small,
            noise,
            tex_tip,
            wet,
            cx,
            cy,
            ro,
            rm,
            profile,
            reach2,
            small_reach2,
            level,
            inv_scale,
            tw,
            th,
            hot_x,
            hot_y,
            block,
            ..
        } = self;
        let b = &ctx.brush;
        let wet_hardness = if wet { ctx.wet_hardness() } else { None };
        let y = y0 + yy as i32;
        let dy = y as f32 + 0.5 - cy;
        let (first, end) = self.sampled_run(dy, row.len());
        for (xx, dst) in row.iter_mut().enumerate().take(end).skip(first) {
            let x = x0 + xx as i32;
            let dx = x as f32 + 0.5 - cx;
            let (u, v) = self.to_tip(dx, dy);
            let (mut val, rn) = match mips {
                // Block: the whole-pixel square, hard (the Eraser's Block mode).
                _ if aliased && b.square => {
                    let [bx0, by0, bx1, by1] = block;
                    if x < bx0 || x >= bx1 || y < by0 || y >= by1 {
                        continue;
                    }
                    (1.0, 0.0)
                }
                None if small => {
                    let d2 = (u * ro).powi(2) + v * v;
                    if d2 >= small_reach2 {
                        continue;
                    }
                    let mut sum = 0.0;
                    for sy in SUBPIXEL {
                        for sx in SUBPIXEL {
                            let (su, sv) = self.to_tip(dx + sx, dy + sy);
                            let sd = ((su * ro).powi(2) + sv * sv).sqrt();
                            // Each sample takes the tip's own edge, so the covered area
                            // changes smoothly with the dab's position.
                            sum += profile.falloff(sd);
                        }
                    }
                    (sum / (SUBPIXEL.len() * SUBPIXEL.len()) as f32, d2.sqrt() / rm)
                }
                None => {
                    let d2 = (u * ro).powi(2) + v * v;
                    if d2 >= reach2 {
                        continue;
                    }
                    let dd = d2.sqrt();
                    let val = if aliased { if dd <= rm { 1.0 } else { 0.0 } } else { profile.coverage(dd) };
                    // A 32-bit aliased tip can have radius 0 (one pixel or none).
                    (val, dd / rm.max(0.5))
                }
                Some(m) => {
                    let (px, py) = (u * inv_scale + hot_x, -(v / ro) * inv_scale + hot_y);
                    if px < -1.0 || py < -1.0 || px > tw + 1.0 || py > th + 1.0 {
                        continue;
                    }
                    let s = m.sample_clamped(level, px / tw, py / th);
                    let val = if aliased { if s >= 0.5 { 1.0 } else { 0.0 } } else { s };
                    (val, 1.0 - s)
                }
            };
            if val <= 0.0 {
                continue;
            }
            if noise && val < 1.0 {
                let n = hash2(x, y, NOISE_SALT ^ b.seed);
                let hard = if n < val { 1.0 } else { 0.0 };
                // A light unbiased grain, rather than near-binary dither. Solid pixels skip this.
                val += (hard - val) * 0.15;
            }
            if tex_tip {
                val = texture_combine_for_tip(b.texture.mode, val, ctx.texture_at(x, y), d.depth, mips.is_some() || aliased || b.hardness >= 1.0);
            }
            if wet {
                val = wet_coverage(val, rn, wet_hardness);
            }
            if let Some(slot) = depth_row.as_deref_mut().and_then(|dp| dp.get_mut(xx)) {
                *slot = (1.0 - rn).clamp(0.0, 1.0);
            }
            *dst = val * d.alpha;
        }
    }
}

#[cfg(test)]
mod reference;

#[cfg(test)]
mod coverage_tests;

#[cfg(test)]
mod budget_tests;

#[cfg(test)]
#[path = "mip_cache_render_tests.rs"]
mod mip_cache_tests;

#[cfg(test)]
#[path = "sampled_tip_hot_spot_tests.rs"]
mod sampled_tip_hot_spot_tests;

#[cfg(test)]
#[path = "pencil_32bit_tip_tests.rs"]
mod pencil_32bit_tip_tests;

#[cfg(test)]
#[path = "block_square_tests.rs"]
mod block_square_tests;
