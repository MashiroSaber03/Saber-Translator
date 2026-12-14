//! Brush engine: Photoshop-grade brushes (computed and sampled tips, Shape Dynamics, Scattering,
//! Texture, Dual Brush, Color Dynamics, Transfer, Brush Pose, Noise, Wet Edges, Build-up,
//! Smoothing) plus the dab machinery shared by the retouching tools.
//!
//! Strokes are data ([`Stroke`]) so they can be recorded, replayed by automation, and tested
//! deterministically: every jitter is a hash of the brush seed and the dab index ([`rng`]).
//! Dabs composite with "build-up up to stroke opacity" semantics: within one stroke, coverage
//! accumulates with flow towards each dab's opacity ceiling, and the stroke composites once at the
//! stroke opacity (Photoshop's Opacity versus Flow).
//!
//! Module map: [`brush`] (the serde model), [`dynamics`] (points → dabs), [`render`] (dabs →
//! stroke buffer → pixels), [`presets`] (built-ins), [`mixer`] (Mixer Brush), [`replace`] (Color
//! Replacement), [`retouch`] (sequential/accumulating helpers for the retouch tools).
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use photocraft_geom::{Point, Rect};
use photocraft_raster::Surface;
use serde::{Deserialize, Serialize};

pub mod bg_erase;
pub mod brush;
pub mod curve;
pub mod dynamics;
mod mip_cache;
pub mod mixer;
pub mod outline;
mod pattern_cache;
pub mod presets;
pub mod procedural;
pub mod render;
pub mod replace;
pub mod retouch;
pub mod rng;
pub mod symmetry;
pub mod tile;

pub use brush::{
    BrushPreset, BrushSettings, ColorDynamics, Control, DualBrush, Dynamic, MAX_BRUSH_SIZE, MAX_SCATTER, MaskMode, Pattern, PatternStyle, Pose, PresetCaptures,
    Scattering, SectionLocks, ShapeDynamics, Smoothing, Texture, TipShape, Transfer,
};
pub use curve::ResponseCurve;
pub use mip_cache::{mip_cache_bytes, purge_mip_cache};
pub use mixer::MixerSettings;
pub use render::{BrushContext, StrokeRenderer, UnionLive, block_square, grid_center, grid_square, render_stroke, render_stroke_clipped};
pub use tile::{GrayTile, StoredTile};

/// One input sample. Missing stylus data paints at full pressure unless Brush Pose supplies it.
/// `new` and `Default` retain explicitly supplied pressure; use `without_pressure` for a mouse.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "StrokePointData", into = "StrokePointData")]
pub struct StrokePoint {
    pub x: f64,
    pub y: f64,
    /// 0..1, with 1 as the fallback when pressure is absent.
    pub pressure: f32,
    /// Whether `pressure` was supplied, rather than the fallback for an input without pen data.
    pub pressure_present: bool,
    /// Degrees -90..90 (W3C Pointer Events `tiltX`/`tiltY`).
    pub tilt_x: f32,
    pub tilt_y: f32,
    /// Barrel rotation in degrees 0..360.
    pub rotation: f32,
    /// Airbrush stylus wheel 0..1.
    pub wheel: f32,
    /// Timestamp in milliseconds (airbrush build-up and smoothing catch-up).
    pub time: f64,
}

impl Default for StrokePoint {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, pressure: 1.0, pressure_present: true, tilt_x: 0.0, tilt_y: 0.0, rotation: 0.0, wheel: 1.0, time: 0.0 }
    }
}

impl StrokePoint {
    /// A sample with explicitly supplied pressure, including a pen reporting exactly 1.
    pub fn new(x: f64, y: f64, pressure: f32) -> Self {
        Self { x, y, pressure, ..Default::default() }
    }

    /// A sample without pen pressure. Brush Pose can supply its pressure when enabled.
    pub fn without_pressure(x: f64, y: f64) -> Self {
        Self { x, y, pressure_present: false, ..Default::default() }
    }
}

// Keep pressure and its provenance independent: an absent sample can still carry a numeric value.
// Ordinary mouse pressure may omit the fallback 1; a false marker preserves its absence on replay.
// A present `null` pressure remains invalid.
#[derive(Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct StrokePointData {
    x: f64,
    y: f64,
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "present_pressure")]
    pressure: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pressure_present: Option<bool>,
    tilt_x: f32,
    tilt_y: f32,
    rotation: f32,
    wheel: f32,
    time: f64,
}

fn present_pressure<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f32>, D::Error> {
    f32::deserialize(d).map(Some)
}

impl Default for StrokePointData {
    fn default() -> Self {
        // Neutral provenance infers from pressure; missing stylus wheel retains its legacy 1.
        Self { x: 0.0, y: 0.0, pressure: None, pressure_present: None, tilt_x: 0.0, tilt_y: 0.0, rotation: 0.0, wheel: 1.0, time: 0.0 }
    }
}

impl From<StrokePointData> for StrokePoint {
    fn from(p: StrokePointData) -> Self {
        Self {
            x: p.x,
            y: p.y,
            pressure: p.pressure.unwrap_or(1.0),
            pressure_present: p.pressure_present.unwrap_or(p.pressure.is_some()),
            tilt_x: p.tilt_x,
            tilt_y: p.tilt_y,
            rotation: p.rotation,
            wheel: p.wheel,
            time: p.time,
        }
    }
}

impl From<StrokePoint> for StrokePointData {
    fn from(p: StrokePoint) -> Self {
        Self {
            x: p.x,
            y: p.y,
            pressure: (p.pressure_present || p.pressure != 1.0).then_some(p.pressure),
            pressure_present: (!p.pressure_present).then_some(false),
            tilt_x: p.tilt_x,
            tilt_y: p.tilt_y,
            rotation: p.rotation,
            wheel: p.wheel,
            time: p.time,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    pub brush: BrushSettings,
    pub points: Vec<StrokePoint>,
}

/// A dab placed along the stroke (after dynamics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dab {
    pub center: Point,
    pub radius: f32,
    /// Flow: per-dab build-up amount.
    pub alpha: f32,
    /// Radians, counter-clockwise.
    pub angle: f32,
    pub roundness: f32,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Opacity ceiling this dab builds up to (Transfer › Opacity).
    pub opacity: f32,
    /// Straight RGBA paint colour (Color Dynamics).
    pub color: [f32; 4],
    /// Texture depth for per-tip texturing.
    pub depth: f32,
    /// Position in the stroke (0 = first).
    pub index: u64,
    /// Brush Projection: direction (radians, counter-clockwise, y up) along which the tip is
    /// foreshortened, and the factor (1 = no projection).
    pub proj_angle: f32,
    pub proj_scale: f32,
    /// Mixer Brush multipliers of Wet and Mix (Transfer › Wetness/Mix Jitter), 1 = as set.
    pub wet: f32,
    pub mix: f32,
    /// The pen pressure at this dab (0..1, 1 for an input without pen data), for effects whose
    /// own setting follows it, like Color Replacement's Tolerance control (#17786).
    pub pressure: f32,
}

impl Dab {
    /// A plain round dab.
    pub fn round(center: Point, radius: f32, alpha: f32) -> Self {
        Self {
            center,
            radius,
            alpha,
            angle: 0.0,
            roundness: 1.0,
            flip_x: false,
            flip_y: false,
            opacity: 1.0,
            color: [0.0, 0.0, 0.0, 1.0],
            depth: 1.0,
            index: 0,
            proj_angle: 0.0,
            proj_scale: 1.0,
            wet: 1.0,
            mix: 1.0,
            pressure: 1.0,
        }
    }
}

/// All primary dabs of a stroke (smoothing, pose, spacing, build-up and dynamics applied).
pub fn dabs(stroke: &Stroke) -> Vec<Dab> {
    let mut g = dynamics::DabGenerator::new(&stroke.brush, 1.0);
    let (mut out, mut dual) = (Vec::new(), Vec::new());
    g.push(&stroke.points, &mut out, &mut dual);
    g.finish(&mut out, &mut dual);
    out
}

/// Photoshop's round tip, measured (Photoshop 27.11, single dabs at Spacing 1000 %, hardness 0–100
/// at 40 px and checked at 100, 9 and 3 px): a solid core of radius `r0 · R`, then a Gaussian
/// shoulder `exp(-((d − r0) / s)²)` of width `s · R`, both by hardness (0, 0.1, … 1). A soft tip
/// reaches well past its nominal radius (hardness 0 is a Gaussian of σ ≈ 0.47 R: 8 % at 1.05 R).
const TIP_SHAPE: [(f32, f32); 11] =
    [(0.00, 0.664), (0.14, 0.58), (0.28, 0.50), (0.40, 0.44), (0.52, 0.36), (0.63, 0.29), (0.70, 0.24), (0.78, 0.19), (0.84, 0.15), (0.89, 0.11), (1.00, 0.0)];

/// Photoshop's anti-aliased edge: the shoulder never narrows below this many pixels, and the core
/// stays this far inside the radius (a hardness-100 tip is a disc with a ~1 px soft edge at any size).
const TIP_EDGE_PX: f32 = 1.2;

/// The core radius and shoulder width (both in pixels) of a round tip of `radius` and `hardness`.
#[inline]
pub fn tip_shape(radius: f32, hardness: f32) -> (f32, f32) {
    let h = if hardness.is_nan() { 0.0 } else { hardness.clamp(0.0, 1.0) } * 10.0;
    let i = (h.floor() as usize).min(9);
    let t = h - i as f32;
    let (a, b) = (TIP_SHAPE[i], TIP_SHAPE[i + 1]);
    let (r0, s) = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
    let radius = if radius.is_finite() { radius.max(0.0) } else { 0.0 };
    // A tip of a few pixels keeps a narrower edge, so a small hard dab stays solid in the middle.
    // Never sharper than a quarter pixel, the small-tip supersampling step.
    let edge = TIP_EDGE_PX.min(0.3 * radius).max(0.25);
    ((r0 * radius).min(radius - edge).max(0.0), (s * radius).max(edge).max(1e-3))
}

/// Dab-invariant round-tip geometry, shared by all pixels and subpixel samples.
#[derive(Clone, Copy)]
pub(crate) struct TipProfile {
    core: f32,
    shoulder: f32,
    reach: f32,
    /// Shoulder exponent: 2 is the Gaussian every tip uses; the soft Eraser under Airbrush is steeper.
    power: f32,
}

/// The measured soft Eraser tip held still under Airbrush (#17663): the shoulder width as a share of
/// the radius and its exponent. Mid radius erases more than the Gaussian (+16 px of a 40 px tip
/// removes about a third of Flow per dab, not a fifth) while the rim still fades as before.
const ERASER_BUILD_UP_SHOULDER: f32 = 0.75;
const ERASER_BUILD_UP_POWER: f32 = 2.3;

impl TipProfile {
    #[inline]
    pub(crate) fn new(radius: f32, hardness: f32) -> Self {
        let (core, shoulder) = tip_shape(radius, hardness);
        Self { core, shoulder, reach: core + 2.6 * shoulder, power: 2.0 }
    }

    /// The round tip of an Eraser with Airbrush on: a hardness-0 tip takes the measured steeper
    /// shoulder ([`ERASER_BUILD_UP_SHOULDER`]); every other hardness keeps [`Self::new`] (not measured).
    #[inline]
    pub(crate) fn eraser_build_up(radius: f32, hardness: f32) -> Self {
        if hardness != 0.0 {
            return Self::new(radius, hardness);
        }
        let shoulder = (ERASER_BUILD_UP_SHOULDER * radius.max(0.0)).max(tip_shape(radius, hardness).1);
        // Where `exp(-x^power)` drops below ~0.1 %, as `tip_reach` does for the Gaussian.
        Self { core: 0.0, shoulder, reach: shoulder * 6.76f32.powf(1.0 / ERASER_BUILD_UP_POWER), power: ERASER_BUILD_UP_POWER }
    }

    #[inline]
    pub(crate) fn reach(self) -> f32 {
        self.reach
    }

    #[inline]
    pub(crate) fn falloff(self, d: f32) -> f32 {
        if d <= self.core {
            return 1.0;
        }
        // Keep division: multiplying by a cached reciprocal changes coverage bits.
        let x = (d - self.core) / self.shoulder;
        if self.power == 2.0 { soft_exp(x * x) } else { soft_exp(x.powf(self.power)) }
    }

    #[inline]
    pub(crate) fn coverage(self, d: f32) -> f32 {
        if d.is_nan() || d >= self.reach + 0.5 {
            return 0.0;
        }
        self.falloff(d)
    }
}

/// `exp(-u)` as `(1 − u/64)⁶⁴` by six squarings: within 1/255 of `exp` where it matters, exact
/// arithmetic (the same on every platform) and exactly 0 from `u = 64`.
#[inline]
fn soft_exp(u: f32) -> f32 {
    let mut g = (1.0 - u / 64.0).clamp(0.0, 1.0);
    for _ in 0..6 {
        g *= g;
    }
    g
}

/// Opacity of a round tip at distance `d` from its centre, edge included (see [`tip_shape`]).
#[inline]
pub fn tip_falloff(d: f32, radius: f32, hardness: f32) -> f32 {
    TipProfile::new(radius, hardness).falloff(d)
}

/// How far from its centre a round tip still paints (where [`tip_falloff`] drops below ~0.1 %).
#[inline]
pub fn tip_reach(radius: f32, hardness: f32) -> f32 {
    let (r0, s) = tip_shape(radius, hardness);
    r0 + 2.6 * s
}

/// Distance from the centre where [`tip_falloff`] drops to 50 %: the contour Preferences ›
/// Cursors › Normal Brush Tip outlines. `(1 − u/64)⁶⁴ = ½` at `u = 64 (1 − ½^(1/64))`.
#[inline]
pub fn half_coverage_radius(radius: f32, hardness: f32) -> f32 {
    let (r0, s) = tip_shape(radius, hardness);
    let u = 64.0 * (1.0 - 0.5f32.powf(1.0 / 64.0));
    r0 + s * u.sqrt()
}

/// Coverage of a round dab at distance `d` from its centre.
#[inline]
pub fn dab_coverage(d: f32, radius: f32, hardness: f32) -> f32 {
    TipProfile::new(radius, hardness).coverage(d)
}

/// Rasterize a stroke onto `target`, optionally limited by a selection (grayscale coverage surface).
/// Returns the damaged rectangle.
pub fn apply_stroke(target: &mut Surface, stroke: &Stroke, selection: Option<&Surface>, lock_transparency: bool) -> Rect {
    render_stroke(target, &stroke.brush, &stroke.points, selection, lock_transparency, 1.0)
}

/// Exponential moving-average smoothing of input points (Photoshop's "Smoothing" %, simplified).
pub fn smooth(points: &[StrokePoint], amount: f32) -> Vec<StrokePoint> {
    let a = (1.0 - amount.clamp(0.0, 0.95)) as f64;
    let mut out = Vec::with_capacity(points.len());
    let mut cur: Option<StrokePoint> = None;
    for p in points {
        let n = match cur {
            None => *p,
            Some(c) => StrokePoint { x: c.x + (p.x - c.x) * a, y: c.y + (p.y - c.y) * a, ..*p },
        };
        out.push(n);
        cur = Some(n);
    }
    if let (Some(last), Some(end)) = (out.last_mut(), points.last()) {
        *last = *end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::PixelFormat;

    fn stroke(points: &[(f64, f64)], size: f32) -> Stroke {
        Stroke {
            brush: BrushSettings { size, pressure_size: false, ..Default::default() },
            points: points.iter().map(|&(x, y)| StrokePoint::new(x, y, 1.0)).collect(),
        }
    }

    #[test]
    fn dab_spacing() {
        let s = stroke(&[(0.0, 0.0), (100.0, 0.0)], 10.0);
        let d = dabs(&s);
        // spacing 0.1 * 10px = 1px → ~101 dabs
        assert!((95..=105).contains(&d.len()), "{}", d.len());
        let s = Stroke { brush: BrushSettings { spacing: 1.0, pressure_size: false, size: 10.0, ..Default::default() }, ..s };
        assert_eq!(dabs(&s).len(), 11);
    }

    #[test]
    fn coverage_profile() {
        assert_eq!(dab_coverage(0.0, 10.0, 1.0), 1.0);
        assert_eq!(dab_coverage(20.0, 10.0, 1.0), 0.0);
        let soft_mid = dab_coverage(5.0, 10.0, 0.0);
        assert!(soft_mid > 0.2 && soft_mid < 0.8);
        // A hard tip is opaque to just inside its radius and gone 1 px outside it.
        assert!(dab_coverage(8.5, 10.0, 1.0) > 0.99 && dab_coverage(9.5, 10.0, 1.0) > 0.5);
        assert!(dab_coverage(11.0, 10.0, 1.0) < 0.05);
    }

    #[test]
    fn hard_brush_paints_solid_line() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        let dmg = apply_stroke(&mut s, &stroke(&[(10.0, 10.0), (90.0, 10.0)], 8.0), None, false);
        assert!(dmg.contains(50, 10));
        assert_eq!(s.pixel(50, 10), vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(s.pixel(50, 30)[3], 0.0);
    }

    #[test]
    fn opacity_caps_overlap() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        let mut st = stroke(&[(10.0, 10.0), (60.0, 10.0), (10.0, 10.0)], 10.0);
        st.brush.opacity = 0.5;
        apply_stroke(&mut s, &st, None, false);
        let a = s.pixel(30, 10)[3];
        assert!((a - 0.5).abs() < 0.02, "{a}");
    }

    #[test]
    fn selection_limits_paint() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        let mut sel = Surface::new(PixelFormat::GRAY8);
        sel.fill_rect(Rect::new(0, 0, 50, 100), &[1.0]);
        apply_stroke(&mut s, &stroke(&[(10.0, 10.0), (90.0, 10.0)], 8.0), Some(&sel), false);
        assert_eq!(s.pixel(20, 10)[3], 1.0);
        assert_eq!(s.pixel(70, 10)[3], 0.0);
    }

    #[test]
    fn eraser_removes_alpha() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.fill_rect(Rect::new(0, 0, 100, 20), &[1.0, 0.0, 0.0, 1.0]);
        let mut st = stroke(&[(10.0, 10.0), (90.0, 10.0)], 8.0);
        st.brush.erase = true;
        apply_stroke(&mut s, &st, None, false);
        assert_eq!(s.pixel(50, 10)[3], 0.0);
        assert_eq!(s.pixel(50, 1)[3], 1.0);
    }

    #[test]
    fn lock_transparency_preserves_alpha() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.fill_rect(Rect::new(0, 0, 50, 20), &[1.0, 1.0, 1.0, 1.0]);
        apply_stroke(&mut s, &stroke(&[(10.0, 10.0), (90.0, 10.0)], 8.0), None, true);
        assert_eq!(s.pixel(20, 10), vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(s.pixel(70, 10)[3], 0.0);
    }

    #[test]
    fn lock_transparency_blends_source_atop_on_semi_transparent_pixels() {
        // Half-transparent white under a black stroke at 50%: the colour moves halfway (Photoshop's
        // source-atop), not by the source-over weight 0.5 / 0.75 (#5783).
        for f in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F] {
            for mode in [photocraft_color::BlendMode::Normal, photocraft_color::BlendMode::Multiply] {
                let mut s = Surface::new(f);
                s.fill_rect(Rect::new(0, 0, 100, 20), &[1.0, 1.0, 1.0, 0.5]);
                let mut st = stroke(&[(10.0, 10.0), (90.0, 10.0)], 8.0);
                st.brush.opacity = 0.5;
                st.brush.mode = mode;
                apply_stroke(&mut s, &st, None, true);
                let p = s.rgba(50, 10);
                assert!((p[0] - 0.5).abs() < 0.01 && (p[3] - 0.5).abs() < 0.01, "{f:?} {mode:?} {p:?}");
            }
        }
    }

    #[test]
    fn pressure_changes_size() {
        let mut st = stroke(&[(0.0, 0.0), (100.0, 0.0)], 20.0);
        st.brush.pressure_size = true;
        st.points[0].pressure = 0.1;
        st.points[1].pressure = 1.0;
        let d = dabs(&st);
        assert!(d.first().unwrap().radius < d.last().unwrap().radius);
    }

    #[test]
    fn smoothing_keeps_endpoints() {
        let pts: Vec<StrokePoint> = (0..20).map(|i| StrokePoint::new(i as f64, if i % 2 == 0 { 0.0 } else { 10.0 }, 1.0)).collect();
        let s = smooth(&pts, 0.8);
        assert_eq!(s.first(), pts.first());
        assert_eq!(s.last(), pts.last());
        let jitter: f64 = s[1..19].iter().map(|p| (p.y - 5.0).abs()).sum();
        let orig: f64 = pts[1..19].iter().map(|p| (p.y - 5.0).abs()).sum();
        assert!(jitter < orig);
    }

    #[test]
    fn works_at_all_depths() {
        for f in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F, PixelFormat::GRAYA8, PixelFormat::CMYKA8] {
            let mut s = Surface::new(f);
            let mut st = stroke(&[(5.0, 5.0), (40.0, 5.0)], 6.0);
            st.brush.color = [1.0, 1.0, 1.0, 1.0];
            apply_stroke(&mut s, &st, None, false);
            let rgba = s.rgba(20, 5);
            assert!(rgba[3] > 0.99 && rgba[0] > 0.98, "{f:?} {rgba:?}");
        }
    }
}

#[cfg(test)]
mod airbrush_rate_tests;

#[cfg(test)]
mod brush_tests;
#[cfg(test)]
mod eraser_soft_build_up_falloff_tests;
#[cfg(test)]
mod mixer_click_empty_layer_tests;
#[cfg(test)]
mod mixer_load_supply_tests;

#[cfg(test)]
mod smoothing_catch_up_default_tests;

#[cfg(test)]
mod brush_texture_hard_mix_tests;

#[cfg(test)]
mod brush_dual_hard_mix_tests;

#[cfg(test)]
mod brush_texture_depth_fade_tests;

#[cfg(test)]
mod brush_spacing_elliptic_tip_tests;

#[cfg(test)]
mod brush_pose_no_pen_tests;

#[cfg(test)]
mod brush_pose_tilt_rotation_fallback_tests;

#[cfg(test)]
mod brush_flip_jitter_tests;

#[cfg(test)]
mod brush_roundness_jitter_tests;

#[cfg(test)]
mod brush_spacing_fade_size_tests;

#[cfg(test)]
mod brush_noise_strength_tests;

#[cfg(test)]
mod brush_size_fade_end_tests;

#[cfg(test)]
mod pencil_pressure_min_width_tests;

#[cfg(test)]
mod brush_wet_edges_profile_tests;

#[cfg(test)]
mod pressure_toggle_override_tests;

#[cfg(test)]
mod symmetry_diagonal_angle_tests;

#[cfg(test)]
mod pencil_small_tip_square_tests;
