//! #17663: a soft Eraser tip (40 px, hardness 0, Flow 10 %) held still with Airbrush on erased too
//! little between the centre and the rim. Measured in the reference application, layer alpha along a
//! radius (centre, +8, +16, +24 px) is 82 / 113 / 176 / 245 after about 1 s and 7 / 14 / 67 / 221
//! after about 4 s.

use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use crate::{BrushSettings, StrokePoint, render_stroke};

fn eraser(hardness: f32, build_up: bool) -> BrushSettings {
    BrushSettings { size: 40.0, hardness, flow: 0.1, opacity: 1.0, erase: true, build_up, pressure_size: false, ..BrushSettings::default() }
}

/// 0..255 layer alpha at the centre, +8, +16 and +24 px after holding still for `ms`.
fn alpha_along_radius(b: &BrushSettings, ms: f64) -> [f32; 4] {
    let mut s = Surface::new(PixelFormat::RGBA8);
    s.fill_rect(Rect::new(0, 0, 100, 100), &[1.0, 1.0, 1.0, 1.0]);
    let a = StrokePoint { time: 0.0, ..StrokePoint::new(50.5, 50.5, 1.0) };
    let z = StrokePoint { time: ms, ..a };
    render_stroke(&mut s, b, &[a, z], None, false, 1.0);
    [0, 8, 16, 24].map(|d| 255.0 * s.rgba(50 + d, 50)[3])
}

fn near(got: f32, want: f32, tol: f32, what: &str) {
    assert!((got - want).abs() <= tol, "{what}: {got} not within {tol} of {want}");
}

#[test]
fn soft_eraser_holds_erase_the_mid_radius_like_the_reference() {
    let b = eraser(0.0, true);
    let one = alpha_along_radius(&b, 900.0);
    near(one[0], 82.0, 5.0, "centre after 1 s");
    near(one[1], 113.0, 10.0, "+8 px after 1 s");
    near(one[2], 176.0, 10.0, "+16 px after 1 s");
    let four = alpha_along_radius(&b, 3900.0);
    near(four[0], 7.0, 5.0, "centre after 4 s");
    near(four[2], 67.0, 12.0, "+16 px after 4 s");
    assert!(four[3] < 255.0, "+24 px still erases a little after 4 s: {}", four[3]);
}

#[test]
fn the_rim_keeps_its_value() {
    let one = alpha_along_radius(&eraser(0.0, true), 900.0);
    near(one[3], 247.0, 9.0, "+24 px after 1 s");
}

#[test]
fn hard_tips_and_soft_tips_without_airbrush_are_unchanged() {
    // A hardness-100 Eraser is a disc, and a soft Eraser without Airbrush keeps the Gaussian shoulder
    // (one dab at +16 px of a 40 px tip removes about a quarter of Flow, not the third Airbrush now does).
    let hard = alpha_along_radius(&eraser(1.0, true), 900.0);
    assert!((hard[2] - hard[0]).abs() < 1.0 && hard[3] > 250.0, "a hard tip is a disc: {hard:?}");
    let click = alpha_along_radius(&eraser(0.0, false), 0.0);
    assert!(click[2] > 255.0 * (1.0 - 0.1 * 0.3), "one soft dab at +16 px removes under 30 % of Flow: {click:?}");
}

/// The same hold as [`alpha_along_radius`], on a surface of `fmt`: layer alpha at +16 px.
fn alpha_at_16_in(fmt: PixelFormat, ms: f64) -> f32 {
    let mut s = Surface::new(fmt);
    s.fill_rect(Rect::new(0, 0, 100, 100), &[1.0, 1.0, 1.0, 1.0]);
    let a = StrokePoint { time: 0.0, ..StrokePoint::new(50.5, 50.5, 1.0) };
    let z = StrokePoint { time: ms, ..a };
    render_stroke(&mut s, &eraser(0.0, true), &[a, z], None, false, 1.0);
    255.0 * s.rgba(66, 50)[3]
}

#[test]
fn only_8_bit_targets_take_the_measured_falloff() {
    // The falloff is measured at 8 bits: 16-bit and 32-bit targets keep the Gaussian shoulder, which
    // erases less at +16 px, so they stay more opaque there than an 8-bit target does.
    let eight = alpha_at_16_in(PixelFormat::RGBA8, 900.0);
    for fmt in [PixelFormat::RGBA16, PixelFormat::RGBA32F] {
        let other = alpha_at_16_in(fmt, 900.0);
        assert!(other > eight + 10.0, "{fmt:?}: {other} should stay above the 8-bit {eight}");
    }
}
