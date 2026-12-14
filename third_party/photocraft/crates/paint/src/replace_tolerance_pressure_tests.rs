//! #17786: with the Tolerance control on Pen Pressure each dab replaces only the colours within
//! Tolerance x its pen pressure, as the reference application measures on a ladder of stripes.

use super::*;
use crate::{BrushSettings, StrokePoint};
use photocraft_color::PixelFormat;

/// Stripes, 5 px tall, stripe i = (128, 5 i, 128): each 5 green levels further from stripe 0.
const STRIPES: i32 = 35;
const STRIPE_H: i32 = 5;
/// The ladder's middle row, where the strokes run.
const MID: f64 = (STRIPES * STRIPE_H) as f64 / 2.0;

fn stripe(i: i32) -> [f32; 4] {
    [128.0 / 255.0, (5 * i) as f32 / 255.0, 128.0 / 255.0, 1.0]
}

/// The ladder across `width` px after a stroke through `points`: Background Swatch on stripe 0's
/// colour, Discontiguous, Color mode with blue.
fn ladder(width: i32, size: f32, pressure_size: bool, tolerance: f32, control: ToleranceControl, points: Vec<StrokePoint>) -> Surface {
    let fmt = PixelFormat::RGBA8;
    let mut s = Surface::new(fmt);
    for i in 0..STRIPES {
        s.fill_rect(Rect::new(0, i * STRIPE_H, width, (i + 1) * STRIPE_H), &photocraft_raster::from_rgba(&fmt, stripe(i)));
    }
    let stroke = Stroke { brush: BrushSettings { size, hardness: 1.0, spacing: 0.25, pressure_size, ..Default::default() }, points };
    let rs = ReplaceSettings {
        mode: ReplaceMode::Color,
        sampling: Sampling::BackgroundSwatch,
        limits: Limits::Discontiguous,
        tolerance: tolerance / 100.0,
        tolerance_control: control,
        color: [0.0, 0.0, 1.0, 1.0],
        background: stripe(0),
        ..Default::default()
    };
    apply_color_replacement(&mut s, &stroke, &rs, None, false).expect("the stroke fits");
    s
}

/// Whether stripe i changed in column `x`.
fn changed(s: &Surface, x: i32, i: i32) -> bool {
    let c = s.rgba(x, i * STRIPE_H + STRIPE_H / 2);
    let want = stripe(i);
    (0..3).any(|k| ((c[k] - want[k]) * 255.0).abs() >= 0.5)
}

/// The highest stripe changed in column `x` (-1: none). Stripes below it change too.
fn reach(s: &Surface, x: i32) -> i32 {
    let top = (0..STRIPES).rev().find(|&i| changed(s, x, i)).unwrap_or(-1);
    for i in 0..top {
        assert!(changed(s, x, i), "column {x}: stripe {i} kept while stripe {top} changed");
    }
    top
}

/// One click at pressure `p` with a 281 px tip, which covers the whole ladder.
fn click(tolerance: f32, control: ToleranceControl, point: StrokePoint) -> i32 {
    let s = ladder(300, 281.0, false, tolerance, control, vec![StrokePoint { x: 150.0, y: MID, ..point }]);
    reach(&s, 150)
}

fn pen(p: f32) -> StrokePoint {
    StrokePoint::new(0.0, 0.0, p)
}

#[test]
fn pen_pressure_scales_the_tolerance_of_a_click() {
    // The reference's ladder (+-1 stripe): (Tolerance, pressure, highest stripe replaced).
    for (tolerance, p, want) in [(100.0, 0.1, 5), (100.0, 0.5, 25), (50.0, 0.25, 6), (50.0, 0.5, 12), (50.0, 1.0, 26)] {
        let got = click(tolerance, ToleranceControl::PenPressure, pen(p));
        assert!((got - want).abs() <= 1, "Tolerance {tolerance} at pressure {p}: stripes 0..{got}, the reference 0..{want}");
    }
}

#[test]
fn a_very_light_pen_replaces_only_the_matching_colour() {
    // Tolerance 2 %: the reference keeps stripe 1 too; the +-1 stripe of the other readings lets
    // its edge pixels, at the very end of the soft falloff, take a trace of the colour.
    assert!(click(100.0, ToleranceControl::PenPressure, pen(0.02)) <= 1);
}

#[test]
fn off_the_mouse_and_the_stylus_wheel_keep_the_full_tolerance() {
    let full = click(100.0, ToleranceControl::Off, pen(1.0));
    assert_eq!(full, STRIPES - 1, "Tolerance 100 replaces every stripe under the tip");
    assert_eq!(click(100.0, ToleranceControl::Off, pen(0.1)), full, "Off ignores the pressure");
    assert_eq!(click(100.0, ToleranceControl::StylusWheel, pen(0.1)), full, "Stylus Wheel without wheel data ignores it");
    assert_eq!(click(100.0, ToleranceControl::PenPressure, StrokePoint::without_pressure(0.0, 0.0)), full, "the mouse");
    // A lower Tolerance with the mouse stays where it is without the control.
    let mouse = click(50.0, ToleranceControl::PenPressure, StrokePoint::without_pressure(0.0, 0.0));
    assert_eq!(mouse, click(50.0, ToleranceControl::Off, pen(0.3)));
}

#[test]
fn a_pressure_ramp_grades_the_tolerance_dab_by_dab() {
    // 0.1 -> 1.0 from x 100 to x 500 with a 201 px tip at Tolerance 100.
    let pts = (0..=40).map(|k| StrokePoint::new(100.0 + 10.0 * f64::from(k), MID, 0.1 + 0.9 * k as f32 / 40.0)).collect();
    let s = ladder(700, 201.0, false, 100.0, ToleranceControl::PenPressure, pts);
    // The stripes changed in a column. Its rows far from the stroke are covered only by the dabs
    // right at it, those near the stroke also by the firmer dabs up to 100 px further on, so the
    // changed stripes needn't be one run from stripe 0 here.
    let count = |x: i32| (0..STRIPES).filter(|&i| changed(&s, x, i)).count();
    let counts: Vec<usize> = [100, 150, 200, 250].iter().map(|&x| count(x)).collect();
    assert!(counts.windows(2).all(|w| w[0] < w[1]), "more stripes change as the pressure grows: {counts:?}");
    assert!(counts[3] < STRIPES as usize, "short of full pressure, some stripes stay: {counts:?}");
    assert_eq!(reach(&s, 500), STRIPES - 1, "full pressure replaces everything under the tip");
}

#[test]
fn size_and_tolerance_follow_the_pen_together() {
    // At pressure 0.5 the 281 px tip shrinks to about 140 px (rows MID +- 70) and the Tolerance
    // 100 to 50 (stripes 0..25).
    let both = ladder(300, 281.0, true, 100.0, ToleranceControl::PenPressure, vec![StrokePoint::new(150.0, MID, 0.5)]);
    let size_only = ladder(300, 281.0, true, 100.0, ToleranceControl::Off, vec![StrokePoint::new(150.0, MID, 0.5)]);
    let tolerance_only = ladder(300, 281.0, false, 100.0, ToleranceControl::PenPressure, vec![StrokePoint::new(150.0, MID, 0.5)]);
    let (near_top, middle, near_bottom) = (1, 12, 31);
    assert!(changed(&tolerance_only, 150, near_top) && !changed(&both, 150, near_top), "the smaller tip misses the top stripes");
    assert!(changed(&size_only, 150, near_bottom) && !changed(&both, 150, near_bottom), "the lower tolerance keeps the far stripes");
    assert!(changed(&both, 150, middle), "inside both, the stripe is replaced");
}
