//! #17315: Dual Brush in Hard Mix and Linear Height. A path through a 60 px main tip at 150 % spacing
//! with a 20 px soft dual tip at 100 % spacing; the column runs through the first dab (x 100).

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use crate::{BrushSettings, DualBrush, MaskMode, StrokePoint, render_stroke};

const COLUMN: std::ops::RangeInclusive<i32> = 68..=132;

fn stroke(brush: &BrushSettings) -> Surface {
    let points: Vec<StrokePoint> = (0..=40).map(|i| StrokePoint::new(100.0 + 5.0 * f64::from(i), 100.0, 1.0)).collect();
    let mut surface = Surface::new(PixelFormat::RGBA32F);
    render_stroke(&mut surface, brush, &points, None, false, 1.0);
    surface
}

fn main_tip(hardness: f32) -> BrushSettings {
    BrushSettings { size: 60.0, hardness, spacing: 1.5, seed: 17315, ..BrushSettings::default() }
}

fn dual_tip() -> DualBrush {
    DualBrush { enabled: true, size: 20.0, hardness: 0.0, spacing: 1.0, scatter: 0.0, count: 1, ..DualBrush::default() }
}

fn paint(mode: MaskMode, hardness: f32) -> Surface {
    stroke(&BrushSettings { dual_brush: DualBrush { mode, ..dual_tip() }, ..main_tip(hardness) })
}

/// Grey level over white paper, 0 = full black ink.
fn grey(surface: &Surface, y: i32) -> f32 {
    255.0 * (1.0 - surface.rgba(100, y)[3])
}

fn assert_column(surface: &Surface, measured: &[f32], tolerance: f32, what: &str) {
    for (y, expected) in COLUMN.step_by(4).zip(measured) {
        let actual = grey(surface, y);
        assert!((actual - expected).abs() <= tolerance, "{what}, y={y}: {actual}, measured {expected}");
    }
}

#[test]
fn hard_main_dab_stays_solid_in_hard_mix_and_linear_height() {
    // The measured Hard Mix column reads 32 at y 128 but 0 at y 72, the mirror pixel of a round dab
    // centred on y 100, so that one sample is a sub-pixel offset of the measurement, not the tip.
    let hard_mix = [255.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 255.0];
    let linear_height = [253.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 255.0];
    assert_column(&paint(MaskMode::HardMix, 1.0), &hard_mix, 8.0, "Hard Mix");
    assert_column(&paint(MaskMode::LinearHeight, 1.0), &linear_height, 8.0, "Linear Height");
}

#[test]
fn soft_main_tip_linear_height_follows_the_measured_column() {
    let measured = [215.0, 181.0, 129.0, 63.0, 0.0, 5.0, 16.0, 12.0, 2.0, 18.0, 20.0, 5.0, 1.0, 81.0, 145.0, 191.0, 221.0];
    assert_column(&paint(MaskMode::LinearHeight, 0.0), &measured, 10.0, "soft Linear Height");
}

#[test]
fn the_other_dual_modes_keep_their_combine() {
    // Each of these modes combines the plain main stroke with the plain dual stroke pixel by pixel,
    // as before #17315.
    let main = stroke(&main_tip(0.0));
    let dual = stroke(&BrushSettings { size: 20.0, hardness: 0.0, spacing: 1.0, seed: 17315, ..BrushSettings::default() });
    for mode in [MaskMode::Multiply, MaskMode::Darken, MaskMode::Overlay, MaskMode::ColorDodge, MaskMode::ColorBurn, MaskMode::LinearBurn] {
        let surface = paint(mode, 0.0);
        for y in COLUMN {
            let expected = crate::render::mask_combine(mode, main.rgba(100, y)[3], dual.rgba(100, y)[3], 1.0);
            let actual = surface.rgba(100, y)[3];
            assert!((actual - expected).abs() < 2.0 / 255.0, "{mode:?}, y={y}: {actual}, combine {expected}");
        }
    }
}

#[test]
fn unmeasured_dual_configurations_keep_the_previous_combine() {
    // Flip, Count with Both Axes and other dual tip shapes were not measured: a hard main dab in
    // Hard Mix still drops out where the dual tip is absent, as before #17315.
    let hard_mix = DualBrush { mode: MaskMode::HardMix, ..dual_tip() };
    for dual_brush in [
        DualBrush { flip: true, ..hard_mix.clone() },
        DualBrush { roundness: 0.5, ..hard_mix.clone() },
        DualBrush { both_axes: true, count: 2, ..hard_mix.clone() },
    ] {
        let surface = stroke(&BrushSettings { dual_brush: dual_brush.clone(), ..main_tip(1.0) });
        assert!(grey(&surface, 72) > 200.0, "{dual_brush:?}: {}", grey(&surface, 72));
    }
}
