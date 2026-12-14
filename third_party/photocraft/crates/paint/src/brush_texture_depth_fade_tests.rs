//! Texture Depth Fade rises into the pattern; the other Fade controls still fade out.

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use crate::dynamics::{DabBuilder, StepInput};
use crate::rng::{rand01, stream};
use crate::{
    BrushSettings, Control, Dab, Dynamic, GrayTile, MaskMode, Pattern, ShapeDynamics, Smoothing, Stroke, StrokePoint, Texture, Transfer, dabs, render_stroke,
};

fn brush() -> BrushSettings {
    BrushSettings {
        size: 60.0,
        hardness: 1.0,
        spacing: 1.5,
        smoothing: Smoothing { enabled: false, ..Default::default() },
        texture: Texture {
            enabled: true,
            each_tip: true,
            mode: MaskMode::Subtract,
            depth: 1.0,
            pattern: Pattern::Tile(GrayTile::from_fn(16, 16, |x, _| if x < 8 { 64.0 / 255.0 } else { 192.0 / 255.0 })),
            depth_jitter: Dynamic { control: Control::Fade, fade_steps: 10, ..Default::default() },
            ..Default::default()
        },
        ..Default::default()
    }
}

fn steps(brush: &BrushSettings, count: u64) -> Vec<Dab> {
    let mut builder = DabBuilder::new(brush);
    let mut out = Vec::new();
    for step in 0..count {
        builder.build(&StepInput { point: StrokePoint::new(100.0 + step as f64 * 90.0, 100.0, 1.0), direction: 0.0, initial_direction: 0.0, step }, &mut out);
    }
    out
}

#[test]
fn texture_depth_fade_rises_from_minimum_and_holds() {
    for (depth, minimum, fade_steps) in [(1.0, 0.0, 10), (0.8, 0.25, 10), (1.0, 0.0, 0)] {
        let mut b = brush();
        b.texture.depth = depth;
        b.texture.depth_jitter.minimum = minimum;
        b.texture.depth_jitter.fade_steps = fade_steps;
        let dabs = steps(&b, 14);
        for (i, dab) in dabs.iter().enumerate() {
            let ramp = (i as f32 / fade_steps.max(1) as f32).min(1.0);
            let expected = depth * (minimum + (1.0 - minimum) * ramp);
            assert!((dab.depth - expected).abs() < 1e-6, "step {i}, minimum {minimum}, fade {fade_steps}: {} != {expected}", dab.depth);
        }
        b.texture.each_tip = false;
        assert!(steps(&b, 14).iter().all(|dab| dab.depth == depth));
    }
}

#[test]
fn texture_depth_fade_subtract_stripes_start_solid_and_gain_texture() {
    let b = brush();
    let points = vec![StrokePoint::new(100.0, 100.0, 1.0), StrokePoint::new(1270.0, 100.0, 1.0)];
    let dabs = dabs(&Stroke { brush: b.clone(), points: points.clone() });
    assert!(dabs.len() >= 14);
    let mut surface = Surface::new(PixelFormat::RGBA32F);
    render_stroke(&mut surface, &b, &points, None, false, 1.0);
    for (i, dab) in dabs.iter().take(14).enumerate() {
        let ramp = (i as f32 / 10.0).min(1.0);
        assert!((dab.depth - ramp).abs() < 1e-6, "dab {i}: {}", dab.depth);
        for (offset, pattern_level) in [(0, 64.0), (8, 192.0)] {
            // Sample the middle of each document-aligned stripe, safely inside the hard tip.
            let x = (dab.center.x as i32).div_euclid(16) * 16 + offset + 4;
            let rgba = surface.rgba(x, 100);
            let composite_grey = (1.0 - rgba[3]) * 255.0;
            let expected = pattern_level * ramp;
            assert!((composite_grey - expected).abs() <= 2.0, "dab {i}, stripe {pattern_level}: {composite_grey} != {expected}");
            assert_eq!(rgba[0], 0.0, "the stroke remains black");
        }
    }
}

#[test]
fn texture_jitter_without_fade_and_other_fade_controls_stay_unchanged() {
    let mut b = brush();
    b.texture.depth = 0.8;
    b.texture.depth_jitter = Dynamic { jitter: 0.75, minimum: 0.25, ..Default::default() };
    b.shape_dynamics =
        ShapeDynamics { enabled: true, size: Dynamic { control: Control::Fade, fade_steps: 10, minimum: 0.2, ..Default::default() }, ..Default::default() };
    b.transfer = Transfer { enabled: true, opacity: Dynamic { control: Control::Fade, fade_steps: 4, ..Default::default() }, ..Default::default() };
    let dabs = steps(&b, 14);
    assert_eq!(dabs, steps(&b, 14), "jitter replays exactly");
    for (i, dab) in dabs.iter().enumerate() {
        let expected_depth = 0.8 * (1.0 - 0.75 * rand01(b.seed, i as u64, stream::DEPTH)).max(0.25);
        assert!((dab.depth - expected_depth).abs() < 1e-6, "jitter-only depth at {i}: {}", dab.depth);
        let expected_radius = 30.0 * (0.2 + 0.8 * (1.0 - (i as f32 / 10.0).min(1.0)));
        assert!((dab.radius - expected_radius).abs() < 1e-5, "size Fade at {i}: {}", dab.radius);
        assert!((dab.opacity - (1.0 - (i as f32 / 4.0).min(1.0))).abs() < 1e-6, "opacity Fade at {i}: {}", dab.opacity);
    }
}
