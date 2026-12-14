//! #17318: own seeded isolated tips; orientation comes from rasterized coverage, not an angle flag.

use photocraft_geom::Point;

use crate::dynamics::{DabBuilder, StepInput};
use crate::render::BrushContext;
use crate::{BrushSettings, Dab, GrayTile, StrokePoint, TipShape};

fn brush(x: bool, y: bool, seed: u64) -> BrushSettings {
    let mut brush = BrushSettings { size: 40.0, roundness: 0.2, angle: 30.0, seed, ..BrushSettings::default() };
    brush.shape_dynamics.enabled = true;
    brush.shape_dynamics.flip_x_jitter = x;
    brush.shape_dynamics.flip_y_jitter = y;
    brush
}

fn generated(brush: &BrushSettings, point: StrokePoint) -> Vec<Dab> {
    let mut builder = DabBuilder::new(brush);
    let mut dabs = Vec::new();
    for step in 0..64 {
        builder.build(&StepInput { point, direction: 0.0, initial_direction: 0.0, step }, &mut dabs);
    }
    dabs
}

fn raster(context: &BrushContext, dab: &Dab) -> Vec<f32> {
    let mut values = Vec::new();
    context.rasterize(dab, false, context.dab_rect(dab, false), &mut values);
    values
}

fn orientation(context: &BrushContext, dab: &Dab) -> f64 {
    let rect = context.dab_rect(dab, false);
    let values = raster(context, dab);
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let weight = f64::from(values[((y - rect.y0) * rect.width() as i32 + x - rect.x0) as usize]);
            let dx = f64::from(x) + 0.5 - dab.center.x;
            let dy = dab.center.y - (f64::from(y) + 0.5);
            xx += weight * dx * dx;
            xy += weight * dx * dy;
            yy += weight * dy * dy;
        }
    }
    0.5 * (2.0 * xy).atan2(xx - yy).to_degrees()
}

fn check_axis(x: bool, y: bool) {
    for seed in [1, 2] {
        let brush = brush(x, y, seed);
        let context = BrushContext::new(&brush);
        let point = StrokePoint::new(64.0, 64.0, 1.0);
        let dabs = generated(&brush, point);
        assert_eq!(dabs, generated(&brush, point), "same seed replays exactly");
        let mut mirrored = 0;
        for dab in &dabs {
            let angle = orientation(&context, dab);
            let reflected = dab.flip_x ^ dab.flip_y;
            assert!((angle.abs() - 30.0).abs() < 2.0, "unexpected ellipse orientation {angle}");
            assert_eq!(angle < 0.0, reflected, "jitter mirrors the oriented ellipse");
            mirrored += usize::from(reflected);
        }
        assert!((20..=44).contains(&mirrored), "{mirrored} of64 mirrored with seed{seed}");
    }
}

#[test]
fn flip_x_jitter_mirrors_rotated_ellipse_pixels() {
    check_axis(true, false);
}

#[test]
fn flip_y_jitter_mirrors_rotated_ellipse_pixels() {
    check_axis(false, true);
}

#[test]
fn two_flip_jitters_follow_reflection_parity() {
    check_axis(true, true);
    let brush = brush(true, true, 1);
    let dabs = generated(&brush, StrokePoint::new(64.0, 64.0, 1.0));
    for (x, y) in [(false, false), (true, false), (false, true), (true, true)] {
        assert!(dabs.iter().any(|dab| (dab.flip_x, dab.flip_y) == (x, y)), "missing parity control {x},{y}");
    }
}

#[test]
fn static_sampled_flips_and_unmeasured_projection_keep_their_existing_transform() {
    // An asymmetric own L-shaped bitmap makes a changed static reflection visible.
    let tip = GrayTile::from_fn(16, 16, |x, y| if x < 4 || y < 3 { 1.0 } else { 0.0 });
    for (x, y) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut brush = brush(false, false, 1);
        brush.tip = TipShape::Sampled(tip.clone()).into();
        brush.roundness = 0.7;
        brush.flip_x = x;
        brush.flip_y = y;
        let context = BrushContext::new(&brush);
        let dab = generated(&brush, StrokePoint::new(64.0, 64.0, 1.0))[0];
        let expected = Dab { angle: 30.0f32.to_radians(), roundness: 0.7, flip_x: x, flip_y: y, ..Dab::round(Point::new(64.0, 64.0), 20.0, 1.0) };
        assert_eq!(raster(&context, &dab), raster(&context, &expected));
    }
    let mut brush = brush(true, true, 2);
    brush.shape_dynamics.brush_projection = true;
    let point = StrokePoint { tilt_x: 25.0, tilt_y: 10.0, rotation: 37.0, ..StrokePoint::new(64.0, 64.0, 1.0) };
    let context = BrushContext::new(&brush);
    // The legacy projection path evaluates the actual point's runtime tilt. A separately
    // constant-folded hypot/atan2/cos expression need not yield bit-identical f32 pixels.
    let mut legacy_brush = brush.clone();
    legacy_brush.shape_dynamics.flip_x_jitter = false;
    legacy_brush.shape_dynamics.flip_y_jitter = false;
    for dab in generated(&brush, point) {
        legacy_brush.flip_x = dab.flip_x;
        legacy_brush.flip_y = dab.flip_y;
        let expected = generated(&legacy_brush, point)[0];
        assert_eq!(expected.angle, (brush.angle + point.rotation).to_radians(), "legacy projection includes barrel rotation");
        assert!(expected.proj_angle < 0.0 && expected.proj_scale > 0.05 && expected.proj_scale < 1.0, "exercise actual tilt projection");
        assert_eq!(raster(&context, &dab), raster(&context, &expected), "projection-on remains the existing local flip");
    }
}
