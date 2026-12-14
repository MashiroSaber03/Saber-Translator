//! #17627: a flat brush's long axis lies across the pen's lean, with upright input unchanged.

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use crate::dynamics::{StepInput, control_angle, control_value};
use crate::{BrushSettings, Control, Dynamic, ShapeDynamics, Smoothing, Stroke, StrokePoint, dabs, render_stroke};

fn measured_tilts() -> [([f32; 2], f32); 7] {
    [([0.0, 0.0], 0.0), ([45.0, 0.0], 90.0), ([0.0, 45.0], 0.0), ([-45.0, 0.0], 90.0), ([0.0, -45.0], 0.0), ([45.0, 45.0], 45.0), ([-45.0, 45.0], -45.0)]
}

fn input([tilt_x, tilt_y]: [f32; 2]) -> StepInput {
    StepInput { point: StrokePoint { tilt_x, tilt_y, ..StrokePoint::new(64.0, 64.0, 1.0) }, direction: 0.0, initial_direction: 0.0, step: 0 }
}

/// A long axis has the same orientation after a half turn.
fn axis_error(angle: f32, expected: f32) -> f32 {
    ((angle - expected + 90.0).rem_euclid(180.0) - 90.0).abs()
}

fn brush(control: Control) -> BrushSettings {
    BrushSettings {
        size: 61.0,
        hardness: 1.0,
        roundness: 0.2,
        angle: 0.0,
        pressure_size: false,
        pressure_opacity: false,
        smoothing: Smoothing { enabled: false, ..Default::default() },
        shape_dynamics: ShapeDynamics { enabled: true, angle: Dynamic::controlled(control), ..Default::default() },
        ..Default::default()
    }
}

#[test]
fn pen_tilt_angles_match_the_seven_measured_axes() {
    for (tilt, expected) in measured_tilts() {
        let angle = control_angle(Control::PenTilt, 25, &input(tilt));
        assert!(axis_error(angle, expected) < 1e-4, "{tilt:?}: {angle}°, expected axis {expected}°");
    }
}

/// The alpha-weighted second moments recover the painted tip's major axis. Screen Y points down,
/// so negate the cross moment to express the angle counter-clockwise, like the brush controls.
fn painted_axis(surface: &Surface) -> f32 {
    let (mut xx, mut yy, mut xy, mut mass) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for y in 0..128 {
        for x in 0..128 {
            let a = f64::from(surface.rgba(x, y)[3]);
            let (dx, dy) = (f64::from(x) + 0.5 - 64.0, f64::from(y) + 0.5 - 64.0);
            xx += a * dx * dx;
            yy += a * dy * dy;
            xy += a * dx * dy;
            mass += a;
        }
    }
    assert!(mass > 100.0, "the test painted a real flat dab");
    (0.5 * (-2.0 * xy).atan2(xx - yy).to_degrees()) as f32
}

#[test]
fn the_seven_flat_taps_paint_the_measured_orientations_at_each_depth() {
    for format in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F] {
        for (tilt, expected) in measured_tilts() {
            let mut surface = Surface::new(format);
            render_stroke(&mut surface, &brush(Control::PenTilt), &[input(tilt).point], None, false, 1.0);
            let angle = painted_axis(&surface);
            assert!(axis_error(angle, expected) <= 5.0, "{format:?}, tilt {tilt:?}: long axis {angle}°, expected {expected}°");
        }
    }
}

#[test]
fn missing_tilt_keeps_the_configured_tip_angle() {
    let mut b = brush(Control::PenTilt);
    b.angle = 23.0;
    let point = StrokePoint::without_pressure(64.0, 64.0);
    let actual = dabs(&Stroke { brush: b.clone(), points: vec![point] });
    assert!(!actual.is_empty());
    assert!(actual.iter().all(|d| axis_error(d.angle.to_degrees(), 23.0) < 1e-4));
    let mut surface = Surface::new(PixelFormat::RGBA8);
    render_stroke(&mut surface, &b, &[point], None, false, 1.0);
    assert!(axis_error(painted_axis(&surface), 23.0) <= 5.0);
}

#[test]
fn rotation_taps_keep_their_painted_orientation() {
    for rotation in [45.0, 90.0] {
        let mut surface = Surface::new(PixelFormat::RGBA8);
        let point = StrokePoint { rotation, ..input([0.0, 0.0]).point };
        render_stroke(&mut surface, &brush(Control::Rotation), &[point], None, false, 1.0);
        assert!(axis_error(painted_axis(&surface), rotation) <= 5.0);
    }
}

#[test]
fn rotation_and_other_angle_and_scalar_controls_keep_their_values() {
    let mut s = input([0.0, 0.0]);
    for rotation in [0.0, 45.0, 90.0] {
        s.point.rotation = rotation;
        assert_eq!(control_angle(Control::Rotation, 25, &s), rotation);
    }
    s.point.pressure = 0.5;
    s.point.wheel = 0.25;
    s.initial_direction = 30.0f32.to_radians();
    s.direction = -60.0f32.to_radians();
    assert_eq!(control_angle(Control::PenPressure, 25, &s), 180.0);
    assert_eq!(control_angle(Control::StylusWheel, 25, &s), 90.0);
    assert!((control_angle(Control::InitialDirection, 25, &s) - 30.0).abs() < 1e-4);
    assert!((control_angle(Control::Direction, 25, &s) + 60.0).abs() < 1e-4);
    assert_eq!(control_value(Control::PenTilt, 25, &s), 1.0);
    s.point.tilt_x = 45.0;
    assert_eq!(control_value(Control::PenTilt, 25, &s), 0.5);
}
