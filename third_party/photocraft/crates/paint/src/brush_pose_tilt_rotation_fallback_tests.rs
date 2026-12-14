//! Brush Pose tilt and rotation for strokes without pen data (#17628): a mouse takes the pose's
//! tilt and rotation with their Override boxes off, a pen keeps its own.

use crate::{BrushSettings, Control, Dab, Dynamic, Pose, ShapeDynamics, Smoothing, Stroke, StrokePoint, dabs};

/// 61 px round hard tip, Roundness Control = Pen Tilt (Minimum 25 %), Brush Pose on with Tilt X
/// 50 % (45°) and Rotation 45°, no Override.
fn brush() -> BrushSettings {
    BrushSettings {
        size: 61.0,
        hardness: 1.0,
        pressure_size: false,
        pressure_opacity: false,
        shape_dynamics: ShapeDynamics { enabled: true, roundness: Dynamic { minimum: 0.25, ..Dynamic::controlled(Control::PenTilt) }, ..Default::default() },
        pose: Pose { enabled: true, tilt_x: 45.0, rotation: 45.0, ..Default::default() },
        smoothing: Smoothing { enabled: false, ..Default::default() },
        ..Default::default()
    }
}

/// Angle Control = Rotation on a flat tip.
fn rotation_brush() -> BrushSettings {
    let mut b = brush();
    b.roundness = 0.3;
    b.shape_dynamics.roundness = Dynamic::default();
    b.shape_dynamics.angle = Dynamic::controlled(Control::Rotation);
    b
}

fn click(brush: &BrushSettings, point: StrokePoint) -> Dab {
    let out = dabs(&Stroke { brush: brush.clone(), points: vec![point] });
    assert_eq!(out.len(), 1, "a click is one dab");
    out[0]
}

fn mouse() -> StrokePoint {
    StrokePoint::without_pressure(50.0, 50.0)
}

fn pen(tilt_x: f32, rotation: f32) -> StrokePoint {
    StrokePoint { tilt_x, rotation, ..StrokePoint::new(50.0, 50.0, 1.0) }
}

#[test]
fn mouse_click_takes_pose_tilt_without_override() {
    let b = brush();
    let dab = click(&b, mouse());
    assert!((0.60..=0.64).contains(&dab.roundness), "61 x 38 ink box, roundness {}", dab.roundness);
    assert_eq!(dab, click(&b, pen(45.0, 45.0)), "the mouse paints as a pen tilted like the pose");
    let mut off = b.clone();
    off.pose.enabled = false;
    assert!(click(&off, mouse()).roundness > dab.roundness, "without the pose the mouse stays untilted");
}

#[test]
fn mouse_click_takes_pose_rotation_without_override() {
    let b = rotation_brush();
    let dab = click(&b, mouse());
    assert_eq!(dab.angle, click(&b, pen(45.0, 45.0)).angle, "the mouse paints as a pen turned like the pose");
    let mut off = b.clone();
    off.pose.enabled = false;
    assert_ne!(dab.angle, click(&off, mouse()).angle, "without the pose the mouse stays horizontal");
}

#[test]
fn pen_keeps_its_own_tilt_and_unsensed_zero_rotation() {
    let b = brush();
    let mut off = b.clone();
    off.pose.enabled = false;
    let tilted = pen(10.0, 0.0);
    assert_eq!(click(&b, tilted), click(&off, tilted), "a pen's own tilt is kept with Override off");
    let r = rotation_brush();
    let mut r_off = r.clone();
    r_off.pose.enabled = false;
    assert_eq!(click(&r, pen(0.0, 0.0)).angle, click(&r_off, pen(0.0, 0.0)).angle, "a pen without rotation data keeps 0°");
    assert_ne!(click(&r, pen(0.0, 0.0)).angle, click(&r, mouse()).angle);
}

#[test]
fn override_replaces_the_values_of_every_input() {
    for mut b in [brush(), rotation_brush()] {
        b.pose.override_tilt_x = true;
        b.pose.override_tilt_y = true;
        b.pose.override_rotation = true;
        let expected = click(&b, pen(45.0, 45.0));
        for point in [mouse(), pen(10.0, 0.0), pen(-30.0, 200.0)] {
            assert_eq!(click(&b, point), expected, "{point:?}");
        }
    }
}

/// A mouse endpoint is resolved before smoothing blends it with pen points, so the smoothed
/// stroke between a pen and a mouse point leans towards the pose's tilt, not towards upright,
/// with Pressure Override off or on.
#[test]
fn mouse_endpoint_takes_pose_tilt_before_smoothing() {
    for override_pressure in [false, true] {
        let mut b = brush();
        b.pose.override_pressure = override_pressure;
        b.spacing = 0.1;
        b.smoothing = Smoothing { enabled: true, amount: 0.2, catch_up_on_end: true, ..Default::default() };
        let mixed = [pen(45.0, 45.0), StrokePoint::without_pressure(250.0, 50.0)];
        let resolved = [pen(45.0, 45.0), StrokePoint { x: 250.0, ..pen(45.0, 45.0) }];
        let out = dabs(&Stroke { brush: b.clone(), points: mixed.to_vec() });
        assert!(out.len() > 2);
        assert_eq!(out, dabs(&Stroke { brush: b, points: resolved.to_vec() }), "Pressure Override {override_pressure}");
    }
}
