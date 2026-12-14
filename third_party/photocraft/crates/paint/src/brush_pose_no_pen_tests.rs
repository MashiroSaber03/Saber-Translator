//! Own synthetic strokes for the measured no-pen Brush Pose pressure behavior (#17319).

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;
use serde_json::json;

use crate::dynamics::{DabGenerator, apply_pose};
use crate::{BrushSettings, Control, Dab, Dynamic, Pose, ShapeDynamics, Smoothing, Stroke, StrokePoint, Transfer, dabs};

fn brush() -> BrushSettings {
    BrushSettings {
        size: 30.0,
        hardness: 1.0,
        spacing: 1.5,
        pressure_size: false,
        pressure_opacity: false,
        shape_dynamics: ShapeDynamics { enabled: true, size: Dynamic::controlled(Control::PenPressure), ..Default::default() },
        pose: Pose { enabled: true, pressure: 0.5, ..Default::default() },
        smoothing: Smoothing { enabled: false, ..Default::default() },
        ..Default::default()
    }
}

fn generate(brush: &BrushSettings, points: &[StrokePoint]) -> Vec<Dab> {
    dabs(&Stroke { brush: brush.clone(), points: points.to_vec() })
}

#[test]
fn missing_pressure_survives_serialization_without_reclassifying_explicit_one() {
    let absent: StrokePoint = serde_json::from_value(json!({"x": 20, "y": 30})).unwrap();
    let supplied: StrokePoint = serde_json::from_value(json!({"x": 20, "y": 30, "pressure": 1})).unwrap();
    assert_eq!(absent.pressure, supplied.pressure);
    assert_eq!(absent.wheel, 1.0, "missing wire wheel keeps the legacy full input");
    assert_eq!(supplied.wheel, 1.0, "explicit pen pressure does not change the wheel default");
    assert!(!absent.pressure_present);
    assert!(supplied.pressure_present);
    let absent_half = StrokePoint { pressure: 0.5, ..absent };
    for point in [absent, supplied, absent_half] {
        let wire = serde_json::to_value(point).unwrap();
        assert_eq!(wire.get("pressure").is_some(), point.pressure_present || point.pressure != 1.0);
        assert_eq!(wire.get("pressurePresent").cloned(), (!point.pressure_present).then_some(json!(false)));
        assert_eq!(serde_json::from_value::<StrokePoint>(wire).unwrap(), point);
    }
    let points = [absent_half, StrokePoint { x: 155.0, ..absent_half }];
    let replay: Vec<StrokePoint> = serde_json::from_value(serde_json::to_value(points).unwrap()).unwrap();
    assert_eq!(replay, points);
    for enabled in [false, true] {
        let mut b = brush();
        b.pose.enabled = enabled;
        b.pose.pressure = 0.7;
        let generated = generate(&b, &points);
        assert!(!generated.is_empty());
        let expected_pressure = if enabled { 0.7 } else { 0.5 };
        assert!(generated.iter().all(|dab| (dab.radius - 15.0 * expected_pressure).abs() < 1e-5));
        assert_eq!(generated, generate(&b, &replay), "Pose {enabled}: numeric pressure and provenance both survive");
        let mut live_pixels = Surface::new(PixelFormat::RGBA32F);
        let mut replay_pixels = Surface::new(PixelFormat::RGBA32F);
        crate::render_stroke(&mut live_pixels, &b, &points, None, false, 1.0);
        crate::render_stroke(&mut replay_pixels, &b, &replay, None, false, 1.0);
        assert!(live_pixels.rgba(20, 30)[3] > 0.0, "the comparison paints real pixels");
        for y in 10..=50 {
            for x in 0..=180 {
                assert_eq!(live_pixels.rgba(x, y), replay_pixels.rgba(x, y), "Pose {enabled}, ({x}, {y})");
            }
        }
    }
    assert!(serde_json::from_value::<StrokePoint>(json!({"pressure": null})).is_err());
    assert!(StrokePoint::new(0.0, 0.0, 1.0).pressure_present);
    assert!(StrokePoint::default().pressure_present, "legacy Rust defaults retain their supplied full pressure");
}

#[test]
fn absent_pen_pose_pressure_halves_diameter_and_spacing_with_override_on_or_off() {
    let points = [StrokePoint::without_pressure(20.0, 40.0), StrokePoint::without_pressure(155.0, 40.0)];
    let mut b = brush();
    let fallback = generate(&b, &points);
    assert!(fallback.len() >= 5, "several separate dabs exercise the full segment");
    assert!(fallback.iter().all(|d| (2.0 * d.radius - 15.0).abs() < 0.01));
    assert!(fallback.windows(2).all(|w| (w[1].center.x - w[0].center.x - 22.5).abs() < 0.01));
    b.pose.override_pressure = true;
    assert_eq!(generate(&b, &points), fallback);
    b.pose.enabled = false;
    let full = generate(&b, &points);
    assert!(full.iter().all(|d| (2.0 * d.radius - 30.0).abs() < 0.01));
    assert!(full.windows(2).all(|w| (w[1].center.x - w[0].center.x - 45.0).abs() < 0.01));
    assert!(fallback.len() > full.len());
}

#[test]
fn absent_pen_pose_controls_opacity_while_supplied_pressure_keeps_its_value() {
    let mut b = brush();
    b.shape_dynamics.enabled = false;
    b.transfer = Transfer { enabled: true, opacity: Dynamic::controlled(Control::PenPressure), ..Default::default() };
    let points = [StrokePoint::without_pressure(20.0, 40.0), StrokePoint::without_pressure(155.0, 40.0)];
    let fallback = generate(&b, &points);
    assert!(!fallback.is_empty());
    assert!(fallback.iter().all(|d| (d.opacity - 0.5).abs() < 1e-5));
    for pressure in [1.0, 0.23] {
        let pen = points.map(|p| StrokePoint::new(p.x, p.y, pressure));
        let actual = generate(&b, &pen);
        let mut disabled = b.clone();
        disabled.pose.enabled = false;
        assert_eq!(actual, generate(&disabled, &pen), "override off preserves supplied pressure {pressure}");
        b.pose.override_pressure = true;
        assert_eq!(generate(&b, &pen), fallback);
        b.pose.override_pressure = false;
    }
}

#[test]
fn mouse_pen_transitions_resolve_before_smoothing_and_keep_chunked_dabs_identical() {
    let points = [
        StrokePoint::without_pressure(20.0, 40.0),
        StrokePoint { time: 16.0, ..StrokePoint::new(90.0, 40.0, 1.0) },
        StrokePoint { time: 32.0, ..StrokePoint::without_pressure(160.0, 40.0) },
    ];
    let resolved = points.map(|p| StrokePoint::new(p.x, p.y, if p.pressure_present { p.pressure } else { 0.5 }));
    let resolved: Vec<_> = resolved.into_iter().zip(points).map(|(p, raw)| StrokePoint { time: raw.time, ..p }).collect();
    for pulled_string in [false, true] {
        let mut b = brush();
        b.smoothing = Smoothing { enabled: true, amount: 0.1, pulled_string, catch_up_on_end: true, ..Default::default() };
        let actual = generate(&b, &points);
        let mut expected = b.clone();
        expected.pose.enabled = false;
        assert_eq!(actual, generate(&expected, &resolved), "each endpoint is resolved before its pressure is interpolated");
        let mut g = DabGenerator::new(&b, 1.0);
        let (mut streamed, mut dual) = (Vec::new(), Vec::new());
        for point in points {
            g.push(&[point], &mut streamed, &mut dual);
        }
        g.finish(&mut streamed, &mut dual);
        assert_eq!(streamed, actual);
        assert!(actual.iter().any(|d| 2.0 * d.radius > 15.0 && 2.0 * d.radius < 30.0));
    }
}

#[test]
fn pressure_fallback_does_not_enable_unselected_tilt_or_rotation_overrides() {
    let point = StrokePoint { tilt_x: 13.0, tilt_y: -27.0, rotation: 67.0, wheel: 0.24, ..StrokePoint::without_pressure(20.0, 30.0) };
    let mut b = brush();
    b.pose.tilt_x = 45.0;
    b.pose.tilt_y = -18.0;
    b.pose.rotation = 120.0;
    let actual = apply_pose(&b, point);
    assert_eq!(actual, StrokePoint { pressure: 0.5, pressure_present: true, ..point });
    b.pose.enabled = false;
    assert_eq!(apply_pose(&b, point), point);
}
