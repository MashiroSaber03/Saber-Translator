//! #17766: the options bar's Pressure for Opacity and Pressure for Size override the preset's
//! Transfer Opacity and Shape Dynamics Size controls (and their Minimum) when on. Off, the preset
//! keeps driving. Mouse strokes keep full size and opacity.

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use crate::{BrushSettings, Control, Dynamic, ShapeDynamics, Smoothing, Stroke, StrokePoint, Transfer, dabs, render_stroke};

/// A 41 px hard, aliased tip at full bar opacity, as the Pencil paints.
fn pencil() -> BrushSettings {
    BrushSettings {
        size: 41.0,
        hardness: 1.0,
        aliased: true,
        spacing: 0.25,
        opacity: 1.0,
        flow: 1.0,
        color: [0.0, 0.0, 0.0, 1.0],
        pressure_size: false,
        pressure_opacity: false,
        smoothing: Smoothing { enabled: false, ..Default::default() },
        ..Default::default()
    }
}

fn controlled(control: Control, minimum: f32) -> Dynamic {
    Dynamic { minimum, fade_steps: 25, ..Dynamic::controlled(control) }
}

/// The alpha (0..255) a single click at `pressure` leaves at its centre.
fn click_alpha(b: &BrushSettings, point: StrokePoint) -> f32 {
    let mut s = Surface::new(PixelFormat::RGBA32F);
    render_stroke(&mut s, b, &[StrokePoint { x: 100.0, y: 100.0, ..point }], None, false, 1.0);
    s.rgba(100, 100)[3] * 255.0
}

/// The diameters of a 400 px horizontal stroke at a constant `pressure`.
fn diameters(b: &BrushSettings, pressure: f32) -> Vec<f32> {
    let points = [StrokePoint::new(50.0, 100.0, pressure), StrokePoint::new(450.0, 100.0, pressure)];
    dabs(&Stroke { brush: b.clone(), points: points.to_vec() }).iter().map(|d| 2.0 * d.radius).collect()
}

#[test]
fn pressure_for_opacity_overrides_the_transfer_control_and_minimum() {
    let mut b = pencil();
    b.transfer = Transfer { enabled: true, opacity: controlled(Control::PenPressure, 0.5), ..Default::default() };
    b.pressure_opacity = true;
    for (pressure, lo, hi) in [(0.1, 25.0, 27.0), (0.5, 127.0, 131.0)] {
        let a = click_alpha(&b, StrokePoint::new(0.0, 0.0, pressure));
        assert!((lo..=hi).contains(&a), "pressure {pressure}: alpha {a}, the reference {lo}-{hi}");
    }
    // Off, the preset's Minimum 50 % keeps driving (as today).
    b.pressure_opacity = false;
    let a = click_alpha(&b, StrokePoint::new(0.0, 0.0, 0.1));
    assert!((139.0..=142.0).contains(&a), "toggle off: {a}");
}

#[test]
fn pressure_for_size_overrides_fade_tilt_wheel_and_off() {
    for control in [Control::Off, Control::Fade, Control::PenTilt, Control::StylusWheel] {
        let mut b = pencil();
        b.shape_dynamics = ShapeDynamics { enabled: true, size: controlled(control, 0.0), ..Default::default() };
        b.pressure_size = true;
        let d = diameters(&b, 0.25);
        assert!(d.len() > 10, "{control:?}: a stroke of many dabs");
        assert!(d.iter().all(|d| (10.0..=11.0).contains(d)), "{control:?}: uniform 10-11 px, got {:?}", &d[..d.len().min(12)]);
    }
}

#[test]
fn with_the_toggle_off_the_preset_drives_the_size() {
    let mut b = pencil();
    b.shape_dynamics = ShapeDynamics { enabled: true, size: controlled(Control::PenPressure, 0.5), ..Default::default() };
    for (pressure, lo, hi) in [(0.1, 22.0, 23.0), (0.5, 29.0, 31.0)] {
        let d = diameters(&b, pressure);
        assert!(d.iter().all(|d| (lo..=hi).contains(d)), "pressure {pressure}: {:?}", &d[..d.len().min(6)]);
    }
}

#[test]
fn mouse_strokes_keep_full_size_and_opacity() {
    let mut b = pencil();
    b.transfer = Transfer { enabled: true, opacity: controlled(Control::PenPressure, 0.5), ..Default::default() };
    b.shape_dynamics = ShapeDynamics { enabled: true, size: controlled(Control::Fade, 0.0), ..Default::default() };
    b.pressure_size = true;
    b.pressure_opacity = true;
    let a = click_alpha(&b, StrokePoint::without_pressure(0.0, 0.0));
    assert!(a >= 254.0, "a mouse click paints at full opacity: {a}");
    let points = [StrokePoint::without_pressure(50.0, 100.0), StrokePoint::without_pressure(450.0, 100.0)];
    let d: Vec<f32> = dabs(&Stroke { brush: b, points: points.to_vec() }).iter().map(|d| 2.0 * d.radius).collect();
    assert!(d.iter().all(|d| (*d - 41.0).abs() < 0.01), "a mouse stroke keeps the full 41 px: {:?}", &d[..d.len().min(6)]);
}

#[test]
fn opacity_jitter_still_varies_the_overridden_opacity() {
    // A Minimum of 100 % would pin every dab at full opacity; with the toggle on it is ignored,
    // so the preset's Opacity Jitter still varies the dabs below the pen's pressure, whether the
    // preset's Opacity Control is Pen Pressure or Off.
    for control in [Control::PenPressure, Control::Off] {
        let mut b = pencil();
        b.transfer = Transfer { enabled: true, opacity: Dynamic { jitter: 1.0, ..controlled(control, 1.0) }, ..Default::default() };
        b.pressure_opacity = true;
        let points = [StrokePoint::new(50.0, 100.0, 0.5), StrokePoint::new(450.0, 100.0, 0.5)];
        let opacities: Vec<f32> = dabs(&Stroke { brush: b, points: points.to_vec() }).iter().map(|d| d.opacity).collect();
        assert!(opacities.iter().all(|o| *o <= 0.5 + 1e-6), "{control:?}: never above the pressure: {:?}", &opacities[..opacities.len().min(8)]);
        assert!(opacities.iter().any(|o| *o < 0.45), "{control:?}: the jitter varies them: {:?}", &opacities[..opacities.len().min(8)]);
    }
}
