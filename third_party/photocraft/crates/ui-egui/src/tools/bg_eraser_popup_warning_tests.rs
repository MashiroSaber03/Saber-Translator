//! The Background Eraser's compact popup shows its tablet warning next to each pen select set to a
//! pen control, and hides it for Off (#18059): measured in the reference application as one triangle
//! for one control on Pen Pressure, two when both are, none when both are Off.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

use super::*;

#[test]
fn a_pen_select_on_pen_pressure_or_stylus_wheel_warns() {
    for control in [PEN_PRESSURE, STYLUS_WHEEL] {
        assert!(warns(control), "{control}");
    }
    assert!(!warns(OFF), "Off");
}

#[test]
fn the_size_control_alone_decides_its_own_warning() {
    let mut b = BrushSettings::default();
    assert!(!warns(size_control(&b)), "a fresh brush is Off");
    set_size_control(&mut b, PEN_PRESSURE);
    assert!(warns(size_control(&b)), "Pen Pressure");
    set_size_control(&mut b, OFF);
    assert!(!warns(size_control(&b)), "Off again");
    set_size_control(&mut b, STYLUS_WHEEL);
    assert!(warns(size_control(&b)), "Stylus Wheel");
}

#[test]
fn the_tolerance_control_alone_decides_its_own_warning() {
    // The entries are the same three strings, stored as they are (the rows hand them to
    // `Select` and keep whatever it commits), so each warns on its own.
    let rows = [(OFF, false), (PEN_PRESSURE, true), (STYLUS_WHEEL, true)];
    for (control, warned) in rows {
        assert_eq!(warns(control), warned, "{control}");
    }
    // One control on and the other off shows exactly one triangle, as measured.
    assert_ne!(warns(PEN_PRESSURE), warns(OFF));
}

/// Renders the rows with the given controls and counts the warning triangles, which carry
/// [`PRESSURE_WARNING`] as their accessible name.
fn rendered_warnings(size: &str, tolerance: &str) -> usize {
    let mut brush = BrushSettings::default();
    set_size_control(&mut brush, size);
    let mut tolerance = tolerance.to_string();
    let mut h = Harness::new_ui(move |ui| {
        rows(ui, &mut brush, &mut tolerance);
    });
    h.run();
    h.query_all_by_label(PRESSURE_WARNING).count()
}

#[test]
fn each_pen_select_shows_a_triangle_only_while_it_is_on_a_pen_control() {
    let cases = [
        (OFF, OFF, 0),
        (PEN_PRESSURE, OFF, 1),
        (OFF, PEN_PRESSURE, 1),
        (PEN_PRESSURE, PEN_PRESSURE, 2),
        (OFF, STYLUS_WHEEL, 1),
        (STYLUS_WHEEL, STYLUS_WHEEL, 2),
    ];
    for (size, tolerance, wanted) in cases {
        assert_eq!(rendered_warnings(size, tolerance), wanted, "Size: {size}, Tolerance: {tolerance}");
    }
}
