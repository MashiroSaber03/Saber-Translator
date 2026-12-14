//! #17613: the Brush's Angle field alerts as the reference application's does. A number past -180 to
//! 180 is kept at the closest end with the range alert, and empty text keeps the angle with the same
//! alert. A fraction or text that is no number shows the invalid-entry alert and keeps the last valid
//! angle: the whole part of a fraction, which applied as it was typed.

use serde_json::json;

use super::brush_angle_field_tests::{alerts, bar, dismiss, local, shown_angle, type_angle};
use crate::Tool;

const RANGE: &str = "An integer between";
const INVALID: &str = "Invalid numeric entry. An integer between";

/// The Brush's options bar with the brush angle at `degrees`.
fn at(degrees: f64) -> egui_kittest::Harness<'static, Box<crate::PhotocraftApp>> {
    let mut h = bar(Tool::Brush);
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": degrees}})).unwrap();
    h.run_steps(2);
    h
}

#[test]
fn each_entry_keeps_the_reference_value_with_its_alert() {
    // (start, typed, kept, the alert's opening words or none)
    let cases: [(f64, String, f32, Option<&str>); 9] = [
        (0.0, "400".into(), 180.0, Some(RANGE)),
        (0.0, "-200".into(), -180.0, Some(RANGE)),
        (12.0, String::new(), 12.0, Some(RANGE)),
        (12.0, "abc".into(), 12.0, Some(INVALID)),
        (12.0, "a3b".into(), 12.0, Some(INVALID)),
        (45.0, local("45.5"), 45.0, Some(INVALID)),
        (45.0, local("12.5"), 12.0, Some(INVALID)),
        (-180.0, "90".into(), 90.0, None),
        (0.0, "-45".into(), -45.0, None),
    ];
    for (start, typed, kept, alert) in cases {
        let mut h = at(start);
        type_angle(&mut h, &typed);
        let what = format!("{typed:?} from {start}");
        assert_eq!(h.state().session.tools.brush.angle, kept, "{what}");
        let shown = alerts(&h);
        match alert {
            Some(words) => {
                assert_eq!(shown.len(), 1, "{what}: one alert, {shown:?}");
                assert!(shown[0].starts_with(words), "{what}: {shown:?}");
                assert!(shown[0].contains("-180") && shown[0].contains("180"), "{what}: the alert names the range, {shown:?}");
                if words == RANGE {
                    assert!(!shown[0].starts_with(INVALID), "{what}: the range alert, {shown:?}");
                }
                dismiss(&mut h);
            }
            None => assert!(shown.is_empty(), "{what}: no alert, {shown:?}"),
        }
        assert_eq!(h.state().session.tools.brush.angle, kept, "{what}: the value stays after OK");
        assert_eq!(shown_angle(&h), Some(f64::from(kept)), "{what}: the field shows the kept angle");
    }
}

#[test]
fn the_pencil_keeps_its_own_entry_rules() {
    // The Pencil's decimals and words are not measured (#11965): a fraction rounds there, with no alert.
    let mut h = bar(Tool::Pencil);
    type_angle(&mut h, &local("45.5"));
    assert_eq!(h.state().session.tools.brush.angle, 46.0);
    assert!(alerts(&h).is_empty(), "{:?}", alerts(&h));
}
