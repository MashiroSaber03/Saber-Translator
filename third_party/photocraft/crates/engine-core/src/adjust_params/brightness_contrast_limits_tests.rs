//! Brightness/Contrast limits with and without Use Legacy (#14350).

use super::*;

fn brightness(p: Value, base: Option<&Adjustment>) -> f32 {
    match from_params("brightnessContrast", &p, base, ColorMode::Rgb).unwrap() {
        Adjustment::BrightnessContrast { brightness, .. } => brightness,
        other => panic!("not Brightness/Contrast: {other:?}"),
    }
}

#[test]
fn a_legacy_brightness_past_100_is_held_at_the_limit() {
    assert_eq!(brightness(json!({"brightness": 150, "legacy": true}), None), 100.0);
    assert_eq!(brightness(json!({"brightness": -999, "legacy": true}), None), -100.0);
}

#[test]
fn modern_brightness_keeps_its_wider_range() {
    assert_eq!(brightness(json!({"brightness": 150}), None), 150.0);
    assert_eq!(brightness(json!({"brightness": -150}), None), -150.0);
}

#[test]
fn turning_legacy_on_over_a_modern_brightness_past_100_holds_it_at_the_limit() {
    let modern = from_params("brightnessContrast", &json!({"brightness": 130}), None, ColorMode::Rgb).unwrap();
    assert_eq!(brightness(json!({"legacy": true}), Some(&modern)), 100.0);
}
