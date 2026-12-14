//! #17478: in an 8-bit Monotone document Edit › Fill with a colour writes the colour's grey (gamma 2.2, which fits the
//! reference's values), not its luma: Background 30,30,200 gives about 64 (the reference measured 64), not 49. A
//! Grayscale document's sGray would give 61. Opacity keeps its linear blend. Duotones with more inks and 16-bit
//! Duotones were not measured and keep the luma.

use super::*;
use serde_json::json;

const RED: [f32; 4] = [200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0];
const BLUE: [f32; 4] = [30.0 / 255.0, 30.0 / 255.0, 200.0 / 255.0, 1.0];

/// A white 200×100 document of `mode` (`monotone`, `duotone` or `grayscale`) at `depth` bits, selection
/// 50,25-150,75, foreground red and background blue.
fn session(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 100, "mode": "grayscale", "depth": depth, "background": "white"})).unwrap();
    if mode != "grayscale" {
        s.execute("image.mode.duotone", json!({"type": mode})).unwrap();
    }
    s.execute("select.rect", json!({"x": 50, "y": 25, "width": 100, "height": 50, "antiAlias": false})).unwrap();
    s.tools.foreground = RED;
    s.tools.background = BLUE;
    s
}

/// The grey level (0..=255) at the selection's centre after `edit.fill` with `params`.
fn filled(mode: &str, depth: u32, params: serde_json::Value) -> i32 {
    let mut s = session(mode, depth);
    s.execute("edit.fill", params).unwrap();
    let v = s.execute("document.pixel", json!({"x": 100, "y": 50})).unwrap();
    (v[0].as_f64().unwrap() * 255.0).round() as i32
}

#[test]
fn monotone_fills_give_the_measured_grey_values() {
    for (params, want) in [
        (json!({"contents": "foreground"}), 104),
        (json!({"contents": "background"}), 64),
        (json!({"contents": "color", "color": "#8c8c8c"}), 139),
        (json!({"contents": "gray"}), 128),
        (json!({"contents": "black"}), 0),
    ] {
        let got = filled("monotone", 8, params.clone());
        assert!((got - want).abs() <= 1, "{params}: {got}, the reference gives {want}");
    }
}

#[test]
fn monotone_opacity_stays_a_linear_blend() {
    let half = filled("monotone", 8, json!({"contents": "black", "opacity": 50}));
    assert!((127..=128).contains(&half), "Black at 50 %: {half}");
    let under = filled("monotone", 8, json!({"contents": "black", "opacity": 49}));
    assert!((129..=131).contains(&under), "Black at 49 %: {under}");
}

#[test]
fn unmeasured_duotones_keep_the_luma() {
    // Rec.601 luma of 200,30,30 is 81; the grey working space gives about 104.
    assert_eq!(filled("duotone", 8, json!({"contents": "foreground"})), 81, "two inks");
    assert_eq!(filled("monotone", 16, json!({"contents": "foreground"})), 81, "16-bit Monotone");
}
