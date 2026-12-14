//! Edit › Fill with a colour into the Quick Mask of an RGB 8- or 16-bit document writes the grey
//! round(0.30 R + 0.59 G + 0.11 B), as the reference application measures: pure red gives 77, not the
//! 76 of the channel's Rec.601 conversion (#17485). Fills on pixel layers keep their colour.

use crate::Session;
use serde_json::json;

fn session(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 32, "mode": "rgb", "depth": depth, "background": "white"})).unwrap();
    s
}

/// The Quick Mask channel at (`x`, `y`) on the 0..255 scale (unrounded, so 16 bit shows its own error).
fn quick_mask_level(s: &Session, x: i32, y: i32) -> f32 {
    let q = s.active().unwrap().doc.quick_mask.as_ref().expect("in Quick Mask");
    q.surface.pixel(x, y)[0] * 255.0
}

fn fill_quick_mask(depth: u32, contents: serde_json::Value) -> f32 {
    let mut s = session(depth);
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("edit.fill", contents).unwrap();
    quick_mask_level(&s, 10, 10)
}

const MEASURED: [(&str, f32); 4] = [("#ff0000", 77.0), ("#c81e1e", 81.0), ("#1e1ec8", 49.0), ("#00ff00", 150.0)];

#[test]
fn quick_mask_colour_fill_uses_reference_grey_weights_at_8_and_16_bit() {
    for depth in [8, 16] {
        for (hex, want) in MEASURED {
            let got = fill_quick_mask(depth, json!({"contents": "color", "color": hex}));
            assert!((got - want).abs() < 0.51, "{depth}-bit {hex}: Quick Mask got {got}, the reference writes {want}");
        }
    }
}

#[test]
fn quick_mask_16_bit_ties_round_up() {
    // Green level 50 weighs 29.5 levels: the half rounds up to 30, like the 8-bit levels do.
    let got = fill_quick_mask(16, json!({"contents": "color", "color": [0.0, 50.0 / 65535.0, 0.0, 1.0]})) / 255.0 * 65535.0;
    assert_eq!(got.round(), 30.0, "16-bit green level 50 into the Quick Mask");
}

#[test]
fn quick_mask_foreground_fill_takes_the_same_grey() {
    let mut s = session(8);
    // Quick Mask keeps its own swatch pair (#17490): the colour is picked in it.
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.tools.foreground = [1.0, 0.0, 0.0, 1.0];
    s.execute("edit.fill", json!({"contents": "foreground"})).unwrap();
    let got = quick_mask_level(&s, 10, 10).round();
    assert_eq!(got, 77.0, "foreground red into the Quick Mask");
}

#[test]
fn pixel_layer_fill_keeps_its_colour() {
    let mut s = session(8);
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    let v = s.execute("document.pixel", json!({"x": 10, "y": 10})).unwrap();
    let px: Vec<f64> = v.as_array().unwrap().iter().map(|c| c.as_f64().unwrap()).collect();
    assert!(px[0] > 0.99 && px[1] < 0.01 && px[2] < 0.01, "a red fill on the Background stays red: {px:?}");
}
