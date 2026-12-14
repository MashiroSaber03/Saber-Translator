//! #17487: a colour filled into the Quick Mask of a Grayscale, CMYK or Lab document becomes its grey through the grey
//! profile, as the reference writes it: (200,30,30) gives 104 and (0,255,0) 219 (Lab 220), not the RGB weights' 81
//! and 150. RGB documents keep 81 / 150; alpha channels and pixel layers keep what they wrote before.

use serde_json::{Value, json};

use crate::Session;

const RED: [f32; 4] = [200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0];

/// A white 40×20 document of `mode` at `depth` bits, in Quick Mask mode, with (200,30,30) as both swatches.
fn session(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    // Quick Mask keeps its own swatch pair (#17490): the colours are picked once in it.
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.tools.foreground = RED;
    s.tools.background = RED;
    s
}

fn quick_mask_level(s: &Session) -> i32 {
    let q = s.active().unwrap().doc.quick_mask.as_ref().expect("in Quick Mask mode").surface.sample_channel(30, 10, 0);
    (q * 255.0).round() as i32
}

/// The Quick Mask level after running `cmd` with `params` in a fresh document.
fn filled(mode: &str, depth: u32, cmd: &str, params: Value) -> i32 {
    let mut s = session(mode, depth);
    s.execute(cmd, params).unwrap();
    quick_mask_level(&s)
}

fn foreground() -> Value {
    json!({"contents": "foreground"})
}

fn green() -> Value {
    json!({"contents": "color", "color": "#00ff00"})
}

#[test]
fn gray_cmyk_and_lab_quick_masks_take_the_grey_profile_value() {
    for (mode, want_green) in [("grayscale", 219), ("cmyk", 219), ("lab", 220)] {
        let red = filled(mode, 8, "edit.fill", foreground());
        assert!((red - 104).abs() <= 1, "{mode}/8 Foreground (200,30,30): {red}, reference 104");
        let green = filled(mode, 8, "edit.fill", green());
        assert!((green - want_green).abs() <= 1, "{mode}/8 Color (0,255,0): {green}, reference {want_green}");
    }
}

#[test]
fn rgb_quick_masks_keep_the_rgb_weights() {
    for depth in [8, 16, 32] {
        let red = filled("rgb", depth, "edit.fill", foreground());
        let green = filled("rgb", depth, "edit.fill", green());
        assert_eq!((red, green), (81, 150), "RGB/{depth}");
    }
}

#[test]
fn background_color_and_the_fill_keys_give_the_same_grey() {
    for mode in ["grayscale", "cmyk", "lab"] {
        let want = filled(mode, 8, "edit.fill", foreground());
        for (cmd, params) in [
            ("edit.fill", json!({"contents": "background"})),
            ("edit.fill", json!({"contents": "color", "color": "#c81e1e"})),
            ("edit.fillForeground", json!({})),
            ("edit.fillBackground", json!({})),
        ] {
            let got = filled(mode, 8, cmd, params.clone());
            assert!((got - want).abs() <= 1, "{mode} {cmd} {params}: {got}, Foreground gives {want}");
        }
    }
}

#[test]
fn black_and_white_stay_exact_in_the_quick_mask() {
    for mode in ["grayscale", "cmyk", "lab"] {
        assert_eq!(filled(mode, 8, "edit.fill", json!({"contents": "color", "color": "#000000"})), 0, "{mode} black");
        assert_eq!(filled(mode, 8, "edit.fill", json!({"contents": "color", "color": "#ffffff"})), 255, "{mode} white");
    }
}

#[test]
fn an_alpha_channel_keeps_the_rgb_weights() {
    // Only the Quick Mask was measured; a targeted alpha channel keeps what it wrote before.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "mode": "cmyk", "depth": 8, "background": "white"})).unwrap();
    s.execute("channel.new", json!({"fill": "white"})).unwrap();
    assert!(s.tools.mask_swatches_active(), "the targeted alpha uses the mask pair");
    s.tools.foreground = RED;
    s.execute("edit.fill", foreground()).unwrap();
    let a = s.active().unwrap().doc.channels[0].surface.sample_channel(30, 10, 0);
    assert_eq!((a * 255.0).round() as i32, 81);
}
