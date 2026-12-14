//! #18669: at 50% opacity a gradient covers 128/255 of a layer mask.

use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::Session;

fn document(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 8, "mode": mode, "depth": depth, "background": "transparent"})).unwrap();
    s
}

fn gradient(opacity: f64, target: Value, method: Option<&str>) -> Value {
    let mut p = json!({"from": [8, 4], "to": [56, 4], "colors": ["#000000", "#ffffff"], "opacity": opacity, "target": target, "dither": false});
    if let Some(method) = method {
        p["method"] = json!(method);
    }
    p
}

fn target<'a>(s: &'a Session, p: &Value) -> &'a Surface {
    let state = s.active().unwrap();
    crate::channel_cmds::read_target_surface(&state.doc, state.active_layer, p).unwrap()
}

fn layer_mask_row(mode: &str, depth: u32, opacity: f64, method: Option<&str>) -> [f32; 3] {
    let mut s = document(mode, depth);
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    let p = gradient(opacity, json!("mask"), method);
    s.execute("paint.gradient", p.clone()).unwrap();
    [4, 32, 60].map(|x| target(&s, &p).pixel(x, 4)[0])
}

#[test]
fn half_opacity_leaves_127_levels_of_white_on_the_layer_mask() {
    for (mode, depth, step) in [
        ("rgb", 8, 1.0 / 255.0),
        ("rgb", 16, 1.0 / 65535.0),
        ("rgb", 32, 0.0),
        ("gray", 8, 1.0 / 255.0),
        ("gray", 16, 1.0 / 65535.0),
        ("gray", 32, 0.0),
        ("cmyk", 8, 1.0 / 255.0),
        ("lab", 8, 1.0 / 255.0),
    ] {
        // The desktop dispatches the Classic gradient without a method. The report used Smooth.
        for method in [None, Some("smooth")] {
            let case = format!("{mode}/{depth} {method:?}");
            let [black, middle, white] = layer_mask_row(mode, depth, 50.0, method);
            let [full_black, full_middle, full_white] = layer_mask_row(mode, depth, 100.0, method);
            assert_eq!(full_black, 0.0, "{case} at full opacity");
            assert!((full_white - 1.0).abs() <= 0.00001, "{case}: white end at full opacity {full_white}");
            assert!((black - 127.0 / 255.0).abs() <= 0.5 * step + 0.00001, "{case}: black end left {black} white");
            let expected_middle = 1.0 - (1.0 - full_middle) * (128.0 / 255.0);
            assert!((middle - expected_middle).abs() <= step + 0.00001, "{case}: ramp midpoint {middle}, expected {expected_middle}");
            assert!((white - 1.0).abs() <= 0.00001, "{case}: white end left {white} white");
        }
    }
}

#[test]
fn other_opacity_and_non_layer_mask_targets_keep_the_requested_coverage() {
    // Include a value that rounds to 50% after the command converts to f32.
    for opacity in [49.9, 50.000_000_1] {
        let [black, _, _] = layer_mask_row("rgb", 32, opacity, Some("smooth"));
        assert!((f64::from(black) - (1.0 - opacity / 100.0)).abs() < 0.00001, "{opacity}% opacity left {black} white");
    }

    let mut s = document("rgb", 32);
    let pixels = gradient(50.0, json!("pixels"), Some("smooth"));
    s.execute("paint.gradient", pixels.clone()).unwrap();
    assert!((target(&s, &pixels).pixel(4, 4)[3] - 0.5).abs() < 0.00001, "pixel coverage");

    s.execute("channel.new", json!({"fill": "white"})).unwrap();
    let alpha = gradient(50.0, json!({"channel": 0}), Some("smooth"));
    s.execute("paint.gradient", alpha.clone()).unwrap();
    assert!((target(&s, &alpha).pixel(4, 4)[0] - 0.5).abs() < 0.00001, "saved alpha channel");

    s.execute("select.all", json!({})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    let quick_mask = gradient(50.0, json!("quickMask"), Some("smooth"));
    s.execute("paint.gradient", quick_mask.clone()).unwrap();
    assert!((target(&s, &quick_mask).pixel(4, 4)[0] - 0.5).abs() < 0.00001, "Quick Mask");
}
