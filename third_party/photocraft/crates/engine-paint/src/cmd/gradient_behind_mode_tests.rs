//! #12011: the Classic gradient's Behind mode paints only where the layer is transparent.
//! Reference: a layer opaque red at x 0-399 and transparent at x 400-799, the default black to
//! white gradient dragged (100, 300) to (700, 300) in Behind: red stays at x 50 and 399, greys
//! 99 / 179 / 255 at x 400 / 550 / 750.

use serde_json::{Value, json};

use crate::Session;

/// An 800 x 600 document whose active layer is red on its left half and transparent on its right.
fn red_half() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600, "background": "transparent"})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 400, "height": 600})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s
}

fn drag(s: &mut Session, extra: Value) -> crate::Result<Value> {
    let mut p = json!({"from": [100, 300], "to": [700, 300], "dither": false});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    s.execute("paint.gradient", p)
}

fn rgba_at(s: &Session, x: i32) -> [f32; 4] {
    let d = s.active().unwrap();
    let l = d.doc.layer(d.active_layer.unwrap()).unwrap();
    let photocraft_doc::LayerContent::Raster(surface) = &l.content else { panic!("a pixel layer") };
    let p = surface.rgba(x, 300);
    p.map(|c| c * 255.0)
}

#[test]
fn behind_keeps_the_red_and_fills_only_the_transparent_half() {
    let mut s = red_half();
    // Smooth is the reference's interpolation; the Gradient tool's method is #12004.
    drag(&mut s, json!({"mode": "behind", "method": "smooth"})).unwrap();
    for x in [50, 399] {
        assert_eq!(rgba_at(&s, x), [255.0, 0.0, 0.0, 255.0], "x={x}: the opaque red stays");
    }
    for (x, want) in [(400, 99.0), (550, 179.0), (750, 255.0)] {
        let p = rgba_at(&s, x);
        assert!(p[..3].iter().all(|c| (c - want).abs() <= 1.0) && p[3] == 255.0, "x={x}: {p:?}, want grey {want}");
    }
}

#[test]
fn an_omitted_mode_stays_normal_and_paints_over_the_red() {
    let mut s = red_half();
    drag(&mut s, json!({})).unwrap();
    let p = rgba_at(&s, 50);
    assert!(p[0] < 1.0 && p[1] < 1.0 && p[2] < 1.0, "Normal covers the red with the gradient's black: {p:?}");
}

#[test]
fn an_unknown_mode_is_an_error_naming_it_and_paints_nothing() {
    // `clear` too: the Classic gradient's Mode list has no Clear.
    for mode in ["behnd", "clear"] {
        let mut s = red_half();
        let err = drag(&mut s, json!({"mode": mode})).expect_err(mode).to_string();
        assert!(err.contains(mode), "{mode}: {err}");
        assert_eq!(rgba_at(&s, 50), [255.0, 0.0, 0.0, 255.0], "{mode}: the layer is unchanged");
        assert_eq!(rgba_at(&s, 550)[3], 0.0, "{mode}: nothing is painted");
    }
}

#[test]
fn behind_on_a_mask_or_channel_is_an_error_and_records_nothing() {
    let mut s = red_half();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("channel.new", json!({})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    let steps = s.active().unwrap().history.entries().len();
    for target in [json!("mask"), json!("quickMask"), json!({"channel": 0})] {
        let err = drag(&mut s, json!({"mode": "behind", "target": target})).expect_err("behind on a mask or channel");
        assert!(err.to_string().contains("behind"), "{target}: {err}");
        assert_eq!(s.active().unwrap().history.entries().len(), steps, "{target}: no History step");
    }
}
