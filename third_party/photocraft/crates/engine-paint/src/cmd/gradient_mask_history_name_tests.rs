//! #17519: a Gradient mode drag with a layer mask targeted records the History state
//! "Draw gradient on mask"; the same drag on a layer's pixels, on an alpha channel or on the
//! Quick Mask keeps the command's own name, as does the recorded command's label.

use serde_json::{Value, json};

use super::paint_cmds::{GRADIENT_MASK_STEP, GRADIENT_STEP};
use crate::Session;

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 40, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

fn drag() -> Value {
    json!({"from": [0, 20], "to": [80, 20], "colors": ["#000000", "#ffffff"], "dither": false})
}

fn drawn(extra: Value) -> (Session, String) {
    let mut s = session();
    if extra.get("target").and_then(Value::as_str) == Some("mask") {
        s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    }
    let mut p = drag();
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    s.execute("paint.gradient", p).unwrap();
    let step = s.active().unwrap().history.entries().last().expect("one History state").to_string();
    (s, step)
}

#[test]
fn a_drag_into_a_layer_mask_is_draw_gradient_on_mask() {
    let (s, step) = drawn(json!({"target": "mask"}));
    assert_eq!(step, GRADIENT_MASK_STEP);
    assert_eq!(GRADIENT_MASK_STEP, "Draw gradient on mask");
    let st = s.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    // The mask took the paint; the layer's own pixels did not.
    let mask = layer.mask.as_ref().expect("a layer mask").surface.pixel(40, 20);
    assert!(mask[0] < 0.5, "the mask is black where the gradient ends: {mask:?}");
    if let photocraft_doc::LayerContent::Raster(surface) = &layer.content {
        assert_eq!(surface.pixel(40, 20)[3], 0.0, "the pixels stay transparent");
    }
}

#[test]
fn a_drag_into_the_pixels_keeps_the_gradient_name() {
    let (_s, step) = drawn(json!({}));
    assert_eq!(step, GRADIENT_STEP);
    assert_eq!(GRADIENT_STEP, "Gradient");
}

#[test]
fn the_other_targets_that_were_not_measured_keep_the_gradient_name() {
    let mut s = session();
    s.execute("channel.new", json!({"name": "Alpha 1"})).unwrap();
    let p = {
        let mut p = drag();
        p["target"] = json!({"channel": 0});
        p
    };
    s.execute("paint.gradient", p).unwrap();
    let h = &s.active().unwrap().history;
    assert_eq!(h.entries().last().unwrap().to_string(), GRADIENT_STEP);
}

#[test]
fn the_recorded_command_keeps_its_label() {
    crate::install().unwrap();
    let spec = crate::commands::find("paint.gradient").expect("the command");
    assert_eq!(spec.label, GRADIENT_STEP);
}
