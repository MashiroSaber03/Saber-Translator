//! #17644: in a Grayscale document the Brush paints a layer mask with the foreground's grey in
//! the document's grey space (the default Dot Gain 20 % profile), as the reference does:
//! RGB 0,200,0 writes 153, grey 128 writes 105 and 255,0,0 writes 107, not their Rec. 601 luma
//! (117/118, 128, 76). RGB documents keep the luma.

use serde_json::json;

use crate::Session;
use crate::brush_cmds::LiveStrokeExt;

fn session(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s
}

fn rgb(c: [u8; 3]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0]
}

fn stroke_params() -> serde_json::Value {
    json!({"points": [[20, 20]], "size": 21, "hardness": 1.0, "target": "mask", "seed": 3})
}

fn mask_level(s: &Session) -> i32 {
    let st = s.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    (layer.mask.as_ref().expect("a layer mask").surface.sample_channel(20, 20, 0) * 255.0).round() as i32
}

fn brushed(mode: &str, depth: u32, fg: [u8; 3]) -> i32 {
    let mut s = session(mode, depth);
    s.tools.foreground = rgb(fg);
    s.execute("paint.stroke", stroke_params()).unwrap();
    mask_level(&s)
}

#[test]
fn a_grayscale_mask_takes_the_foreground_through_the_document_gray_profile() {
    for (fg, want) in [([0, 200, 0], 153), ([128, 128, 128], 105), ([255, 0, 0], 107)] {
        let got = brushed("grayscale", 8, fg);
        assert!((got - want).abs() <= 1, "fg {fg:?}: mask level {got}, reference {want}");
    }
}

#[test]
fn black_and_white_stay_black_and_white_on_a_grayscale_mask() {
    assert_eq!(brushed("grayscale", 8, [0, 0, 0]), 0);
    assert_eq!(brushed("grayscale", 8, [255, 255, 255]), 255);
}

#[test]
fn the_live_stroke_matches_the_committed_mask_level() {
    let mut s = session("grayscale", 8);
    s.tools.foreground = rgb([0, 200, 0]);
    let mut p = stroke_params();
    let live = crate::brush_cmds::LiveStroke::begin(&s, &p).unwrap();
    p["seed"] = json!(live.seed);
    s.offer_live_stroke(live).unwrap();
    let result = s.execute("paint.stroke", p).unwrap();
    assert_eq!(result["fromLive"], true, "the commit took the live pixels");
    assert!((mask_level(&s) - 153).abs() <= 1, "live-committed mask level {}", mask_level(&s));
}

#[test]
fn rgb_documents_keep_the_luma_on_a_mask() {
    for (fg, want) in [([0, 200, 0], 117), ([128, 128, 128], 128), ([255, 0, 0], 76)] {
        let got = brushed("rgb", 8, fg);
        assert!((got - want).abs() <= 1, "fg {fg:?}: mask level {got}, luma {want}");
    }
}

#[test]
fn layer_pixels_of_a_grayscale_document_are_not_changed_by_this_item() {
    // Only the mask target was measured; the Brush on Grayscale layer pixels keeps today's grey.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40, "mode": "grayscale", "depth": 8, "background": "white"})).unwrap();
    s.tools.foreground = rgb([0, 200, 0]);
    s.execute("paint.stroke", json!({"points": [[20, 20]], "size": 21, "hardness": 1.0})).unwrap();
    let v = s.execute("document.pixel", json!({"x": 20, "y": 20})).unwrap();
    let g = (v[0].as_f64().unwrap() * 255.0).round() as i32;
    assert!((g - 117).abs() <= 1, "layer pixel {g}");
}
