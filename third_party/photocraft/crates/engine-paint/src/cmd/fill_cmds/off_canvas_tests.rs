//! #17466: Edit › Fill with no selection fills the target layer over the canvas and its pixels
//! outside it; the pattern keeps the canvas 0,0 grid there. With a selection (Select All too) the
//! filled area stays inside the canvas, and a layer mask target keeps the canvas as before.

use super::*;
use photocraft_doc::LayerId;
use serde_json::json;

/// The reference's 20 × 20 test pattern: red, green, blue and black quadrants and one white pixel
/// at 0,0 marking the tile origin. Returns its id.
fn test_pattern(s: &mut Session) -> String {
    s.execute("file.new", json!({"width": 20, "height": 20, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"contents": "black"})).unwrap();
    for (x, y, w, color) in [(0, 0, 10, "#ff0000"), (10, 0, 10, "#00ff00"), (0, 10, 10, "#0000ff"), (0, 0, 1, "#ffffff")] {
        s.execute("select.rect", json!({"x": x, "y": y, "width": w, "height": w})).unwrap();
        s.execute("edit.fill", json!({"color": color})).unwrap();
    }
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("edit.definePattern", json!({"name": "Quadrants"})).unwrap()["pattern"].as_str().unwrap().to_string()
}

/// A 400 × 300 document with a pixel layer filled with 10,10,10 and moved by -45,-33, so part of
/// it lies off the canvas. Returns the session, the layer and the pattern's id.
fn moved_layer() -> (Session, LayerId, String) {
    let mut s = crate::session();
    let pattern = test_pattern(&mut s);
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.execute("edit.fill", json!({"color": "#0a0a0a"})).unwrap();
    s.execute("layer.translate", json!({"dx": -45, "dy": -33})).unwrap();
    (s, id, pattern)
}

fn bounds(s: &Session, id: LayerId) -> Rect {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().content_bounds()
}

/// The pixels of row `y` from `x0` to `x1` inclusive as letters: R, G, B, K (black), W (white),
/// D (the layer's 10,10,10), F (the foreground 200,30,30), ? otherwise.
fn row(s: &Session, id: LayerId, y: i32, x0: i32, x1: i32) -> String {
    let surf = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap();
    (x0..=x1)
        .map(|x| {
            let p = surf.pixel(x, y);
            let rgb: Vec<u8> = p[..3].iter().map(|c| (c * 255.0).round() as u8).collect();
            match rgb.as_slice() {
                [255, 0, 0] => 'R',
                [0, 255, 0] => 'G',
                [0, 0, 255] => 'B',
                [0, 0, 0] => 'K',
                [255, 255, 255] => 'W',
                [10, 10, 10] => 'D',
                [200, 30, 30] => 'F',
                _ => '?',
            }
        })
        .collect()
}

#[test]
fn a_pattern_fill_without_a_selection_reaches_the_off_canvas_pixels() {
    let (mut s, id, pattern) = moved_layer();
    let past = s.active().unwrap().history.past_len();
    s.execute(CMD, json!({"contents": "pattern", "pattern": pattern})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), past + 1, "one history state");
    let after = bounds(&s, id);
    assert!(after.contains_rect(&Rect::new(-45, -33, 400, 300)), "the layer's off-canvas pixels and the canvas are filled: {after:?}");
    s.execute("layer.translate", json!({"dx": 45, "dy": 33})).unwrap();
    // The former off-canvas pixels continue the canvas 0,0 grid (old -45,-33 is tile column 15, row 7).
    assert_eq!(row(&s, id, 0, 0, 5), "GGGGGR");
    assert_eq!(row(&s, id, 33, 40, 50), "GGGGGWRRRRR");
}

#[test]
fn a_foreground_fill_without_a_selection_reaches_the_off_canvas_pixels() {
    let (mut s, id, _) = moved_layer();
    s.tools.foreground = [200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0];
    s.execute(CMD, json!({"contents": "foreground"})).unwrap();
    s.execute("layer.translate", json!({"dx": 45, "dy": 33})).unwrap();
    assert_eq!(row(&s, id, 0, 0, 5), "FFFFFF");
    assert_eq!(row(&s, id, 33, 40, 50), "FFFFFFFFFFF");
}

#[test]
fn select_all_keeps_the_fill_inside_the_canvas() {
    let (mut s, id, pattern) = moved_layer();
    s.execute("select.all", json!({})).unwrap();
    s.execute(CMD, json!({"contents": "pattern", "pattern": pattern})).unwrap();
    s.execute("layer.translate", json!({"dx": 45, "dy": 33})).unwrap();
    assert_eq!(row(&s, id, 0, 0, 5), "DDDDDD");
    assert_eq!(row(&s, id, 33, 40, 50), "DDDDDWRRRRR");
}

/// Not measured, so as before: a layer mask target is filled over the canvas only, even when the
/// layer's pixels reach past it.
#[test]
fn a_layer_mask_target_keeps_the_canvas() {
    let (mut s, id, _) = moved_layer();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute(CMD, json!({"contents": "black", "target": "mask"})).unwrap();
    let mask = &s.active().unwrap().doc.layer(id).unwrap().mask.as_ref().unwrap().surface;
    assert_eq!(mask.pixel(10, 10)[0], 0.0, "the canvas part of the mask is filled");
    assert_eq!(mask.pixel(-10, -10)[0], 1.0, "the mask outside the canvas is left as it was");
}
