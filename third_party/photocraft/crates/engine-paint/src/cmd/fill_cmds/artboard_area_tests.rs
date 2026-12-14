//! #17467: Edit › Fill with no selection on a layer inside an artboard fills only the artboard's
//! rectangle; the pattern keeps the canvas 0,0 grid. With a selection, and outside any artboard,
//! the filled area is as before.

use super::*;
use photocraft_doc::LayerId;
use serde_json::json;

/// A white 600x400 document with an artboard at 107,63-307,263 and an empty pixel layer in it.
fn board_session() -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    s.execute("layer.new.artboard", json!({"rect": [107, 63, 200, 200]})).unwrap();
    let id = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    (s, LayerId(id))
}

fn painted_bounds(s: &Session, id: LayerId) -> Rect {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().content_bounds()
}

fn pixel(s: &Session, id: LayerId, x: i32, y: i32) -> Vec<f32> {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().pixel(x, y)
}

#[test]
fn no_selection_inside_an_artboard_fills_the_board_only() {
    let (mut s, id) = board_session();
    let past = s.active().unwrap().history.past_len();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(107, 63, 307, 263));
    assert_eq!(s.active().unwrap().history.past_len(), past + 1, "one history state");
}

#[test]
fn pattern_inside_an_artboard_keeps_the_canvas_grid() {
    let (mut s, id) = board_session();
    s.execute(CMD, json!({"contents": "pattern", "pattern": "Diagonal Lines"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(107, 63, 307, 263));
    // The same pattern over the whole canvas on a layer outside the board.
    let mut c = crate::session();
    c.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    let cid = LayerId(c.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    c.execute(CMD, json!({"contents": "pattern", "pattern": "Diagonal Lines"})).unwrap();
    for (x, y) in [(107, 63), (110, 63), (150, 100), (306, 262), (200, 200)] {
        assert_eq!(pixel(&s, id, x, y), pixel(&c, cid, x, y), "{x},{y}");
    }
}

#[test]
fn a_selection_inside_an_artboard_is_filled_as_before() {
    let (mut s, id) = board_session();
    s.execute("select.rect", json!({"x": 20, "y": 20, "width": 200, "height": 100})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(20, 20, 220, 120));
}

#[test]
fn a_layer_outside_any_artboard_fills_the_canvas_as_before() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    // A top-level layer made before the board, so it is not in it.
    let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.new.artboard", json!({"rect": [107, 63, 200, 200]})).unwrap();
    assert!(s.active().unwrap().doc.artboard_of(id).is_none(), "the layer is outside the board");
    s.execute("layer.select", json!({"layer": id.0})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(0, 0, 600, 400));
}

#[test]
fn a_layer_partly_outside_its_artboard_fills_the_canvas_as_before() {
    // Not measured in the reference application (#17467), so the whole canvas as today.
    let (mut s, id) = board_session();
    s.execute("select.rect", json!({"x": 50, "y": 20, "width": 100, "height": 80})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(50, 20, 150, 100), "the layer reaches past the board");
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(0, 0, 600, 400));
}

#[test]
fn overlapping_artboards_fill_the_canvas_as_before() {
    // Overlapping boards are not measured in the reference application (#17467): today's behaviour.
    let (mut s, id) = board_session();
    s.execute("layer.new.artboard", json!({"rect": [200, 100, 200, 200]})).unwrap();
    let doc = s.active().unwrap().doc.clone();
    let (a, b) = (doc.layer(doc.artboard_of(id).unwrap()).unwrap().artboard().unwrap().rect, doc.artboards().last().unwrap().2.rect);
    assert!(!a.intersect(&b).is_empty(), "the boards overlap: {a:?} {b:?}");
    s.execute("layer.select", json!({"layer": id.0})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(0, 0, 600, 400));
}

#[test]
fn a_layer_in_a_nested_artboard_fills_the_canvas_as_before() {
    // A board inside a board can only come from a PSD (the commands never make one); not measured.
    let (mut s, id) = board_session();
    s.execute("layer.select", json!({"layer": id.0})).unwrap();
    let inner = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("nest", |doc, _| {
        let g = doc.layer_mut(inner).ok_or(EngineError::NoLayer(inner))?;
        if let photocraft_doc::LayerContent::Group(grp) = &mut g.content {
            grp.artboard = Some(photocraft_doc::Artboard { rect: Rect::new(120, 80, 220, 180), background: Default::default(), preset: String::new() });
        }
        Ok(())
    })
    .unwrap();
    s.execute("layer.select", json!({"layer": id.0})).unwrap();
    s.execute(CMD, json!({"contents": "black"})).unwrap();
    assert_eq!(painted_bounds(&s, id), Rect::new(0, 0, 600, 400));
}
