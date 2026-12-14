//! #19589: moving or resetting the rulers' zero point is a view change. Neither
//! `view.setRulerOrigin` nor `view.resetRulerOrigin` adds a History step, and Undo right after
//! one undoes the step before it.

use photocraft_engine::Session;
use serde_json::json;

fn history_len(s: &Session) -> usize {
    s.active().unwrap().history.entries().len()
}

fn origin(s: &Session) -> [f64; 2] {
    s.active().unwrap().doc.ruler_origin
}

#[test]
fn setting_and_resetting_the_ruler_origin_adds_no_history_step() {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let before = history_len(&s);
    let start = origin(&s);
    s.execute("view.setRulerOrigin", json!({"x": 20.5, "y": 15})).unwrap();
    assert_ne!(origin(&s), start, "the origin moves");
    assert_eq!(history_len(&s), before, "moving the origin adds no step");
    s.execute("view.resetRulerOrigin", json!({})).unwrap();
    assert_eq!(origin(&s), start, "the reset puts the origin back");
    assert_eq!(history_len(&s), before, "resetting the origin adds no step");
}

#[test]
fn undo_after_an_origin_change_undoes_the_step_before_it() {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let layers = s.active().unwrap().doc.layers.len();
    s.execute("layer.new.layer", json!({"name": "A"})).unwrap();
    let label = s.active().unwrap().history.undo_label().unwrap().to_owned();
    s.execute("view.setRulerOrigin", json!({"x": 10, "y": 10})).unwrap();
    assert_eq!(s.active().unwrap().history.undo_label().unwrap(), label, "Undo still names the layer step");
    assert!(s.undo());
    assert_eq!(s.active().unwrap().doc.layers.len(), layers, "one Undo takes the new layer back");
}
