//! #19660: the Properties panel's Reset of a Vibrance layer is a History state of its own,
//! "Reset <kind>", not merged into a run of "Modify <kind> Layer" edits, and the next edit after it
//! starts a new state. (The panel's merging of consecutive edits is tested in ui-egui's
//! `adjust_editors::ui_tests`.)

use photocraft_doc::{Adjustment, LayerContent, LayerId};
use serde_json::json;

use crate::Session;

const RUN: &str = "properties:layer-1";

fn session() -> (Session, u64) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    let id = s.execute("layer.newAdjustmentLayer.vibrance", json!({})).unwrap()["layer"].as_u64().unwrap();
    (s, id)
}

fn entries(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

fn edit(s: &mut Session, id: u64, vibrance: i32) {
    s.execute("layer.setAdjustment", json!({"layer": id, "vibrance": vibrance, "coalesce": RUN})).unwrap();
}

fn vibrance(s: &Session, id: u64) -> f32 {
    match &s.active().unwrap().doc.layer(LayerId(id)).unwrap().content {
        LayerContent::Adjustment(Adjustment::Vibrance { vibrance, .. }) => *vibrance,
        other => panic!("{other:?}"),
    }
}

#[test]
fn reset_is_its_own_state_between_runs_of_edits() {
    let (mut s, id) = session();
    let start = entries(&s).len();
    edit(&mut s, id, 20);
    edit(&mut s, id, 40);
    assert_eq!(entries(&s).len(), start + 1, "consecutive edits with the run's key: one state");
    s.execute("layer.setAdjustment", json!({"layer": id, "vibrance": 0, "saturation": 0, "historyName": "Reset"})).unwrap();
    let after_reset = entries(&s);
    assert_eq!(after_reset.len(), start + 2, "Reset does not merge into the run before it");
    assert_eq!(after_reset.last().map(String::as_str), Some("Reset Vibrance"));
    edit(&mut s, id, 10);
    let after = entries(&s);
    assert_eq!(after.len(), start + 3, "the edit after Reset starts a new state");
    assert_eq!(after.last().map(String::as_str), Some("Modify Vibrance Layer"));
    // Undo the edit: the Reset's values; undo the Reset: the run's.
    assert!(s.undo());
    assert_eq!(vibrance(&s, id), 0.0);
    assert!(s.undo());
    assert_ne!(vibrance(&s, id), 0.0, "Undo of the Reset returns to the run's values");
}

#[test]
fn history_name_takes_only_reset() {
    let (mut s, id) = session();
    let before = entries(&s).len();
    assert!(s.execute("layer.setAdjustment", json!({"layer": id, "vibrance": 5, "historyName": "Anything"})).is_err());
    assert_eq!(entries(&s).len(), before, "a refused name records nothing");
}
