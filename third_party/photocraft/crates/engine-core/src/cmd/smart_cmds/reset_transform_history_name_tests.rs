//! #18285: Layer › Smart Objects › Reset Transform records its History state as "Reset Transforms", as the reference
//! application does. The entry itself keeps its name, "Reset Transform".

use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

const RESET: &str = "layer.smartObjects.resetTransform";

/// A document whose active layer is a smart object, scaled to 50 % / 30 % and rotated 30°.
fn transformed_smart_object() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("paint", |doc, active| {
        doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(10, 8, 40, 30), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    let id = s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("edit.transform", json!({"layer": id, "scaleX": 50, "scaleY": 30, "rotate": 30})).unwrap();
    s
}

/// How many History states there are, and the name of the newest.
fn history(s: &Session) -> (usize, Option<String>) {
    let history = &s.active().unwrap().history;
    (history.past_len(), history.undo_label().map(String::from))
}

#[test]
fn reset_transform_adds_one_history_state_named_reset_transforms() {
    let mut s = transformed_smart_object();
    let states = history(&s).0;
    s.execute(RESET, json!({})).unwrap();
    assert_eq!(history(&s), (states + 1, Some("Reset Transforms".to_string())));
}

/// Only the History name is plural: the menus still show the entry as "Reset Transform".
#[test]
fn the_entry_keeps_its_name() {
    // A session installs the commands.
    let _session = crate::session();
    assert_eq!(crate::commands::find(RESET).unwrap().label, "Reset Transform");
}
