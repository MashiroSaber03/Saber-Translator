use photocraft_doc::LayerId;
use photocraft_engine::{Session, commands};
use serde_json::json;

#[test]
fn adding_a_blank_video_layer_keeps_its_history_name_through_undo_and_redo() {
    let command = "layer.videoLayers.newBlankVideoLayer";
    let name = Some("Add Blank Video Layer");
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 16, "height": 12, "background": "white"})).unwrap();
    let before = session.active().unwrap().history.past_len();

    let added = session.execute(command, json!({})).unwrap();
    let layer = LayerId(added["layer"].as_u64().unwrap());
    let active = session.active().unwrap();
    assert_eq!(active.history.past_len(), before + 1);
    assert_eq!(active.history.undo_label(), name);
    assert!(active.doc.layer(layer).unwrap().video.is_some());
    assert_eq!(commands::find(command).unwrap().label, "New Blank Video Layer");

    session.execute("edit.undo", json!({})).unwrap();
    let active = session.active().unwrap();
    assert_eq!(active.history.redo_label(), name);
    assert!(active.doc.layer(layer).is_none());

    session.execute("edit.redo", json!({})).unwrap();
    let active = session.active().unwrap();
    assert_eq!(active.history.undo_label(), name);
    assert!(active.doc.layer(layer).unwrap().video.is_some());
}
