//! #19587: Scripts retain the guide operations and each user-facing operation has its own History name.

use photocraft_engine::Session;
use serde_json::json;

#[test]
fn guide_commands_use_one_history_step_with_the_expected_name() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 200, "height": 150})).unwrap();
    session.execute("view.newGuide", json!({"orientation": "vertical", "position": 50, "color": "#ff00ff"})).unwrap();
    assert_eq!(session.active().unwrap().history.undo_label(), Some("New Guide"));
    let start = session.active().unwrap().history.past_len();

    session.execute("view.moveGuide", json!({"orientation": "vertical", "index": 0, "position": 60})).unwrap();
    let state = session.active().unwrap();
    assert_eq!(state.history.undo_label(), Some("Drag Guide"));
    assert_eq!(state.history.past_len(), start + 1);
    assert_eq!(state.doc.guides.vertical, [60.0]);
    assert!(session.undo());
    assert_eq!(session.active().unwrap().doc.guides.vertical, [50.0]);

    session.execute("view.moveGuide", json!({"orientation": "vertical", "index": 0, "toOrientation": "horizontal", "position": 40})).unwrap();
    let state = session.active().unwrap();
    assert_eq!(state.history.undo_label(), Some("Drag Guide"));
    assert_eq!(state.history.past_len(), start + 1);
    assert!(state.doc.guides.vertical.is_empty());
    assert_eq!(state.doc.guides.horizontal, [40.0]);
    assert_eq!(state.doc.guides.color(false, 40.0), Some([0xff, 0, 0xff]));

    session.execute("view.editGuide", json!({"orientation": "horizontal", "index": 0, "position": 70})).unwrap();
    let state = session.active().unwrap();
    assert_eq!(state.history.undo_label(), Some("Edit Selected Guides"));
    assert_eq!(state.history.past_len(), start + 2);
    assert_eq!(state.doc.guides.horizontal, [70.0]);

    session.execute("view.deleteGuide", json!({"orientation": "horizontal", "index": 0})).unwrap();
    let state = session.active().unwrap();
    assert_eq!(state.history.undo_label(), Some("Delete Guide"));
    assert_eq!(state.history.past_len(), start + 3);
    assert!(state.doc.guides.horizontal.is_empty());
}
