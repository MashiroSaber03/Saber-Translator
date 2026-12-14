use craft::keymap::CommandRef;
use egui::{Key, Modifiers};
use serde_json::json;

use super::{app_with_selection, close_all, facts, open, pass, sampled, ui};
use crate::canvas::testing::key;

#[test]
fn undo_redo_keys_step_fill_workspace_history_only() {
    let mut app = app_with_selection();
    let before = app.session.active().unwrap().doc.clone();
    let history = app.session.active().unwrap().history.past_len();
    assert!(history > 0, "the document has real undoable edits");
    open(&mut app).unwrap();
    pass(&mut app);
    assert!(!crate::menus::allows(&app, &CommandRef::new("edit.undo")), "the document command stays blocked");

    key(&mut app, Key::Z, Modifiers::COMMAND);
    assert_eq!(app.session.active().unwrap().doc, before, "empty workspace history cannot undo a document edit");

    ui(&mut app, json!({"sampling": "rectangular"})).unwrap();
    let unpainted = sampled(&app);
    ui(&mut app, json!({"stroke": {"points": [[20.0, 20.0], [80.0, 20.0]], "size": 10}})).unwrap();
    let painted = sampled(&app);
    assert!(painted < unpainted);
    assert_eq!(facts(&app)["strokes"], 1);

    key(&mut app, Key::Z, Modifiers::COMMAND);
    pass(&mut app);
    assert_eq!(facts(&app)["strokes"], 0);
    assert_eq!(sampled(&app), unpainted);

    key(&mut app, Key::Z, Modifiers { shift: true, ..Modifiers::COMMAND });
    pass(&mut app);
    assert_eq!(facts(&app)["strokes"], 1);
    assert_eq!(sampled(&app), painted);
    assert_eq!(app.session.active().unwrap().history.past_len(), history);

    ui(&mut app, json!({"cancel": true})).unwrap();
    close_all(&mut app);
    assert!(app.caf.is_none());
    let document = app.session.active().unwrap();
    assert_eq!(document.history.past_len(), history);
    assert_eq!(document.doc, before);
}
