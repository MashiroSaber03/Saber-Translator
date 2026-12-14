//! Selection-copy gestures record Duplicate when the floating pixels are committed (#19883).

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 96, "height": 48})).unwrap();
    app.run("layer.new.layer", json!({"name": "Source"})).unwrap();
    app.run("select.rect", json!({"x": 10, "y": 8, "width": 14, "height": 16})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#b01020"})).unwrap();
    app.sync_views();
    app.ui.tool = tool;
    app.ui.set_selection_mode(0);
    app
}

fn drag(app: &mut PhotocraftApp, pressed: Modifiers, released: Modifiers) {
    tool_event(app, ToolEvent::Down { x: 16.0, y: 12.0, pressure: 1.0 }, pressed);
    tool_event(app, ToolEvent::Move { x: 32.0, y: 12.0, pressure: 1.0 }, pressed);
    tool_event(app, ToolEvent::Move { x: 48.0, y: 12.0, pressure: 1.0 }, released);
    tool_event(app, ToolEvent::Up { x: 48.0, y: 12.0 }, released);
}

fn pixel(app: &PhotocraftApp, x: i32) -> [f32; 4] {
    let active = app.session.active().unwrap();
    active.doc.layer(active.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, 12)
}

#[test]
fn copy_drag_labels_duplicate_and_one_undo_removes_only_the_copy() {
    for tool in [Tool::Lasso, Tool::RectMarquee] {
        let mut app = app(tool);
        let before = app.session.active().unwrap().history.past_len();
        let original = pixel(&app, 16);
        assert!(original[3] > 0.99 && pixel(&app, 48)[3] == 0.0);

        // Alt is released before the pointer; the press has already chosen a copy.
        drag(&mut app, Modifiers::COMMAND | Modifiers::ALT, Modifiers::COMMAND);
        let dropped = app.run("select.drop", json!({})).unwrap();
        assert_eq!(dropped["dropped"], true);
        let history = &app.session.active().unwrap().history;
        assert_eq!(history.undo_label(), Some("Duplicate"), "{tool:?}");
        assert_eq!(history.past_len(), before + 1, "{tool:?}");
        assert_eq!(pixel(&app, 16), original, "{tool:?}: source stays");
        assert_eq!(pixel(&app, 48), original, "{tool:?}: a copy lands");

        app.run("edit.undo", json!({})).unwrap();
        assert_eq!(app.session.active().unwrap().history.past_len(), before);
        assert_eq!(pixel(&app, 16), original);
        assert_eq!(pixel(&app, 48)[3], 0.0);
    }
}

#[test]
fn plain_command_drag_and_outline_drag_keep_their_history_labels() {
    let mut moved = app(Tool::RectMarquee);
    let original = pixel(&moved, 16);
    drag(&mut moved, Modifiers::COMMAND, Modifiers::COMMAND);
    assert_eq!(moved.run("select.drop", json!({})).unwrap()["dropped"], true);
    assert_eq!(moved.session.active().unwrap().history.undo_label(), Some("Move"));
    assert_eq!(pixel(&moved, 16)[3], 0.0);
    assert_eq!(pixel(&moved, 48), original);

    let mut outline = app(Tool::RectMarquee);
    // Keep the history control independent of the document-center snap.
    outline.ui.extras.snap = false;
    drag(&mut outline, Modifiers::NONE, Modifiers::NONE);
    assert_eq!(outline.session.active().unwrap().history.undo_label(), Some("Move Selection"));
    assert_eq!(pixel(&outline, 16), original);
    assert_eq!(pixel(&outline, 48)[3], 0.0);
    assert_eq!(outline.run("document.inspect", json!({})).unwrap()["selectionBounds"], json!([42, 8, 14, 16]));
}
