use egui::{Key, Modifiers};
use serde_json::json;

use crate::shortcut_dispatch::tests::{app_harness, tap};
use crate::{PhotocraftApp, Services};

const TRANSFORMS: [&str; 12] = [
    "edit.freeTransform",
    "edit.transform.scale",
    "edit.transform.rotate",
    "edit.transform.skew",
    "edit.transform.distort",
    "edit.transform.perspective",
    "edit.transform.warp",
    "edit.transform.rotate180",
    "edit.transform.rotate90Cw",
    "edit.transform.rotate90Ccw",
    "edit.transform.flipHorizontal",
    "edit.transform.flipVertical",
];

#[test]
fn pattern_fill_greys_edit_transforms_and_ignores_the_shortcut_only_with_a_selection() {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 120, "height": 100})).unwrap();
    session.execute("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard"})).unwrap();
    let mut app = PhotocraftApp::new(session, Services::default());
    assert!(crate::menus::is_enabled(&app, "edit.freeTransform"));

    app.run("select.rect", json!({"x": 20, "y": 20, "width": 60, "height": 50})).unwrap();
    let rows = crate::menus::menu_rows(&app);
    for id in TRANSFORMS.into_iter().chain(["edit.fill", "edit.stroke", "edit.contentAwareScale", "edit.puppetWarp", "edit.perspectiveWarp"]) {
        let row = crate::menus::row(&rows, id).unwrap_or_else(|| panic!("missing menu item {id}"));
        assert!(!row.enabled, "{id} is greyed");
    }

    let mut harness = app_harness(app);
    let state = harness.state().session.active().unwrap();
    let selection = state.doc.selection.clone();
    let history_len = state.history.entries().len();
    assert!(selection.is_some());
    tap(&mut harness, Key::T, Modifiers::COMMAND);
    assert!(harness.state().ui.transform.is_none());
    assert!(!harness.state().dialog_open());
    let state = harness.state().session.active().unwrap();
    assert_eq!(state.doc.selection, selection);
    assert_eq!(state.history.entries().len(), history_len);
}

#[test]
fn pixel_layer_with_a_selection_keeps_edit_transforms_and_the_shortcut() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 120, "height": 100})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 20, "y": 20, "width": 60, "height": 50})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();

    let rows = crate::menus::menu_rows(&app);
    for id in TRANSFORMS {
        let row = crate::menus::row(&rows, id).unwrap_or_else(|| panic!("missing menu item {id}"));
        assert!(row.enabled, "{id} stays enabled");
    }
    let mut harness = app_harness(app);
    tap(&mut harness, Key::T, Modifiers::COMMAND);
    assert!(harness.state().ui.transform.is_some());
}
