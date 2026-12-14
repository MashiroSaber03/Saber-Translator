use egui::{Key, Modifiers};
use serde_json::{Value, json};

use crate::control::{ControlRequest, Reply, handle};
use crate::shortcut_dispatch::tests::{app_harness, tap};
use crate::{PhotocraftApp, Services, state::Tool};

const COMMAND: &str = "edit.freeTransform";

fn app(container_command: &str) -> (Box<PhotocraftApp>, u64) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 120, "height": 100})).unwrap();
    app.run("layer.new.layer", json!({"name": "Red"})).unwrap();
    app.run("select.rect", json!({"x": 20, "y": 20, "width": 60, "height": 50})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    let child = app.session.active().unwrap().active_layer.unwrap().0;
    let container = app.run(container_command, json!({"name": "Container"})).unwrap()["layer"].as_u64().unwrap();
    app.run("layer.select", json!({"layer": container})).unwrap();
    (app, child)
}

fn request(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let (request, _reply) = ControlRequest::new(method, params);
    let ctx = app.ctx().clone();
    match handle(app, &ctx, &request) {
        Reply::Done(value) => value,
        _ => panic!("{method} should reply immediately"),
    }
}

#[test]
fn the_single_targeted_artboard_refuses_free_transform_in_the_menu_shortcut_and_control() {
    let (mut app, _) = app("layer.new.artboardFromLayers");
    let menu = crate::menus::menu_rows(&app);
    assert!(!crate::menus::row(&menu, COMMAND).unwrap().enabled);
    assert!(crate::menus::is_enabled(&app, "edit.transform.scale"));
    assert!(crate::menus::is_enabled(&app, "edit.freeTransformCopy"));
    let list = request(&mut app, "engine.commands", json!({}));
    let item = list["result"].as_array().unwrap().iter().find(|item| item["id"] == COMMAND).unwrap();
    assert_eq!(item["enabled"], false);
    let why = item["disabledReason"].as_str().unwrap();
    assert!(why.contains("artboard"), "{why}");
    for method in ["engine.execute", "ui.menu.invoke"] {
        let denied = request(&mut app, method, json!({"command": COMMAND}));
        assert_eq!(denied["ok"], false, "{denied}");
        assert_eq!(denied["error"], why);
        assert!(app.ui.transform.is_none());
    }

    let before = app.session.active().unwrap().history.entries().len();
    let mut harness = app_harness(app);
    for tool in [Tool::Artboard, Tool::Brush] {
        crate::tool_memory::select(harness.state_mut(), tool);
        tap(&mut harness, Key::T, Modifiers::COMMAND);
        assert!(harness.state().ui.transform.is_none());
        assert!(!harness.state().dialog_open());
        assert_eq!(harness.state().session.active().unwrap().history.entries().len(), before);
    }
}

#[test]
fn free_transform_still_opens_for_a_child_of_an_artboard_and_an_ordinary_group() {
    let (mut child, id) = app("layer.new.artboardFromLayers");
    child.run("layer.select", json!({"layer": id})).unwrap();
    let (group, _) = app("layer.new.groupFromLayers");
    for app in [child, group] {
        let mut harness = app_harness(app);
        assert!(crate::menus::is_enabled(harness.state(), COMMAND));
        tap(&mut harness, Key::T, Modifiers::COMMAND);
        assert!(harness.state().ui.transform.is_some());
    }
}
