//! The end-of-search message of Find and Replace Text (#14665).

use super::*;
use crate::Services;
use egui_kittest::kittest::Queryable as _;
use photocraft_engine::Session;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app
}

fn type_layer(app: &mut PhotocraftApp, text: &str) -> u64 {
    app.run("type.create", json!({"text": text, "x": 10, "y": 30})).unwrap()["layer"].as_u64().unwrap()
}

/// A raster layer on top, active when the window opens, and the window searching for "cat".
fn open_over_raster(app: &mut PhotocraftApp) -> LayerId {
    let raster = LayerId(app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    open(app).unwrap();
    set_field(app, "find", json!("cat")).unwrap();
    set_field(app, "replace", json!("dog")).unwrap();
    raster
}

fn end(app: &PhotocraftApp) -> Value {
    inspect(app).unwrap()["endMessage"].clone()
}

#[test]
fn a_find_walk_without_replacements_ends_with_none_found() {
    let mut app = app();
    let layer = type_layer(&mut app, "cat cat");
    let raster = open_over_raster(&mut app);
    for _ in 0..2 {
        let reply = command(&mut app, "find").unwrap();
        assert_eq!(reply["found"]["layer"], layer);
        assert!(reply.get("endMessage").is_none(), "a match is not the end: {reply}");
        assert!(end(&app).is_null());
    }
    let reply = command(&mut app, "find").unwrap();
    assert_eq!(reply["endMessage"]["message"], "None found, no replacements made.");
    assert_eq!(reply["endMessage"]["replacements"], 0);
    assert_eq!(end(&app)["message"], "None found, no replacements made.");
    assert!(command(&mut app, "find").is_err(), "the message is answered first");

    // OK closes the message and the window and makes the opening layer active again.
    assert_eq!(command(&mut app, "ok").unwrap()["closed"], true);
    assert!(inspect(&app).is_none());
    assert_eq!(app.session.active().unwrap().active_layer, Some(raster));
    assert!(app.ui.text_edit.is_none());
}

#[test]
fn change_find_past_the_last_match_reports_one_replacement() {
    let mut app = app();
    type_layer(&mut app, "cat");
    open_over_raster(&mut app);
    command(&mut app, "find").unwrap();
    let reply = command(&mut app, "changeFind").unwrap();
    assert!(reply["changed"].is_object());
    assert_eq!(reply["endMessage"]["message"], "No more found, one replacement made.");
    assert_eq!(reply["endMessage"]["replacements"], 1);
}

#[test]
fn change_all_counts_every_replacement_since_the_window_opened() {
    let mut app = app();
    type_layer(&mut app, "cat cat");
    type_layer(&mut app, "cat");
    open_over_raster(&mut app);
    command(&mut app, "find").unwrap();
    // Change alone does not end the search, and Find Next adds nothing to the count.
    assert!(command(&mut app, "change").unwrap().get("endMessage").is_none());
    command(&mut app, "find").unwrap();
    let reply = command(&mut app, "changeAll").unwrap();
    assert_eq!(reply["count"], 2);
    assert_eq!(reply["endMessage"]["replacements"], 3);
    assert_eq!(end(&app)["message"], "No more found, 3 replacements made.");

    // A new opening counts from zero.
    command(&mut app, "ok").unwrap();
    open(&mut app).unwrap();
    assert_eq!(command(&mut app, "changeAll").unwrap()["endMessage"]["message"], "None found, no replacements made.");
}

#[test]
fn enter_steps_to_the_next_layer_without_the_message() {
    let mut app = app();
    type_layer(&mut app, "cat");
    open_over_raster(&mut app);
    for _ in 0..3 {
        assert!(command(&mut app, "nextLayer").unwrap().get("endMessage").is_none());
    }
    assert!(end(&app).is_null());
}

#[test]
fn the_command_reply_says_when_the_round_ended() {
    let mut app = app();
    type_layer(&mut app, "cat");
    let find = |app: &mut PhotocraftApp, action: &str| app.run(COMMAND, json!({"find": "cat", "replace": "dog", "action": action})).unwrap();
    assert_eq!(find(&mut app, "find")["searchEnded"], false);
    assert_eq!(find(&mut app, "find")["searchEnded"], true);
    let all = find(&mut app, "changeAll");
    assert_eq!((all["count"].as_u64(), all["searchEnded"].as_bool()), (Some(1), Some(true)));
}

#[test]
fn enter_answers_the_message_and_closes_the_window() {
    let mut app = app();
    type_layer(&mut app, "cat");
    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(960.0, 660.0)).build_ui_state(
        |ui, app| {
            super::show(app, ui.ctx());
            escape(app, ui.ctx());
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    let raster = open_over_raster(h.state_mut());
    h.run_steps(3);
    command(h.state_mut(), "changeAll").unwrap();
    h.run_steps(3);
    assert!(h.query_by_label("No more found, one replacement made.").is_some());
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert!(inspect(h.state()).is_none());
    assert_eq!(h.state().session.active().unwrap().active_layer, Some(raster));
}

#[test]
fn escape_answers_the_message_as_ok() {
    let mut app = app();
    type_layer(&mut app, "dog");
    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(960.0, 660.0)).build_ui_state(
        |ui, app| {
            super::show(app, ui.ctx());
            escape(app, ui.ctx());
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    open_over_raster(h.state_mut());
    h.run_steps(3);
    command(h.state_mut(), "find").unwrap();
    h.run_steps(3);
    assert!(!end(h.state()).is_null());
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(inspect(h.state()).is_none());
}
