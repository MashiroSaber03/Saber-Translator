//! "Don't show again" of Find and Replace Text's three questions, kept in the preferences (#18264).

use super::*;
use crate::Services;
use crate::dialogs::alerts::{dismissed, remember_skip};
use photocraft_doc::LayerContent;
use photocraft_engine::Session;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app
}

fn type_layer(app: &mut PhotocraftApp, text: &str) -> u64 {
    app.run("type.create", json!({"text": text, "x": 10, "y": 30})).unwrap()["layer"].as_u64().unwrap()
}

/// A hidden (`hidden`) or locked type layer saying "cat".
fn blocked_layer(app: &mut PhotocraftApp, hidden: bool) -> u64 {
    let layer = type_layer(app, "cat");
    app.run("layer.setProps", json!({"layer": layer, "visible": !hidden, "locked": !hidden})).unwrap();
    layer
}

fn text(app: &PhotocraftApp, layer: u64) -> &str {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(LayerId(layer)).unwrap().content else { panic!("expected a type layer") };
    &text.text
}

fn search(app: &mut PhotocraftApp) {
    open(app).unwrap();
    set_field(app, "find", json!("cat")).unwrap();
    set_field(app, "replace", json!("dog")).unwrap();
}

#[test]
fn ok_on_the_end_message_stores_its_own_setting_and_the_next_search_ends_silently() {
    let mut app = app();
    let layer = type_layer(&mut app, "cat");
    search(&mut app);
    command(&mut app, "changeAll").unwrap();
    set_field(&mut app, "dontShowAgain", json!(true)).unwrap();
    command(&mut app, "ok").unwrap();
    assert!(dismissed(&app, END_PREF));
    assert!(!dismissed(&app, "findReplaceHidden") && !dismissed(&app, "findReplaceLocked"), "one setting per kind");

    app.run("type.edit", json!({"layer": layer, "text": "cat"})).unwrap();
    search(&mut app);
    let reply = command(&mut app, "changeAll").unwrap();
    assert_eq!(reply["endMessage"]["shown"], false);
    assert!(inspect(&app).is_none(), "the search ends as OK ends it");
    assert_eq!(text(&app, layer), "dog");
}

#[test]
fn an_unticked_ok_stores_nothing() {
    let mut app = app();
    type_layer(&mut app, "cat");
    search(&mut app);
    command(&mut app, "changeAll").unwrap();
    command(&mut app, "ok").unwrap();
    assert!(!dismissed(&app, END_PREF));
}

#[test]
fn ticked_skip_all_stores_the_kind_and_ticked_cancel_stores_nothing() {
    let mut app = app();
    type_layer(&mut app, "cat");
    blocked_layer(&mut app, true);
    blocked_layer(&mut app, false);
    search(&mut app);
    command(&mut app, "changeAll").unwrap();
    assert!(inspect(&app).unwrap()["warning"].is_object());
    set_field(&mut app, "dontShowAgain", json!(true)).unwrap();
    command(&mut app, "skipAll").unwrap();
    assert!(dismissed(&app, "findReplaceHidden"));
    // The locked question still comes; ticked and cancelled, it is not stored.
    assert!(inspect(&app).unwrap()["warning"].is_object());
    set_field(&mut app, "dontShowAgain", json!(true)).unwrap();
    command(&mut app, "cancelSearch").unwrap();
    assert!(!dismissed(&app, "findReplaceLocked"));
}

#[test]
fn with_all_three_silenced_change_all_changes_the_open_layers_and_closes_without_a_question() {
    let mut app = app();
    let t1 = type_layer(&mut app, "cat one");
    let blocked = [blocked_layer(&mut app, true), blocked_layer(&mut app, false), blocked_layer(&mut app, true), blocked_layer(&mut app, false)];
    let t2 = type_layer(&mut app, "cat two");
    app.run("layer.select", json!({"layer": t1})).unwrap();
    for pref in ["findReplaceHidden", "findReplaceLocked", END_PREF] {
        remember_skip(&mut app, pref);
    }
    let before = app.session.active().unwrap().history.past_len();
    search(&mut app);
    let reply = command(&mut app, "changeAll").unwrap();
    assert!(reply.get("warning").is_none(), "{reply}");
    assert_eq!(reply["endMessage"]["shown"], false);
    assert!(inspect(&app).is_none());
    assert_eq!((text(&app, t1), text(&app, t2)), ("dog one", "dog two"));
    for layer in blocked {
        assert_eq!(text(&app, layer), "cat");
    }
    assert_eq!(app.session.active().unwrap().history.past_len(), before + 1);
    assert_eq!(app.session.active().unwrap().active_layer, Some(LayerId(t1)));
}

#[test]
fn the_three_settings_survive_a_restart_and_the_warning_reset_restores_them_ticked() {
    let files = std::sync::Arc::new(craft::settings::testing::MemoryFiles::new());
    let mut first = PhotocraftApp::new(Session::new(), crate::testing::services_over(&files));
    first.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    type_layer(&mut first, "cat");
    search(&mut first);
    command(&mut first, "changeAll").unwrap();
    set_field(&mut first, "dontShowAgain", json!(true)).unwrap();
    command(&mut first, "ok").unwrap();
    remember_skip(&mut first, "findReplaceHidden");
    remember_skip(&mut first, "findReplaceLocked");
    drop(first);

    let mut app = PhotocraftApp::new(Session::new(), crate::testing::services_over(&files));
    for pref in ["findReplaceHidden", "findReplaceLocked", END_PREF] {
        assert!(dismissed(&app, pref), "{pref} is kept after a restart");
    }

    // Reset All Warning Dialogs brings the questions back, their box ticked the first time.
    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    type_layer(&mut app, "cat");
    blocked_layer(&mut app, true);
    search(&mut app);
    command(&mut app, "changeAll").unwrap();
    assert_eq!(inspect(&app).unwrap()["warning"]["dontShowAgain"], true);
    command(&mut app, "skip").unwrap();
    assert_eq!(inspect(&app).unwrap()["endMessage"]["dontShowAgain"], true);
}
