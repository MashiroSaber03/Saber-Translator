//! #17461: without a selection Fill opens on Foreground Color where it would open on Content-Aware, and Alt+Reset
//! restores Foreground Color; the stand-in is not remembered, so a later open with a selection shows Content-Aware
//! again.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use serde_json::json;

use super::*;
use crate::smart_filter_dialog::tests::{cancel, confirm, set};

const SELECT: &str = "select.rect";

/// A white 40×30 document with a pixel layer "Paint" active and a selection.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    select(&mut app);
    app
}

fn select(app: &mut PhotocraftApp) {
    app.run(SELECT, json!({"x": 5, "y": 5, "width": 20, "height": 15})).unwrap();
}

fn contents(app: &PhotocraftApp, id: DialogId) -> String {
    let dialog = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("a hosted dialog");
    dialog.fields().text("contents").expect("a Contents value").to_string()
}

/// OK on a Content-Aware fill of the selection, so the dialog remembers Content-Aware.
fn remember_content_aware(app: &mut PhotocraftApp) {
    let id = open(app);
    set(app, id, "contents", json!("contentAware"));
    confirm(app, id);
    let id = open(app);
    assert_eq!(contents(app, id), "contentAware", "remembered after OK");
    cancel(app, id);
}

#[test]
fn a_remembered_content_aware_opens_as_foreground_without_a_selection() {
    let mut app = app();
    remember_content_aware(&mut app);
    app.run("select.deselect", json!({})).unwrap();
    let id = open(&mut app);
    assert_eq!(contents(&app, id), "foreground");
    cancel(&mut app, id);
}

#[test]
fn the_stand_in_is_not_remembered() {
    let mut app = app();
    remember_content_aware(&mut app);
    app.run("select.deselect", json!({})).unwrap();
    let id = open(&mut app);
    cancel(&mut app, id);
    select(&mut app);
    let id = open(&mut app);
    assert_eq!(contents(&app, id), "contentAware", "the remembered Contents is back with a selection");
    cancel(&mut app, id);
}

#[test]
fn fresh_settings_without_a_selection_open_on_foreground() {
    let mut app = app();
    app.run("select.deselect", json!({})).unwrap();
    let id = open(&mut app);
    assert_eq!(contents(&app, id), "foreground");
    cancel(&mut app, id);
}

#[test]
fn alt_reset_goes_to_foreground_only_without_a_selection() {
    let mut app = app();
    let ctx = app.ctx().clone();
    let id = open(&mut app);
    let with_selection = defaults([0.0; 3], None, None, None);
    set(&mut app, id, "contents", json!("white"));
    assert!(app.framework.dialogs.reset_by_id(&ctx, id), "Reset changes the values");
    assert_eq!(contents(&app, id).as_str(), with_selection.text("contents").unwrap(), "with a selection: the reset target");
    cancel(&mut app, id);

    app.run("select.deselect", json!({})).unwrap();
    let id = open(&mut app);
    set(&mut app, id, "contents", json!("white"));
    assert!(app.framework.dialogs.reset_by_id(&ctx, id), "Reset changes the values");
    assert_eq!(contents(&app, id), "foreground");
    cancel(&mut app, id);
}
