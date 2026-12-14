//! #18192: Reset Tool / Reset All Tools turn Resize Windows to Fit off, and a Zoom tool preset
//! stores and restores Preferences › Zoom Resizes Windows (the same value the checkbox shows).

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, handle};
use crate::panels::preset_panels::tool_presets::{new_params, select};
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    app.sync_views();
    app
}

fn invoke(app: &mut PhotocraftApp, id: &str, params: Value) {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("ui.menu.invoke", json!({"id": id, "params": params}));
    handle(app, &ctx, &req);
    app.sync_views();
}

fn set_resize(app: &mut PhotocraftApp, on: bool) {
    app.session.prefs.edit(|p| p.general.zoom_resizes_windows = on);
}

fn resize_on(app: &PhotocraftApp) -> bool {
    app.session.prefs().general.zoom_resizes_windows
}

#[test]
fn reset_tool_on_zoom_turns_resize_windows_to_fit_off() {
    let mut app = app();
    app.ui.tool = Tool::Zoom;
    set_resize(&mut app, true);

    invoke(&mut app, "tool.reset", json!({}));

    assert!(!resize_on(&app), "Reset Tool on Zoom turns Resize Windows to Fit off");
    assert_eq!(app.ui.tool, Tool::Zoom);
}

#[test]
fn reset_all_tools_turns_resize_windows_to_fit_off() {
    let mut app = app();
    app.ui.tool = Tool::Brush;
    set_resize(&mut app, true);

    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));

    assert!(!resize_on(&app), "Reset All Tools turns Resize Windows to Fit off");
}

#[test]
fn zoom_preset_stores_and_restores_resize_windows_to_fit() {
    let mut app = app();
    app.ui.tool = Tool::Zoom;
    app.ui.tool_options.zoom_in = false;
    app.ui.tool_options.zoom_scrubby = false;
    set_resize(&mut app, true);

    let p = new_params(&app, Tool::Zoom);
    assert_eq!(p["options"]["toolOptions"]["zoom_resizes_windows"], json!(true));
    let name = app.run("tool.presets.new", p).unwrap()["name"].as_str().unwrap().to_string();

    set_resize(&mut app, false);
    app.ui.tool_options.zoom_in = true;
    app.ui.tool_options.zoom_scrubby = true;
    select(&mut app, &name);
    assert!(resize_on(&app), "a Zoom preset with Resize Windows to Fit on turns it on");
    assert!(!app.ui.tool_options.zoom_in);
    assert!(!app.ui.tool_options.zoom_scrubby);

    set_resize(&mut app, false);
    app.ui.tool = Tool::Zoom;
    let off = new_params(&app, Tool::Zoom);
    assert_eq!(off["options"]["toolOptions"]["zoom_resizes_windows"], json!(false));
    let off_name = app.run("tool.presets.new", off).unwrap()["name"].as_str().unwrap().to_string();
    set_resize(&mut app, true);
    select(&mut app, &off_name);
    assert!(!resize_on(&app), "a Zoom preset with Resize Windows to Fit off turns it off");
}

#[test]
fn reset_tool_on_another_tool_leaves_resize_windows_to_fit() {
    let mut app = app();
    set_resize(&mut app, true);
    app.ui.tool = Tool::Hand;
    app.ui.tool_options.hand_scroll_all = true;

    invoke(&mut app, "tool.reset", json!({}));

    assert!(resize_on(&app), "Reset Tool on Hand leaves Resize Windows to Fit on");
    assert!(!app.ui.tool_options.hand_scroll_all, "Hand's own option still resets");

    app.ui.tool = Tool::Brush;
    invoke(&mut app, "tool.reset", json!({}));
    assert!(resize_on(&app), "Reset Tool on Brush leaves Resize Windows to Fit on");
}

#[test]
fn reset_and_preset_keep_preference_as_the_single_value() {
    let mut app = app();
    app.ui.tool = Tool::Zoom;
    set_resize(&mut app, true);
    invoke(&mut app, "tool.reset", json!({}));
    assert!(!app.session.prefs().general.zoom_resizes_windows);

    set_resize(&mut app, true);
    let name = app.run("tool.presets.new", new_params(&app, Tool::Zoom)).unwrap()["name"].as_str().unwrap().to_string();
    set_resize(&mut app, false);
    select(&mut app, &name);
    assert!(app.session.prefs().general.zoom_resizes_windows);
}
