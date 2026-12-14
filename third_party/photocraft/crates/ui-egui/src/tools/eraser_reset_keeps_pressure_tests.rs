//! #17700: Reset Tool on the Eraser resets its tip (13 px, hardness 100 %, spacing 25 %) but leaves
//! Pressure for Size and Pressure for Opacity as they were. Other tools' Reset Tool is unchanged.

use serde_json::json;

use crate::PhotocraftApp;
use crate::control::{ControlRequest, handle};
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 200})).unwrap();
    app.sync_views();
    app
}

/// Run a menu command as the control channel does, then the frame's sync.
fn invoke(app: &mut PhotocraftApp, id: &str, params: serde_json::Value) {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("ui.menu.invoke", json!({"id": id, "params": params}));
    handle(app, &ctx, &req);
    app.sync_views();
}

/// Pick `tool`, and swap its brush in as a frame does.
fn pick(app: &mut PhotocraftApp, tool: Tool) {
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(app);
    app.sync_views();
}

/// Pressure for Size and Pressure for Opacity, as `brush.get` reports them.
fn pressure(app: &mut PhotocraftApp) -> (bool, bool) {
    let b = app.run("brush.get", json!({})).unwrap();
    (b["pressureSize"].as_bool().unwrap(), b["pressureOpacity"].as_bool().unwrap())
}

/// Size, hardness and spacing of the live brush.
fn tip(app: &mut PhotocraftApp) -> [f64; 3] {
    let b = app.run("brush.get", json!({})).unwrap();
    ["size", "hardness", "spacing"].map(|k| (b[k].as_f64().unwrap() * 1e4).round() / 1e4)
}

/// The Eraser with `toggles` set and a tip that isn't its starting one, then Reset Tool.
fn reset_eraser_with(toggles: (bool, bool)) -> Box<PhotocraftApp> {
    let mut app = app();
    pick(&mut app, Tool::Eraser);
    app.run("tools.setBrush", json!({"brush": {"size": 57, "hardness": 0.3, "spacing": 0.6, "pressureSize": toggles.0, "pressureOpacity": toggles.1}}))
        .unwrap();
    assert_eq!(pressure(&mut app), toggles, "set before the reset");
    invoke(&mut app, "tool.reset", json!({}));
    app
}

#[test]
fn reset_tool_keeps_each_eraser_pressure_toggle_and_resets_the_tip() {
    for toggles in [(true, false), (false, true), (true, true), (false, false)] {
        let mut app = reset_eraser_with(toggles);
        assert_eq!(pressure(&mut app), toggles, "the toggles stay as they were");
        assert_eq!(tip(&mut app), [13.0, 1.0, 0.25], "the tip is back to its defaults");
    }
}

#[test]
fn a_first_use_of_the_eraser_starts_with_both_toggles_off() {
    let mut app = app();
    pick(&mut app, Tool::Eraser);
    assert_eq!(pressure(&mut app), (false, false));
}

#[test]
fn other_tools_reset_tool_still_clears_the_toggles() {
    for tool in [Tool::Brush, Tool::CloneStamp] {
        let mut app = app();
        pick(&mut app, tool);
        app.run("tools.setBrush", json!({"brush": {"pressureSize": true, "pressureOpacity": true}})).unwrap();
        invoke(&mut app, "tool.reset", json!({}));
        assert_eq!(pressure(&mut app), (false, false), "{tool:?}");
    }
}
