//! #17768: Reset Tool on the Pencil resets its tip and dynamics to defaults but leaves Pressure
//! for Size and Pressure for Opacity as they were. A first use starts with both off; Reset All
//! Tools and other tools' Reset Tool are unchanged.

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

fn invoke(app: &mut PhotocraftApp, id: &str, params: serde_json::Value) {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("ui.menu.invoke", json!({"id": id, "params": params}));
    handle(app, &ctx, &req);
    app.sync_views();
}

fn pick(app: &mut PhotocraftApp, tool: Tool) {
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(app);
    app.sync_views();
}

fn pressure(app: &mut PhotocraftApp) -> (bool, bool) {
    let b = app.run("brush.get", json!({})).unwrap();
    (b["pressureSize"].as_bool().unwrap(), b["pressureOpacity"].as_bool().unwrap())
}

#[test]
fn reset_tool_keeps_each_pencil_pressure_toggle_and_resets_the_tip_and_dynamics() {
    for toggles in [(true, false), (false, true), (true, true), (false, false)] {
        let mut app = app();
        pick(&mut app, Tool::Pencil);
        let default_brush = app.run("brush.get", json!({})).unwrap();
        app.run(
            "tools.setBrush",
            json!({
                "brush": {
                    "size": 57,
                    "hardness": 0.3,
                    "spacing": 0.6,
                    "pressureSize": toggles.0,
                    "pressureOpacity": toggles.1,
                    "shapeDynamics": {"enabled": true, "size": {"minimum": 0.5, "control": "off"}}
                }
            }),
        )
        .unwrap();
        assert_eq!(pressure(&mut app), toggles, "set before the reset");

        invoke(&mut app, "tool.reset", json!({}));

        assert_eq!(pressure(&mut app), toggles, "the toggles stay as they were");
        let after = app.run("brush.get", json!({})).unwrap();
        assert_eq!(after["size"], default_brush["size"], "size back to default");
        assert_eq!(after["hardness"], default_brush["hardness"], "hardness back to default");
        assert_eq!(after["spacing"], default_brush["spacing"], "spacing back to default");
        assert_eq!(after["shapeDynamics"], default_brush["shapeDynamics"], "dynamics back to default");
    }
}

#[test]
fn first_use_reset_all_and_other_tools_are_unchanged() {
    let mut app = app();
    pick(&mut app, Tool::Pencil);
    assert_eq!(pressure(&mut app), (false, false), "first use starts with both off");

    app.run("tools.setBrush", json!({"brush": {"pressureSize": true, "pressureOpacity": true}})).unwrap();
    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));
    assert_eq!(pressure(&mut app), (false, false), "Reset All Tools clears both");

    for tool in [Tool::Brush, Tool::CloneStamp] {
        pick(&mut app, tool);
        app.run("tools.setBrush", json!({"brush": {"pressureSize": true, "pressureOpacity": true}})).unwrap();
        invoke(&mut app, "tool.reset", json!({}));
        assert_eq!(pressure(&mut app), (false, false), "{tool:?}: Reset Tool still clears both");
    }
}
