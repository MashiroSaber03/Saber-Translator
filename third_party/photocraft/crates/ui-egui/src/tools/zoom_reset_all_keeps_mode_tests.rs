//! #18191: Reset All Tools leaves the Zoom tool in Zoom Out mode when it was set, as Reset Tool
//! already does, while resetting Scrubby Zoom and the other tools' options.

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::state::{Tool, ToolOptions};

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

fn answer_dialog(app: &mut PhotocraftApp, method: &str, dialog: &str) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new(method, json!({"dialog": dialog}));
    let out = match handle(app, &ctx, &req) {
        Reply::Done(v) => v,
        _ => panic!("{method}: expected an immediate reply"),
    };
    app.sync_views();
    out
}

#[test]
fn reset_all_tools_keeps_zoom_out_and_resets_scrubby_zoom() {
    let mut app = app();
    app.ui.tool = Tool::Zoom;
    app.ui.tool_options.zoom_in = false;
    app.ui.tool_options.zoom_scrubby = false;

    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));

    assert!(!app.ui.tool_options.zoom_in, "Zoom Out stays selected");
    assert!(app.ui.tool_options.zoom_scrubby, "Scrubby Zoom goes back to on");
    assert_eq!(app.ui.tool, Tool::Zoom, "Zoom stays the current tool");
}

#[test]
fn reset_all_tools_keeps_zoom_in_when_selected() {
    let mut app = app();
    app.ui.tool = Tool::Zoom;
    app.ui.tool_options.zoom_in = true;
    app.ui.tool_options.zoom_scrubby = false;

    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));

    assert!(app.ui.tool_options.zoom_in);
    assert!(app.ui.tool_options.zoom_scrubby);
}

#[test]
fn reset_all_tools_confirmation_ok_keeps_zoom_out_and_cancel_changes_nothing() {
    let mut app = app();
    let ctx = app.ctx().clone();
    app.ui.tool = Tool::Zoom;
    app.ui.tool_options.zoom_in = false;
    app.ui.tool_options.zoom_scrubby = false;
    app.ui.tool_options.feather = 14.0;

    let dialog = crate::menus::invoke(&mut app, &ctx, "tool.resetAll", json!({})).unwrap()["dialog"].as_str().unwrap().to_string();
    assert_eq!(answer_dialog(&mut app, "ui.dialog.cancel", &dialog)["ok"], true);
    assert!(!app.ui.tool_options.zoom_in);
    assert!(!app.ui.tool_options.zoom_scrubby, "Cancel keeps Scrubby Zoom off");
    assert_eq!(app.ui.tool_options.feather, 14.0, "Cancel keeps other options");

    let dialog = crate::menus::invoke(&mut app, &ctx, "tool.resetAll", json!({})).unwrap()["dialog"].as_str().unwrap().to_string();
    assert_eq!(answer_dialog(&mut app, "ui.dialog.confirm", &dialog)["ok"], true);
    assert!(!app.ui.tool_options.zoom_in, "OK keeps Zoom Out");
    assert!(app.ui.tool_options.zoom_scrubby, "OK resets Scrubby Zoom to on");
    assert_eq!(app.ui.tool_options.feather, ToolOptions::default().feather);
    assert_eq!(app.ui.tool, Tool::Zoom);
}

#[test]
fn reset_all_tools_still_resets_unmeasured_kept_options_and_other_tools() {
    let mut app = app();
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": 45}})).unwrap();
    app.ui.tool_options.zoom_in = false;
    app.ui.tool_options.patch_structure = 7.0;
    app.ui.tool_options.patch_color = 5.0;
    app.ui.tool_options.cam_mode = "extend".into();
    app.ui.tool_options.move_auto_select = false;
    app.ui.tool_options.set_selection_mode(Tool::Lasso, 2);

    invoke(&mut app, "tool.resetAll", json!({"confirmed": true}));

    let d = ToolOptions::default();
    assert!(!app.ui.tool_options.zoom_in, "Zoom Out stays across Reset All Tools even when another tool is active");
    assert_eq!((app.ui.tool_options.patch_structure, app.ui.tool_options.patch_color), (d.patch_structure, d.patch_color));
    assert_eq!(app.ui.tool_options.cam_mode, d.cam_mode);
    assert_eq!(app.ui.tool_options.move_auto_select, d.move_auto_select);
    assert_eq!(app.ui.tool_options.selection_mode(Tool::Lasso), 0, "the Lasso's operation resets even while Brush is active");
    assert_eq!(app.run("brush.get", json!({})).unwrap()["size"].as_f64().unwrap(), 13.0);
}
