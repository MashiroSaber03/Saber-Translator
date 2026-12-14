use serde_json::json;

use super::{RESET, RESET_ALL, invoke};
use crate::PhotocraftApp;
use crate::state::{Tool, ToolOptions};

fn art_history_brush(pressure_size: bool, pressure_opacity: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 200})).unwrap();
    app.ui.tool = Tool::ArtHistoryBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"pressureSize": pressure_size, "pressureOpacity": pressure_opacity}})).unwrap();
    app
}

fn pressure(app: &PhotocraftApp) -> (bool, bool) {
    let brush = &app.session.tools.brush;
    (brush.pressure_size, brush.pressure_opacity)
}

#[test]
fn reset_tool_keeps_each_art_history_brush_pressure_toggle() {
    let defaults = ToolOptions::default();
    for toggles in [(true, false), (false, true), (true, true), (false, false)] {
        let mut app = art_history_brush(toggles.0, toggles.1);
        assert_eq!(pressure(&app), toggles);
        app.ui.tool_options.art_history_style = "dab".into();
        app.ui.tool_options.art_history_area = 120.0;
        app.ui.tool_options.art_history_tolerance = 25.0;

        invoke(&mut app, RESET, &json!({})).unwrap().unwrap();

        assert_eq!(pressure(&app), toggles);
        assert_eq!(app.ui.tool_options.art_history_style, defaults.art_history_style);
        assert_eq!(app.ui.tool_options.art_history_area, defaults.art_history_area);
        assert_eq!(app.ui.tool_options.art_history_tolerance, defaults.art_history_tolerance);
    }
}

#[test]
fn reset_all_tools_clears_the_art_history_brush_pressure_toggles() {
    let mut app = art_history_brush(true, true);
    assert_eq!(pressure(&app), (true, true));

    invoke(&mut app, RESET_ALL, &json!({"confirmed": true})).unwrap().unwrap();

    assert_eq!(pressure(&app), (false, false));
}
