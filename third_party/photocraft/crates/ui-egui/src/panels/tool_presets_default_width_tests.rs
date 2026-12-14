use egui::vec2;
use serde_json::{Value, json};

use super::{DockSpecs, PhotocraftApp, dock_specs, spec};

fn invoke(app: &mut PhotocraftApp, command: &str, params: Value) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, command, params).unwrap();
}

#[test]
fn window_menu_opens_tool_presets_at_its_standalone_minimum_width() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let panel = "toolPresets";
    let original = dock_specs(&mut app);
    assert_eq!(spec(&original, panel).limits.min.x, 220.0);

    invoke(&mut app, "window.panel.toolPresets", json!({}));
    let floating = app.ui.docking.layout().floating.iter().find(|window| window.contains(panel)).unwrap();
    assert_eq!(floating.rect.size(), vec2(208.0, 380.0));
    let opened = dock_specs(&mut app);
    let limits = spec(&opened, panel).limits;
    assert_eq!(limits.clamp(vec2(150.0, 380.0)), vec2(208.0, 380.0));
    assert_eq!(limits.clamp(vec2(260.0, 380.0)), vec2(260.0, 380.0));

    invoke(&mut app, "window.panel.dock", json!({"panel": panel, "anchor": "color"}));
    assert!(!app.ui.docking.layout().floating.iter().any(|window| window.contains(panel)));
    assert_eq!(spec(&dock_specs(&mut app), panel).limits.min.x, 220.0, "docking restores the usual panel limit");
}

#[test]
fn other_floating_panels_keep_their_widths_when_tool_presets_is_open() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    invoke(&mut app, "window.panel.toolPresets", json!({}));
    invoke(&mut app, "window.panel.cloneSource", json!({}));
    let panel = "cloneSource";
    let floating = app.ui.docking.layout().floating.iter().find(|window| window.contains(panel)).unwrap();
    assert_eq!(floating.rect.size(), vec2(300.0, 360.0));
    assert_eq!(spec(&DockSpecs::of(&app), panel).limits.min.x, 220.0);
}
