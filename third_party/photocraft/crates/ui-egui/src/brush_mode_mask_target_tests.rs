//! #17638: the Brush exposes the same modes in its options bar, canvas menu and keyboard cycle.

use craft::ui::patterns::blend_keys::BlendStep;
use craft::ui::runtime::commands::CommandRef;
use photocraft_doc::BlendMode;
use serde_json::json;

use super::{PaintMode, disabled_modes, mode_entries};
use crate::brush_mode_menu;
use crate::{PhotocraftApp, state::Tool};

const DISABLED: [&str; 8] = ["Behind", "Clear", "Darker Color", "Lighter Color", "Hue", "Saturation", "Color", "Luminosity"];

fn brush_on_a_layer_with_mask() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    app.ui.tool = Tool::Brush;
    app
}

fn dropdown_rows(app: &PhotocraftApp) -> Vec<(&'static str, bool)> {
    mode_entries(&disabled_modes(&brush_mode_menu::PaintModes::of(app), brush_mode_menu::limits_layer_mask_modes(app, app.ui.tool)), false)
        .iter()
        .filter_map(|entry| entry.value().map(|mode: &PaintMode| (mode.text(), entry.is_enabled())))
        .collect()
}

fn canvas_menu_rows(app: &PhotocraftApp) -> Vec<(String, bool)> {
    brush_mode_menu::entries(app, app.ui.tool, false)
        .iter()
        .filter_map(|entry| entry.value().map(|row| (row.clone(), entry.is_enabled())))
        .filter(|(row, _)| row != "Edit Brush…")
        .collect()
}

#[test]
fn brush_layer_mask_disables_exactly_eight_modes_in_both_menus() {
    let mut app = brush_on_a_layer_with_mask();
    let normal = dropdown_rows(&app);
    assert!(normal.iter().all(|(_, enabled)| *enabled));
    app.run("channel.target", json!({"channel": "mask"})).unwrap();

    let dropdown = dropdown_rows(&app);
    let menu = canvas_menu_rows(&app);
    assert_eq!(dropdown.iter().map(|(name, _)| *name).collect::<Vec<_>>(), normal.iter().map(|(name, _)| *name).collect::<Vec<_>>());
    assert_eq!(dropdown.iter().filter_map(|(name, enabled)| (!enabled).then_some(*name)).collect::<Vec<_>>(), DISABLED);
    assert_eq!(menu.iter().map(|(name, enabled)| (name.as_str(), *enabled)).collect::<Vec<_>>(), dropdown);

    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(dropdown_rows(&app), normal);
    assert!(canvas_menu_rows(&app).iter().all(|(_, enabled)| *enabled));
}

#[test]
fn brush_blend_step_skips_behind_and_clear_only_while_the_layer_mask_is_targeted() {
    let mut app = brush_on_a_layer_with_mask();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"mode": "Dissolve", "behind": false}})).unwrap();
    let step = |app: &mut PhotocraftApp, direction| {
        assert!(crate::blend_keys::fired(app, &crate::blend_keys::test_fired(CommandRef::from(direction))));
    };
    step(&mut app, BlendStep::Next);
    assert_eq!(app.session.tools.brush.mode, BlendMode::Darken);
    step(&mut app, BlendStep::Previous);
    assert_eq!(app.session.tools.brush.mode, BlendMode::Dissolve);

    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    step(&mut app, BlendStep::Next);
    assert!(app.session.tools.brush.behind);
}

#[test]
fn alpha_quick_mask_and_pencil_keep_their_mode_lists() {
    let mut app = brush_on_a_layer_with_mask();
    let brush_modes = dropdown_rows(&app);
    app.run("channel.new", json!({"name": "Alpha 1"})).unwrap();
    assert_eq!(dropdown_rows(&app), brush_modes);
    assert!(canvas_menu_rows(&app).iter().all(|(_, enabled)| *enabled));

    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_eq!(dropdown_rows(&app), brush_modes);
    assert!(canvas_menu_rows(&app).iter().all(|(_, enabled)| *enabled));

    app.run("select.editInQuickMaskMode", json!({"on": false})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    app.ui.tool = Tool::Pencil;
    assert_eq!(dropdown_rows(&app), brush_modes);
    assert!(canvas_menu_rows(&app).iter().all(|(_, enabled)| *enabled));
}
