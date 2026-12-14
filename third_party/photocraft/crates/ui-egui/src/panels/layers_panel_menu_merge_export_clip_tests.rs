//! Layers panel menu: Ungroup, Quick Export, Export As, Merge, Merge Visible, clipping (#18480).

use craft::ui::menu::PanelRow;
use craft::ui::runtime::commands::CommandState;
use photocraft_engine::Session;
use serde_json::json;

use super::{command_states, panel_rows};
use crate::PhotocraftApp;
use crate::shortcuts::shortcut_label;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24, "background": "white"})).unwrap();
    app
}

fn ids(app: &PhotocraftApp) -> Vec<Option<String>> {
    panel_rows(app)
        .into_iter()
        .filter_map(|row| match row {
            PanelRow::Command(c) | PanelRow::Shortcut(c, _) => Some(Some(c.id.clone())),
            PanelRow::Separator => Some(None),
            _ => None,
        })
        .collect()
}

fn has(app: &PhotocraftApp, id: &str) -> bool {
    ids(app).iter().flatten().any(|x| x == id)
}

#[test]
fn a_group_offers_ungroup_and_merge_group_path() {
    let mut app = app();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    app.run("layer.groupLayers", json!({"name": "G"})).unwrap();
    assert!(has(&app, "layer.ungroupLayers"));
    assert!(has(&app, "layer.mergeLayers"));
    assert!(has(&app, "layer.mergeVisible"));
    assert!(has(&app, "layer.createClippingMask"));
}

#[test]
fn exports_are_offered_except_on_an_adjustment_layer() {
    let mut app = app();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    assert!(has(&app, "layer.quickExportAsPng"));
    assert!(has(&app, "layer.exportAs"));
    app.run("layer.newAdjustmentLayer.invert", json!({})).unwrap();
    assert!(!has(&app, "layer.quickExportAsPng"));
    assert!(!has(&app, "layer.exportAs"));
}

#[test]
fn a_clipped_layer_offers_release_clipping_mask() {
    let mut app = app();
    app.run("layer.new.layer", json!({"name": "Base"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Clip"})).unwrap();
    app.run("layer.createClippingMask", json!({})).unwrap();
    assert!(has(&app, "layer.releaseClippingMask"));
    assert!(!has(&app, "layer.createClippingMask"));
}

/// Whether the panel gives the Merge entry `title`, as a live entry.
fn merge_reads(app: &PhotocraftApp, title: &str) -> bool {
    let want = CommandState::new().enabled(true).title(title);
    command_states(app).into_iter().any(|(c, s)| c.id == "layer.mergeLayers" && s == want)
}

/// The Merge entry reads as the Layer menu's: Merge Clipping Mask on the base of a clipping group, Merge Group on a
/// group; it is left out when the Layer menu greys it.
#[test]
fn the_merge_entry_follows_the_layer_menu() {
    let mut app = app();
    assert!(!crate::menus::is_enabled(&app, "layer.mergeLayers"), "the Background alone cannot merge");
    assert!(!has(&app, "layer.mergeLayers"), "a greyed Merge is left out");
    app.run("layer.new.layer", json!({"name": "Base"})).unwrap();
    let base = app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.new.layer", json!({"name": "Clip"})).unwrap();
    app.run("layer.createClippingMask", json!({})).unwrap();
    app.run("layer.select", json!({"layer": base.0, "mode": "replace"})).unwrap();
    assert!(has(&app, "layer.mergeLayers"));
    assert!(merge_reads(&app, "Merge Clipping Mask"), "the base of a clipping group");
    app.run("layer.groupLayers", json!({"name": "G"})).unwrap();
    assert!(merge_reads(&app, "Merge Group"), "a group");
}

/// Release Clipping Mask shows Create Clipping Mask's key, which releases while the entry reads so.
#[test]
fn release_clipping_mask_shows_the_clipping_key() {
    let mut app = app();
    app.run("layer.new.layer", json!({"name": "Base"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Clip"})).unwrap();
    app.run("layer.createClippingMask", json!({})).unwrap();
    let shown = panel_rows(&app).into_iter().find_map(|row| match row {
        PanelRow::Shortcut(c, key) if c.id == "layer.releaseClippingMask" => Some(key.as_str().to_string()),
        _ => None,
    });
    assert!(shown.is_some(), "Release Clipping Mask shows a key");
    assert_eq!(shown, shortcut_label(&app, "layer.createClippingMask"));
}
