//! #18479: in the Layers panel menu Lock Layers… shows the Layer menu's Lock Layers key and Show Layers shows the
//! visibility key, like Hide Layers; the entries still run what they ran (the Lock Layers dialog, Show Layers).

use craft::keymap::CommandRef;
use craft::ui::menu::PanelRow;
use serde_json::json;

use super::{LayersMenuCommand, panel_rows};
use crate::PhotocraftApp;
use crate::shortcuts::shortcut_label;

fn doc_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    app
}

/// The row that runs `id`, with the key text it shows in place of its command's own chord (`None`: it shows its
/// command's own); `None` when no row runs `id`.
fn row(app: &PhotocraftApp, id: &str) -> Option<Option<String>> {
    panel_rows(app).into_iter().find_map(|row| match row {
        PanelRow::Command(c) if c.id == id => Some(None),
        PanelRow::Shortcut(c, key) if c.id == id => Some(Some(key.as_str().to_string())),
        _ => None,
    })
}

fn lock_dialog() -> String {
    CommandRef::from(LayersMenuCommand::LockLayersDialog).id.to_string()
}

/// Lock Layers… still opens the dialog and shows Lock Layers' key; a rebound key shows the new one.
#[test]
fn lock_layers_shows_the_layer_menus_key() {
    let mut app = doc_app();
    let shown = row(&app, &lock_dialog()).expect("the Lock Layers… row runs the dialog command");
    assert!(shown.is_some(), "Lock Layers… shows a key");
    assert_eq!(shown, shortcut_label(&app, "layer.lockLayers"), "the Layer menu's Lock Layers key");
    app.session.prefs.edit(|p| {
        p.shortcuts.insert("layer.lockLayers".into(), "Cmd+Alt+F8".into());
    });
    let rebound = row(&app, &lock_dialog()).unwrap();
    assert_ne!(rebound, shown, "a rebound key shows the new key");
    assert_eq!(rebound, shortcut_label(&app, "layer.lockLayers"));
}

/// With a hidden layer active the entry still runs Show Layers and shows the visibility key Hide Layers answers to.
#[test]
fn show_layers_shows_the_visibility_key() {
    let mut app = doc_app();
    assert_eq!(row(&app, "layer.hideLayers"), Some(None), "a visible layer: Hide Layers shows its own key");
    assert_eq!(row(&app, "layer.showLayers"), None);
    let layer = app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.setProps", json!({"layer": layer, "visible": false})).unwrap();
    assert_eq!(row(&app, "layer.hideLayers"), None, "a hidden layer: the entry is Show Layers");
    let shown = row(&app, "layer.showLayers").expect("the entry runs Show Layers");
    assert!(shown.is_some(), "Show Layers shows a key");
    assert_eq!(shown, shortcut_label(&app, "layer.hideLayers"), "the visibility key");
}
