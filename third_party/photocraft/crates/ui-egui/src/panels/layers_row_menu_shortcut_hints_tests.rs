//! #18478: the right-click menu on a layer row shows each entry's key, read from the current keymap, as the Layer menu
//! does. Entries whose label follows the layer (Merge Down, Merge Clipping Mask, Release Clipping Mask) show the key
//! that runs them; entries without a key show none.

use std::collections::HashMap;

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::LayerRowKey;
use craft::ui::menu::MenuRow;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::{PhotoLayers, row_menu_rows};
use crate::shortcuts::shortcut_label;

fn active(app: &PhotocraftApp) -> LayerId {
    app.session.active().unwrap().active_layer.unwrap()
}

/// A document with a white Background, the pixel layer "Base" and the pixel layer "Top" above it, "Top" active.
fn setup() -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Base"})).unwrap();
    let base = active(&app);
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    let top = active(&app);
    (app, base, top)
}

/// The row menu a right-click on `id`'s name opens, with `id` selected as the right-click leaves it: each entry's value
/// and the key shown beside it.
fn keys_of(app: &mut PhotocraftApp, id: LayerId) -> HashMap<String, Option<String>> {
    app.run("layer.select", json!({"layer": id.0, "mode": "replace"})).unwrap();
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu_rows(app, &tree, &MenuTarget::new(Some(LayerRowKey::Layer(id))))
        .into_iter()
        .filter_map(|row| match row {
            MenuRow::Shortcut(entry, key) => Some((entry.value()?.clone(), Some(key.as_str().to_string()))),
            MenuRow::Entry(entry) => Some((entry.value()?.clone(), None)),
            _ => None,
        })
        .collect()
}

fn key(menu: &HashMap<String, Option<String>>, id: &str) -> Option<String> {
    menu.get(id).unwrap_or_else(|| panic!("{id} is in the menu: {menu:?}")).clone()
}

/// A pixel layer's menu shows the keys of the entries whose commands have one, as the Layer menu reads them.
#[test]
fn a_layer_rows_entries_show_their_commands_keys() {
    let (mut app, _, top) = setup();
    let menu = keys_of(&mut app, top);
    for id in ["layer.quickExportAsPng", "layer.exportAs", "layer.createClippingMask", "layer.mergeVisible"] {
        let shown = key(&menu, id);
        assert!(shown.is_some(), "{id} shows a key");
        assert_eq!(shown, shortcut_label(&app, id), "{id} shows the key its command answers to");
    }
    // Merge Down has no key of its own: it shows Merge Layers' key, which merges a single layer down.
    assert!(key(&menu, "layer.mergeDown").is_some(), "Merge Down shows a key");
    assert_eq!(key(&menu, "layer.mergeDown"), shortcut_label(&app, "layer.mergeLayers"), "Merge Down shows the merge key");
    // An entry whose command has no key stays bare (the menu leaves out what cannot run, so pick a live one, #18482).
    let (bare, shown) = menu
        .iter()
        .find(|(id, _)| {
            !id.starts_with("layersPanel:")
                && !matches!(id.as_str(), "layer.mergeDown" | "layer.mergeGroup" | "layer.releaseClippingMask")
                && shortcut_label(&app, id).is_none()
        })
        .expect("the menu has an entry without a key");
    assert_eq!(*shown, None, "{bare} shows no key");
}

/// A rebound key shows the new key, also on an entry that shows another command's key.
#[test]
fn a_rebound_key_shows_the_new_key() {
    let (mut app, _, top) = setup();
    let before = keys_of(&mut app, top);
    app.session.prefs.edit(|p| {
        p.shortcuts.insert("layer.mergeLayers".into(), "Cmd+Alt+F9".into());
        p.shortcuts.insert("layer.exportAs".into(), "Cmd+Alt+F8".into());
    });
    let after = keys_of(&mut app, top);
    for id in ["layer.mergeDown", "layer.exportAs"] {
        assert_ne!(key(&before, id), key(&after, id), "{id}: the key changed");
    }
    assert_eq!(key(&after, "layer.mergeDown"), shortcut_label(&app, "layer.mergeLayers"));
    assert_eq!(key(&after, "layer.exportAs"), shortcut_label(&app, "layer.exportAs"));
}

/// On a clipped layer Release Clipping Mask shows Create Clipping Mask's key, which releases it; on the base of the
/// clipping group Merge Clipping Mask shows the merge key.
#[test]
fn clipping_entries_show_the_key_that_runs_them() {
    let (mut app, base, top) = setup();
    app.run("layer.createClippingMask", json!({})).unwrap();
    let clipped = keys_of(&mut app, top);
    assert!(key(&clipped, "layer.releaseClippingMask").is_some(), "Release Clipping Mask shows a key");
    assert_eq!(key(&clipped, "layer.releaseClippingMask"), shortcut_label(&app, "layer.createClippingMask"));
    let base_menu = keys_of(&mut app, base);
    assert!(key(&base_menu, "layer.mergeLayers").is_some(), "Merge Clipping Mask shows a key");
    assert_eq!(key(&base_menu, "layer.mergeLayers"), shortcut_label(&app, "layer.mergeLayers"));
}
