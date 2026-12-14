//! The layer row menu groups Merge Layers / Merge Visible / Flatten Image right after the export block
//! (#17254); on a single pixel row Lock Layers…, Rename Layer… and Hide Layers follow it as one block, as
//! in the group menu (#18483).

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::LayerRowKey;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::{PhotoLayers, RENAME, row_menu};

/// The menu's sections as value lists, split at separators, for a menu on the active layer.
fn sections(app: &PhotocraftApp) -> Vec<Vec<String>> {
    let st = app.session.active().unwrap();
    let id = st.active_layer.unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    let mut out = vec![Vec::new()];
    for e in row_menu(app, &tree, &MenuTarget::new(Some(LayerRowKey::Layer(id)))) {
        match e.value() {
            Some(v) => out.last_mut().unwrap().push(v.clone()),
            None => out.push(Vec::new()),
        }
    }
    out
}

fn section_with<'a>(sections: &'a [Vec<String>], id: &str) -> &'a [String] {
    sections.iter().find(|s| s.iter().any(|v| v == id)).unwrap_or_else(|| panic!("{id} is in the menu"))
}

#[test]
fn merge_block_follows_export_and_the_lock_rename_hide_block_follows_it() {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    let s = sections(&app);
    let export = s.iter().position(|x| x.iter().any(|v| v == "layer.exportAs")).unwrap();
    let merge = s.iter().position(|x| x.iter().any(|v| v == "layer.mergeVisible")).unwrap();
    assert_eq!(merge, export + 1, "the merge block is the section below Quick Export: {s:?}");
    assert_eq!(section_with(&s, "layer.mergeVisible"), ["layer.mergeDown", "layer.mergeVisible", "layer.flattenImage"]);
    let rename = s.iter().position(|x| x.iter().any(|v| v == RENAME)).unwrap();
    assert_eq!(rename, merge + 1, "the Lock/Rename/Hide block is the section below the merge block: {s:?}");
    assert_eq!(section_with(&s, RENAME), ["layer.lockLayers", RENAME, "layer.hideLayers"]);
    assert_eq!(s.iter().flatten().filter(|v| *v == RENAME).count(), 1, "Rename Layer… is listed once: {s:?}");
    // A single row's menu leaves out what cannot run on it (#18482), so the style block of a layer without
    // effects is gone; the mask and clipping entries still come after both blocks.
    let clipping = s.iter().position(|x| x.iter().any(|v| v == "layer.createClippingMask")).unwrap();
    assert!(rename < clipping, "the merge and Lock/Rename/Hide blocks come before the clipping mask entries: {s:?}");
}
