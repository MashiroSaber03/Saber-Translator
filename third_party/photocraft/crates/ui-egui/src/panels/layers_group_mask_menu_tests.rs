//! #17360: a group cannot apply a layer mask, so Apply Layer Mask is greyed on its mask
//! thumbnail's menu; pixel layers keep it live and adjustment layers keep it greyed.

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::{LayerPart, LayerRowKey};
use craft::ui::contract::Entry;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::{PhotoLayers, row_menu};

const APPLY: &str = "layer.layerMask.apply";

/// The menu a right-click on `id`'s layer mask thumbnail builds for the panel.
fn mask_menu(app: &PhotocraftApp, id: LayerId) -> Vec<Entry<String>> {
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    let mut target = MenuTarget::new(Some(LayerRowKey::Layer(id)));
    target.part = Some(LayerPart::LayerMask);
    row_menu(app, &tree, &target)
}

fn enabled_of(menu: &[Entry<String>], value: &str) -> bool {
    menu.iter().find(|e| e.value().is_some_and(|v| v == value)).is_some_and(|e| e.is_enabled())
}

/// A 60 x 40 document with a pixel layer, a group and an adjustment layer, each with a layer mask.
fn masked_layers() -> (Box<PhotocraftApp>, LayerId, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 60, "height": 40, "background": "white"})).unwrap();
    let created = |app: &mut PhotocraftApp| app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.new.layer", json!({"name": "Pix"})).unwrap();
    let pixel = created(&mut app);
    app.run("layer.new.group", json!({"name": "G"})).unwrap();
    let group = created(&mut app);
    app.run("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    let adjust = created(&mut app);
    for id in [pixel, group, adjust] {
        app.run("layer.layerMask.revealAll", json!({"layer": id.0})).unwrap();
    }
    (app, pixel, group, adjust)
}

/// A group's mask menu keeps every entry but greys Apply Layer Mask, as the reference does:
/// Disable and Delete stay live, and the selection rows follow `select.selectAndMask`.
#[test]
fn a_group_mask_menu_greys_apply_layer_mask() {
    let (mut app, _pixel, group, _adjust) = masked_layers();
    app.run("layer.select", json!({"layer": group.0, "mode": "replace"})).unwrap();
    let menu = mask_menu(&app, group);
    assert!(!enabled_of(&menu, APPLY), "a group cannot apply its layer mask: {menu:?}");
    assert!(enabled_of(&menu, "layer.layerMask.delete"), "Delete Layer Mask stays live");
    assert!(enabled_of(&menu, "layer.layerMask.enabled"), "Disable Layer Mask stays live");
    let label = |value: &str| menu.iter().find(|e| e.value().is_some_and(|v| v == value)).map(|e| e.label().as_str().to_string()).expect("entry shown");
    assert_eq!(label(APPLY), "Apply Layer Mask");
}

/// A pixel layer with a layer mask keeps Apply Layer Mask enabled.
#[test]
fn a_pixel_layer_mask_menu_keeps_apply_layer_mask_live() {
    let (mut app, pixel, _group, _adjust) = masked_layers();
    app.run("layer.select", json!({"layer": pixel.0, "mode": "replace"})).unwrap();
    let menu = mask_menu(&app, pixel);
    assert!(enabled_of(&menu, APPLY), "a pixel layer can apply its layer mask: {menu:?}");
}

/// An adjustment layer's mask menu keeps Apply Layer Mask greyed, as it is today.
#[test]
fn an_adjustment_layer_mask_menu_keeps_apply_layer_mask_greyed() {
    let (mut app, _pixel, _group, adjust) = masked_layers();
    app.run("layer.select", json!({"layer": adjust.0, "mode": "replace"})).unwrap();
    let menu = mask_menu(&app, adjust);
    assert!(!enabled_of(&menu, APPLY), "an adjustment layer does not apply its layer mask: {menu:?}");
}

/// A right-click on a group's mask thumbnail while a pixel layer is active still greys Apply:
/// the entry follows the clicked row, not whichever layer happens to be active.
#[test]
fn a_group_mask_menu_greys_apply_even_with_another_layer_active() {
    let (mut app, pixel, group, _adjust) = masked_layers();
    app.run("layer.select", json!({"layer": pixel.0, "mode": "replace"})).unwrap();
    let menu = mask_menu(&app, group);
    assert!(!enabled_of(&menu, APPLY), "the group row cannot apply a mask: {menu:?}");
}
