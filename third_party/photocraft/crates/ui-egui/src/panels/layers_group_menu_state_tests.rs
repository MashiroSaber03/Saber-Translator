//! #17356: the group menu leaves out what does not apply to the group's state instead of greying it: an empty,
//! locked, hidden, masked or styled group gets the plain-group menu with the measured entries removed or added.
//! States the reference was not measured in (a vector mask, a clipped group) keep the plain-group menu.

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::LayerRowKey;
use craft::ui::contract::Entry;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::{PhotoLayers, row_menu};

const SEP: &str = "―";

/// The plain group's menu by value, `SEP` between the blocks.
const PLAIN: &[&str] = &[
    "layersPanel:layerCleanup",
    SEP,
    "layer.new.layer",
    "layer.new.group",
    "layer.duplicate",
    "layer.delete",
    "layer.ungroupLayers",
    SEP,
    "layer.quickExportAsPng",
    "layer.exportAs",
    SEP,
    "layer.mergeGroup",
    "layer.mergeVisible",
    "layer.flattenImage",
    SEP,
    "layer.lockLayers",
    "layersPanel:rename",
    "layer.hideLayers",
    SEP,
    "layer.layerStyle.blendingOptions",
    SEP,
    "layer.new.groupFromLayers",
    "layersPanel:collapseAll",
    SEP,
    "layer.new.artboard",
    "layer.new.artboardFromGroup",
    "layer.new.artboardFromLayers",
    SEP,
    "layer.smartObjects.convertToSmartObject",
    "layer.smartObjects.updateAllModifiedContent",
    SEP,
    "layer.copyCSS",
];

fn active(app: &PhotocraftApp) -> LayerId {
    app.session.active().unwrap().active_layer.unwrap()
}

fn select(app: &mut PhotocraftApp, id: LayerId) {
    app.run("layer.select", json!({"layer": id.0, "mode": "replace"})).unwrap();
}

/// A document with a pixel layer below, and a group "G" holding a painted pixel layer, the group active.
fn with_group() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 120, "height": 80, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Below"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Inner"})).unwrap();
    app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 12})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.run("layer.groupLayers", json!({"name": "G"})).unwrap();
    let group = active(&app);
    // Group Layers opens a one-layer group; the fixture starts from a closed one.
    app.run("layer.setExpanded", json!({"layer": group.0, "expanded": false})).unwrap();
    (app, group)
}

fn menu_of(app: &mut PhotocraftApp, id: LayerId) -> Vec<Entry<String>> {
    select(app, id);
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu(app, &tree, &MenuTarget::new(Some(LayerRowKey::Layer(id))))
}

fn values(menu: &[Entry<String>]) -> Vec<String> {
    menu.iter().map(|e| if e.is_separator() { SEP.to_string() } else { e.value().cloned().unwrap_or_default() }).collect()
}

fn label_of(menu: &[Entry<String>], value: &str) -> Option<String> {
    menu.iter().find(|e| e.value().is_some_and(|v| v == value)).map(|e| e.label().as_str().to_string())
}

/// The plain menu without `gone`, with `added` inserted after `after`, and without the separators of emptied
/// blocks.
fn plain_with(gone: &[&str], after: &str, added: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for value in PLAIN {
        if gone.contains(value) {
            continue;
        }
        if *value == SEP && v.last().is_some_and(|l| l == SEP) {
            continue;
        }
        v.push((*value).to_string());
        if *value == after {
            v.extend(added.iter().map(|a| (*a).to_string()));
        }
    }
    if v.last().is_some_and(|l| l == SEP) {
        v.pop();
    }
    v
}

#[test]
fn a_plain_group_gets_the_plain_menu() {
    let (mut app, group) = with_group();
    assert_eq!(values(&menu_of(&mut app, group)), plain_with(&[], "", &[]));
}

/// An empty group: no export block, no Merge Group, no Lock Group and no Copy CSS.
#[test]
fn an_empty_group_leaves_out_exports_merge_lock_and_css() {
    let (mut app, _) = with_group();
    app.run("layer.new.group", json!({"name": "Empty"})).unwrap();
    let empty = active(&app);
    assert!(app.session.active().unwrap().doc.layer(empty).and_then(|l| l.children()).is_some_and(<[_]>::is_empty));
    let want = plain_with(&["layer.quickExportAsPng", "layer.exportAs", "layer.mergeGroup", "layer.lockLayers", "layer.copyCSS"], "", &[]);
    assert_eq!(values(&menu_of(&mut app, empty)), want);
}

/// A locked group (Lock All): no Delete Group, no Blending Options… block and no Convert to Smart Object; Lock
/// Group, Ungroup Layers, Merge Group and Rename Group… stay.
#[test]
fn a_locked_group_leaves_out_delete_blending_and_convert() {
    let (mut app, group) = with_group();
    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    assert!(app.session.active().unwrap().doc.layer(group).unwrap().locks.all);
    let want = plain_with(&["layer.delete", "layer.layerStyle.blendingOptions", "layer.smartObjects.convertToSmartObject"], "", &[]);
    assert_eq!(values(&menu_of(&mut app, group)), want);
}

/// A hidden group: no Merge Group, no Merge Visible, no Copy CSS; its visibility entry reads Show Group and shows it.
#[test]
fn a_hidden_group_offers_show_group_and_no_merges() {
    let (mut app, group) = with_group();
    let visible = menu_of(&mut app, group);
    assert_eq!(label_of(&visible, "layer.hideLayers").as_deref(), Some("Hide Group"));
    app.run("layer.hideLayers", json!({"layer": group.0})).unwrap();
    let menu = menu_of(&mut app, group);
    let want = plain_with(&["layer.mergeGroup", "layer.mergeVisible", "layer.copyCSS"], "", &[]);
    assert_eq!(values(&menu), want);
    assert_eq!(label_of(&menu, "layer.hideLayers").as_deref(), Some("Show Group"));
    let ctx = egui::Context::default();
    crate::panels::layers_events::apply_layers_events(
        &mut app,
        &ctx,
        vec![craft::layers::ui::panel::LayersEvent::menu(MenuTarget::new(Some(LayerRowKey::Layer(group))), "layer.hideLayers".to_string())],
    );
    assert!(app.session.active().unwrap().doc.layer(group).unwrap().visible, "Show Group shows the group");
}

/// A group with a layer mask adds a Disable Layer Mask block after Update All Modified Content.
#[test]
fn a_masked_group_adds_disable_layer_mask() {
    let (mut app, group) = with_group();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    let menu = menu_of(&mut app, group);
    assert_eq!(values(&menu), plain_with(&[], "layer.smartObjects.updateAllModifiedContent", &[SEP, "layer.layerMask.enabled"]));
    assert_eq!(label_of(&menu, "layer.layerMask.enabled").as_deref(), Some("Disable Layer Mask"));
}

/// A group with effects adds a Copy Layer Style · Clear Layer Style block at the same place.
#[test]
fn a_styled_group_adds_copy_and_clear_layer_style() {
    let (mut app, group) = with_group();
    app.run("layer.layerStyle.stroke", json!({"size": 3})).unwrap();
    assert!(!app.session.active().unwrap().doc.layer(group).unwrap().effects.items.is_empty());
    let want = plain_with(&[], "layer.smartObjects.updateAllModifiedContent", &[SEP, "layer.layerStyle.copyLayerStyle", "layer.layerStyle.clear"]);
    assert_eq!(values(&menu_of(&mut app, group)), want);
}

/// A group with a vector mask and a clipped group were not measured: they keep the plain-group menu.
#[test]
fn unmeasured_states_keep_the_plain_menu() {
    let (mut app, group) = with_group();
    app.run("layer.vectorMask.revealAll", json!({})).unwrap();
    assert!(app.session.active().unwrap().doc.layer(group).unwrap().vector_mask.is_some());
    assert_eq!(values(&menu_of(&mut app, group)), plain_with(&[], "", &[]), "a vector mask");

    let (mut app, group) = with_group();
    app.run("layer.createClippingMask", json!({})).unwrap();
    assert!(app.session.active().unwrap().doc.layer(group).unwrap().clipped);
    assert_eq!(values(&menu_of(&mut app, group)), plain_with(&[], "", &[]), "a clipped group");
}
