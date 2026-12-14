//! #17355: right-click on a plain group's name opens the group menu: the reference's entries in its order, with
//! group wording, its shortcuts and the Color submenu; every entry runs its Layer menu namesake. Other rows keep the
//! layer menu.

use craft::layers::ui::panel::{LayersEvent, MenuTarget};
use craft::layers::ui::tree::{LayerRowKey, LayerTree};
use craft::ui::contract::Entry;
use craft::ui::menu::MenuRow;
use photocraft_doc::{Layer, LayerId};
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::painted_layer;
use crate::panels::layers_events::apply_layers_events;
use crate::panels::layers_tree::{COLLAPSE_ALL, LAYER_CLEANUP, PhotoLayers, RENAME, row_menu, row_menu_rows};

const SEP: &str = "―";

/// The plain group's menu: label, the value it runs; `None` is a separator.
const PLAIN_GROUP: &[Option<(&str, &str)>] = &[
    Some(("Layer Cleanup", LAYER_CLEANUP)),
    None,
    Some(("New Layer…", "layer.new.layer")),
    Some(("New Group…", "layer.new.group")),
    Some(("Duplicate Group…", "layer.duplicate")),
    Some(("Delete Group", "layer.delete")),
    Some(("Ungroup Layers", "layer.ungroupLayers")),
    None,
    Some(("Quick Export as PNG", "layer.quickExportAsPng")),
    Some(("Export As…", "layer.exportAs")),
    None,
    Some(("Merge Group", "layer.mergeGroup")),
    Some(("Merge Visible", "layer.mergeVisible")),
    Some(("Flatten Image", "layer.flattenImage")),
    None,
    Some(("Lock Group", "layer.lockLayers")),
    Some(("Rename Group…", RENAME)),
    Some(("Hide Group", "layer.hideLayers")),
    None,
    Some(("Blending Options…", "layer.layerStyle.blendingOptions")),
    None,
    Some(("New Group from Layers…", "layer.new.groupFromLayers")),
    Some(("Collapse All Groups", COLLAPSE_ALL)),
    None,
    Some(("New Artboard", "layer.new.artboard")),
    Some(("Artboard from Group", "layer.new.artboardFromGroup")),
    Some(("Artboard from Layers…", "layer.new.artboardFromLayers")),
    None,
    Some(("Convert to Smart Object", "layer.smartObjects.convertToSmartObject")),
    Some(("Update All Modified Content", "layer.smartObjects.updateAllModifiedContent")),
    None,
    Some(("Copy CSS", "layer.copyCSS")),
];

/// The commands the reference shows a shortcut beside in the group menu.
const WITH_SHORTCUT: &[&str] = &[
    "layer.new.layer",
    "layer.ungroupLayers",
    "layer.quickExportAsPng",
    "layer.exportAs",
    "layer.mergeGroup",
    "layer.mergeVisible",
    "layer.lockLayers",
    "layer.hideLayers",
];

struct Doc {
    app: Box<PhotocraftApp>,
    /// A top-level group "G" holding the pixel layer "Inner".
    group: LayerId,
    /// A group "Holder" holding the group "Nested", which holds a pixel layer.
    holder: LayerId,
    nested: LayerId,
    pixel: LayerId,
    typed: LayerId,
    shape: LayerId,
}

fn active(app: &PhotocraftApp) -> LayerId {
    app.session.active().unwrap().active_layer.unwrap()
}

fn select(app: &mut PhotocraftApp, id: LayerId) {
    app.run("layer.select", json!({"layer": id.0, "mode": "replace"})).unwrap();
}

fn setup() -> Doc {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 120, "height": 80, "background": "white"})).unwrap();
    painted_layer(&mut app, "Deep");
    app.run("layer.groupLayers", json!({"name": "Nested"})).unwrap();
    let nested = active(&app);
    // Group Layers opens a one-layer group; the fixture starts from closed groups.
    app.run("layer.setExpanded", json!({"layer": nested.0, "expanded": false})).unwrap();
    app.run("layer.groupLayers", json!({"name": "Holder"})).unwrap();
    let holder = active(&app);
    app.run("layer.setExpanded", json!({"layer": holder.0, "expanded": false})).unwrap();
    painted_layer(&mut app, "Inner");
    app.run("layer.groupLayers", json!({"name": "G"})).unwrap();
    let group = active(&app);
    app.run("layer.setExpanded", json!({"layer": group.0, "expanded": false})).unwrap();
    let pixel = painted_layer(&mut app, "Pix");
    app.run("type.create", json!({"x": 6, "y": 60, "text": "Hi", "size": 10})).unwrap();
    let typed = active(&app);
    app.run("shape.create", json!({"kind": "rect", "rect": [60, 10, 20, 10], "fill": "#00ff00"})).unwrap();
    let shape = active(&app);
    Doc { app, group, holder, nested, pixel, typed, shape }
}

fn target(id: LayerId) -> MenuTarget<LayerId> {
    MenuTarget::new(Some(LayerRowKey::Layer(id)))
}

/// The row menu a right-click on `id`'s name opens, with `id` the selected layer as the right-click leaves it.
fn menu_of(app: &mut PhotocraftApp, id: LayerId) -> Vec<Entry<String>> {
    select(app, id);
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu(app, &tree, &target(id))
}

/// One pin per entry: the separator, else the label and the value it runs.
fn pins(menu: &[Entry<String>]) -> Vec<String> {
    menu.iter()
        .map(|e| if e.is_separator() { SEP.to_string() } else { format!("{} = {}", e.label().as_str(), e.value().cloned().unwrap_or_default()) })
        .collect()
}

fn plan(entries: &[Option<(&str, &str)>]) -> Vec<String> {
    entries.iter().map(|e| e.map_or_else(|| SEP.to_string(), |(label, value)| format!("{label} = {value}"))).collect()
}

fn values(menu: &[Entry<String>]) -> Vec<String> {
    menu.iter().filter_map(|e| e.value().cloned()).collect()
}

fn layer(app: &PhotocraftApp, id: LayerId) -> Option<Layer> {
    app.session.active().unwrap().doc.layer(id).cloned()
}

/// With one group selected, its name opens the reference's group menu: entries, order, separators and wording;
/// Layer Cleanup greyed. A nested group and a group that holds a group open the same menu.
#[test]
fn a_groups_name_opens_the_group_menu_in_the_reference_order() {
    let Doc { mut app, group, holder, nested, .. } = setup();
    for (case, id) in [("a plain group", group), ("a group holding a group", holder), ("a nested group", nested)] {
        let menu = menu_of(&mut app, id);
        assert_eq!(pins(&menu), plan(PLAIN_GROUP), "{case}");
        assert!(!menu.iter().find(|e| e.value().is_some_and(|v| v == LAYER_CLEANUP)).unwrap().is_enabled(), "{case}: Layer Cleanup is greyed");
    }
}

/// The reference's shortcuts stand beside their entries: each is the key its command answers to (Merge Group shows
/// Merge Layers' key, which merges the selected group); the other entries show none.
#[test]
fn the_group_menu_shows_the_commands_shortcuts() {
    let Doc { mut app, group, .. } = setup();
    select(&mut app, group);
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(&app, st, &Default::default(), false, None);
    for row in row_menu_rows(&app, &tree, &target(group)) {
        let (entry, key) = match &row {
            MenuRow::Shortcut(entry, key) => (entry, Some(key.as_str().to_string())),
            MenuRow::Entry(entry) => (entry, None),
            _ => continue,
        };
        let Some(value) = entry.value() else { continue };
        let source = if value == "layer.mergeGroup" { "layer.mergeLayers" } else { value.as_str() };
        if WITH_SHORTCUT.contains(&value.as_str()) {
            assert!(key.is_some(), "{value} shows its shortcut");
            assert_eq!(key, crate::shortcuts::shortcut_label(&app, source), "{value} shows the key its command answers to");
        } else {
            assert_eq!(key, None, "{value} shows no shortcut");
        }
    }
}

/// The layer menu's entries the reference leaves out of a group's menu are not there.
#[test]
fn layer_only_entries_are_not_in_a_groups_menu() {
    let Doc { mut app, group, .. } = setup();
    let got = values(&menu_of(&mut app, group));
    for gone in [
        "layer.rasterize.layer",
        "layer.layerMask.revealAll",
        "layer.createClippingMask",
        "layer.linkLayers",
        "layer.selectLinkedLayers",
        "layer.layerStyle.pasteLayerStyle",
        "layer.new.frameFromLayers",
        "layer.mergeDown",
    ] {
        assert!(!got.iter().any(|v| v == gone), "{gone} is not in the group menu: {got:?}");
    }
}

/// The colour submenu at the end of the group menu reads Color; a pixel layer's keeps Label Color.
#[test]
fn the_group_menus_colour_submenu_reads_color() {
    let Doc { mut app, group, pixel, .. } = setup();
    for (id, want) in [(group, Some("Color")), (pixel, None)] {
        select(&mut app, id);
        let st = app.session.active().unwrap();
        let tree = PhotoLayers::new(&app, st, &Default::default(), false, None);
        assert!(tree.label_colors_in_menu(&target(id)));
        assert_eq!(tree.label_color_menu_title(&target(id)).map(|t| t.as_str().to_string()).as_deref(), want);
    }
}

fn pick(app: &mut PhotocraftApp, id: LayerId, value: &str) {
    select(app, id);
    let ctx = egui::Context::default();
    apply_layers_events(app, &ctx, vec![LayersEvent::menu(target(id), value.to_string())]);
}

/// The panel's own entries and the new ones run what their namesakes run: Collapse All Groups closes every group,
/// Hide Group hides the group, Ungroup Layers ungroups it, Lock Group locks it.
#[test]
fn the_group_menus_entries_run_their_namesakes() {
    let Doc { mut app, group, holder, nested, .. } = setup();
    for id in [group, holder, nested] {
        app.run("layer.setExpanded", json!({"layer": id.0, "expanded": true})).unwrap();
    }
    pick(&mut app, group, COLLAPSE_ALL);
    for id in [group, holder, nested] {
        let expanded = layer(&app, id).and_then(|l| if let photocraft_doc::LayerContent::Group(g) = l.content { Some(g.expanded) } else { None });
        assert_eq!(expanded, Some(false), "Collapse All Groups closes {id:?}");
    }

    pick(&mut app, group, "layer.hideLayers");
    assert!(!layer(&app, group).unwrap().visible, "Hide Group hides the group");

    pick(&mut app, holder, "layer.lockLayers");
    assert!(layer(&app, holder).unwrap().locks.any(), "Lock Group locks the group");

    pick(&mut app, nested, "layer.ungroupLayers");
    assert!(layer(&app, nested).is_none(), "Ungroup Layers removes the group");
}

/// Pixel, type and shape rows and an artboard keep the layer menu.
#[test]
fn other_rows_keep_the_layer_menu() {
    let Doc { mut app, group, pixel, typed, shape, .. } = setup();
    let mut rows = vec![("pixel", pixel), ("type", typed), ("shape", shape)];
    app.run("layer.new.artboardFromGroup", json!({"layer": group.0})).unwrap();
    rows.push(("artboard", group));
    for (case, id) in rows {
        let menu = menu_of(&mut app, id);
        let got = values(&menu);
        // Layer Cleanup marks the group menus; Collapse All Groups is in the layer menu too (#18483).
        assert!(!got.iter().any(|v| v == LAYER_CLEANUP), "{case}: {got:?}");
        assert_eq!(menu.first().map(|e| e.label().as_str().to_string()).as_deref(), Some("Blending Options…"), "{case} leads with Blending Options…");
        assert!(menu.iter().any(|e| e.label().as_str() == "Rename Layer…"), "{case} keeps Rename Layer…");
        let st = app.session.active().unwrap();
        let tree = PhotoLayers::new(&app, st, &Default::default(), false, None);
        assert!(tree.label_color_menu_title(&target(id)).is_none(), "{case} keeps Label Color");
    }
}
