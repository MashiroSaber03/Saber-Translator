//! #17357: with several layers selected, a group among them, the row menu is the reference's menu for the selection:
//! Ungroup, Lock, Hide, Collapse All Groups and the rest in its order, without the single-layer entries. Two groups
//! and a group with a pixel layer give the same menu; a selection without a group keeps the layer menu.

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::{LayerRowKey, LayerTree};
use craft::ui::contract::Entry;
use craft::ui::menu::MenuRow;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::painted_layer;
use crate::panels::layers_tree::{COLLAPSE_ALL, LAYER_CLEANUP, PhotoLayers, RENAME, row_menu, row_menu_rows};

const SEP: &str = "―";

/// The menu of a selection with a group: label, the value it runs; `None` is a separator.
const SELECTION: &[Option<(&str, &str)>] = &[
    Some(("Layer Cleanup", LAYER_CLEANUP)),
    None,
    Some(("New Layer…", "layer.new.layer")),
    Some(("New Group…", "layer.new.group")),
    Some(("Duplicate Layers…", "layer.duplicate")),
    Some(("Delete Layers", "layer.delete")),
    Some(("Ungroup Layers", "layer.ungroupLayers")),
    None,
    Some(("Quick Export as PNG", "layer.quickExportAsPng")),
    Some(("Export As…", "layer.exportAs")),
    None,
    Some(("Merge Layers", "layer.mergeLayers")),
    Some(("Merge Visible", "layer.mergeVisible")),
    Some(("Flatten Image", "layer.flattenImage")),
    None,
    Some(("Link Layers", "layer.linkLayers")),
    Some(("Lock Layers…", "layer.lockLayers")),
    Some(("Rename Layer…", RENAME)),
    Some(("Hide Layers", "layer.hideLayers")),
    None,
    Some(("New Group from Layers…", "layer.new.groupFromLayers")),
    Some(("Collapse All Groups", COLLAPSE_ALL)),
    Some(("Frame from Layers…", "layer.new.frameFromLayers")),
    None,
    Some(("New Artboard", "layer.new.artboard")),
    Some(("Artboard from Layers…", "layer.new.artboardFromLayers")),
    None,
    Some(("Convert to Smart Object", "layer.smartObjects.convertToSmartObject")),
    Some(("Update All Modified Content", "layer.smartObjects.updateAllModifiedContent")),
];

/// The commands the reference shows a shortcut beside in this menu.
const WITH_SHORTCUT: &[&str] = &[
    "layer.new.layer",
    "layer.ungroupLayers",
    "layer.quickExportAsPng",
    "layer.exportAs",
    "layer.mergeLayers",
    "layer.mergeVisible",
    "layer.lockLayers",
    "layer.hideLayers",
];

struct Doc {
    app: Box<PhotocraftApp>,
    first: LayerId,
    second: LayerId,
    pixel: LayerId,
    other: LayerId,
}

fn active(app: &PhotocraftApp) -> LayerId {
    app.session.active().unwrap().active_layer.unwrap()
}

/// Two top-level groups, each holding a painted layer, and two pixel layers above them.
fn setup() -> Doc {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 120, "height": 80, "background": "white"})).unwrap();
    painted_layer(&mut app, "A");
    app.run("layer.groupLayers", json!({"name": "G1"})).unwrap();
    let first = active(&app);
    // Group Layers opens a one-layer group; close each so the next layers land at the root.
    app.run("layer.setExpanded", json!({"layer": first.0, "expanded": false})).unwrap();
    painted_layer(&mut app, "B");
    app.run("layer.groupLayers", json!({"name": "G2"})).unwrap();
    let second = active(&app);
    app.run("layer.setExpanded", json!({"layer": second.0, "expanded": false})).unwrap();
    let pixel = painted_layer(&mut app, "Pix");
    let other = painted_layer(&mut app, "Other");
    Doc { app, first, second, pixel, other }
}

fn select_all_of(app: &mut PhotocraftApp, ids: &[LayerId]) {
    app.run("layer.select", json!({"layers": ids.iter().map(|id| id.0).collect::<Vec<_>>()})).unwrap();
}

/// The menu a right-click on the selected row `on` opens: the multi-selection is kept.
fn target(on: LayerId) -> MenuTarget<LayerId> {
    let mut target = MenuTarget::new(Some(LayerRowKey::Layer(on)));
    target.on_selection = true;
    target
}

fn menu_of(app: &mut PhotocraftApp, selected: &[LayerId], on: LayerId) -> Vec<Entry<String>> {
    select_all_of(app, selected);
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu(app, &tree, &target(on))
}

fn pins(menu: &[Entry<String>]) -> Vec<String> {
    menu.iter()
        .map(|e| if e.is_separator() { SEP.to_string() } else { format!("{} = {}", e.label().as_str(), e.value().cloned().unwrap_or_default()) })
        .collect()
}

fn plan() -> Vec<String> {
    SELECTION.iter().map(|e| e.map_or_else(|| SEP.to_string(), |(label, value)| format!("{label} = {value}"))).collect()
}

/// Two groups, or a group and a pixel layer, right-clicked on either selected row: the same menu, the reference's
/// entries in its order, Ungroup Layers listed also with the pixel layer in the selection.
#[test]
fn a_selection_with_a_group_opens_the_selection_menu() {
    let Doc { mut app, first, second, pixel, .. } = setup();
    for (case, selected, on) in [
        ("two groups, on the first", vec![first, second], first),
        ("two groups, on the second", vec![first, second], second),
        ("a group and a pixel layer, on the group", vec![first, pixel], first),
        ("a group and a pixel layer, on the pixel layer", vec![first, pixel], pixel),
    ] {
        assert_eq!(pins(&menu_of(&mut app, &selected, on)), plan(), "{case}");
    }
}

/// The reference's shortcuts stand beside their entries; the other entries show none.
#[test]
fn the_selection_menu_shows_the_commands_shortcuts() {
    let Doc { mut app, first, pixel, .. } = setup();
    select_all_of(&mut app, &[first, pixel]);
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(&app, st, &Default::default(), false, None);
    for row in row_menu_rows(&app, &tree, &target(pixel)) {
        let (entry, key) = match &row {
            MenuRow::Shortcut(entry, key) => (entry, Some(key.as_str().to_string())),
            MenuRow::Entry(entry) => (entry, None),
            _ => continue,
        };
        let Some(value) = entry.value() else { continue };
        if WITH_SHORTCUT.contains(&value.as_str()) {
            assert!(key.is_some(), "{value} shows its shortcut");
            assert_eq!(key, crate::shortcuts::shortcut_label(&app, value), "{value} shows the key its command answers to");
        } else {
            assert_eq!(key, None, "{value} shows no shortcut");
        }
    }
    assert_eq!(tree.label_color_menu_title(&target(pixel)).map(|t| t.as_str().to_string()).as_deref(), Some("Color"));
}

/// Two pixel layers: no group in the selection, so the layer menu stays, with its colour submenu's own title.
#[test]
fn a_selection_without_a_group_keeps_the_layer_menu() {
    let Doc { mut app, pixel, other, .. } = setup();
    let menu = menu_of(&mut app, &[pixel, other], pixel);
    let values: Vec<String> = menu.iter().filter_map(|e| e.value().cloned()).collect();
    assert!(!values.iter().any(|v| v == LAYER_CLEANUP || v == COLLAPSE_ALL), "{values:?}");
    assert!(values.iter().any(|v| v == "layer.rasterize.layer"), "Rasterize Layers stays");
    assert_eq!(menu.first().map(|e| e.label().as_str().to_string()).as_deref(), Some("Blending Options…"));
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(&app, st, &Default::default(), false, None);
    assert!(tree.label_color_menu_title(&target(pixel)).is_none());
}
