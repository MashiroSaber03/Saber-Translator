//! #18482: single layer-name menus offer actions that apply to the clicked layer.

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::{LayerPart, LayerRowKey, LayerTree};
use craft::ui::contract::Entry;
use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

use super::{PhotoLayers, row_menu};
use crate::PhotocraftApp;

const BLENDING: &str = "layer.layerStyle.blendingOptions";
const SELECT_LINKED: &str = "layer.selectLinkedLayers";
const FLATTEN: &str = "layer.flattenImage";
const MERGE_VISIBLE: &str = "layer.mergeVisible";
const FRAME: &str = "layer.new.frameFromLayers";

fn fixture() -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    app.run("file.new", json!({"width": 32, "height": 24, "background": "white"})).unwrap();
    let background = active_layer(&app);
    app.run("layer.new.layer", json!({"name": "Red"})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    let pixel = active_layer(&app);
    (app, pixel, background)
}

fn active_layer(app: &PhotocraftApp) -> LayerId {
    app.session.active().unwrap().active_layer.unwrap()
}

fn target(layer: LayerId) -> MenuTarget<LayerId> {
    MenuTarget::new(Some(LayerRowKey::Layer(layer)))
}

fn menu(app: &PhotocraftApp, target: &MenuTarget<LayerId>) -> (Vec<Entry<String>>, bool) {
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    (row_menu(app, &tree, target), tree.label_colors_in_menu(target))
}

fn entry(menu: &[Entry<String>], id: &str) -> Option<bool> {
    menu.iter().find(|item| item.value().is_some_and(|value| value == id)).map(Entry::is_enabled)
}

fn assert_clean(rows: &[Entry<String>]) {
    // Commands that cannot run are left out; the panel's own entries (Collapse All Groups) and Mask All Objects keep
    // their measured greyed state (#18483).
    let off: Vec<_> = rows
        .iter()
        .filter_map(|row| row.value().filter(|_| !row.is_enabled()))
        .filter(|id| !id.starts_with("layersPanel:") && !crate::layer_menu_ui::listed_while_off(id))
        .collect();
    assert!(off.is_empty(), "unavailable actions are absent: {off:?}");
    assert!(rows.first().is_some_and(Entry::is_item) && rows.last().is_some_and(Entry::is_item), "no separator at the ends");
    assert!(!rows.windows(2).any(|pair| pair[0].is_separator() && pair[1].is_separator()), "no adjacent separators");
}

#[test]
fn a_plain_pixel_name_menu_leaves_out_unavailable_actions() {
    let (app, pixel, _) = fixture();
    let (rows, colors) = menu(&app, &target(pixel));
    for id in ["layer.rasterize.layer", "layer.linkLayers", SELECT_LINKED, "layer.layerStyle.pasteLayerStyle"] {
        assert_eq!(entry(&rows, id), None, "{id} is absent");
    }
    for id in [BLENDING, "layer.duplicate", "layer.mergeDown", MERGE_VISIBLE, FLATTEN, FRAME] {
        assert_eq!(entry(&rows, id), Some(true), "{id} still applies");
    }
    assert!(colors);
    assert_clean(&rows);
}

#[test]
fn a_locked_or_hidden_name_menu_drops_only_the_inapplicable_actions() {
    let (mut app, pixel, _) = fixture();
    app.run("layer.setProps", json!({"layer": pixel.0, "locks": {"all": true}})).unwrap();
    let (rows, _) = menu(&app, &target(pixel));
    for id in ["layer.delete", BLENDING, "layer.smartObjects.convertToSmartObject"] {
        assert_eq!(entry(&rows, id), None, "{id} is absent for a fully locked layer");
    }
    assert_eq!(entry(&rows, "layer.duplicate"), Some(true));
    assert_clean(&rows);

    app.run("layer.setProps", json!({"layer": pixel.0, "locks": {"all": false}, "visible": false})).unwrap();
    let (rows, _) = menu(&app, &target(pixel));
    assert_eq!(entry(&rows, MERGE_VISIBLE), None, "Merge Visible does not apply to the hidden row");
    assert_eq!(entry(&rows, FLATTEN), Some(true), "Flatten Image applies to the document");
    let main_menu = crate::menus::menu_rows(&app);
    assert!(main_menu.iter().any(|row| row.command.id == MERGE_VISIBLE && row.enabled), "the main menu still offers Merge Visible");
    assert_clean(&rows);
}

#[test]
fn a_background_name_menu_omits_layer_only_actions_and_label_color() {
    let (mut app, _, background) = fixture();
    app.run("layer.select", json!({"layer": background.0, "mode": "replace"})).unwrap();
    let (rows, colors) = menu(&app, &target(background));
    assert_eq!(rows.first().and_then(Entry::value).map(String::as_str), Some("layer.new.layerFromBackground"));
    assert_eq!(entry(&rows, "layer.new.layerFromBackground"), Some(true));
    for id in [BLENDING, "layer.mergeDown", "layer.layerMask.revealAll", "layer.createClippingMask", FRAME] {
        assert_eq!(entry(&rows, id), None, "{id} does not apply to the Background");
    }
    assert_eq!(entry(&rows, "layer.duplicate"), Some(true));
    assert!(!colors, "the Background name menu has no label color submenu");
    let main_menu = crate::menus::menu_rows(&app);
    assert!(main_menu.iter().any(|row| row.command.id == BLENDING && !row.enabled), "the main menu retains disabled Blending Options");
    assert_clean(&rows);

    let mut thumbnail = target(background);
    thumbnail.part = Some(LayerPart::Pixels);
    let (rows, colors) = menu(&app, &thumbnail);
    assert_eq!(entry(&rows, BLENDING), Some(false), "the thumbnail menu still greys inapplicable commands");
    assert!(colors, "the thumbnail menu retains its color submenu");
}

#[test]
fn an_artboard_name_menu_omits_frame_from_layers() {
    let (mut app, _, _) = fixture();
    app.run("layer.new.artboard", json!({"rect": [40, 0, 32, 24], "name": "Board"})).unwrap();
    let artboard = active_layer(&app);
    let (rows, _) = menu(&app, &target(artboard));
    assert_eq!(entry(&rows, FRAME), None, "an artboard cannot be grouped into a frame");
    assert_clean(&rows);
}

/// Group rows trim their own menu (#17356); a multi-selection's menu keeps greying what does not apply.
#[test]
fn a_multiselection_name_menu_keeps_its_disabled_actions() {
    let (mut app, pixel, _) = fixture();
    app.run("layer.new.layer", json!({"name": "Second"})).unwrap();
    app.run("layer.select", json!({"layer": pixel.0, "mode": "add"})).unwrap();
    let mut several = target(pixel);
    several.on_selection = true;
    let (rows, _) = menu(&app, &several);
    assert_eq!(entry(&rows, BLENDING), Some(false), "the multi-selection menu keeps its disabled row");
}

#[test]
fn a_linked_layer_with_only_its_position_locked_keeps_applicable_actions() {
    let (mut app, pixel, _) = fixture();
    app.run("layer.new.layer", json!({"name": "Second"})).unwrap();
    app.run("layer.select", json!({"layer": pixel.0, "mode": "add"})).unwrap();
    app.run("layer.linkLayers", json!({})).unwrap();
    app.run("layer.select", json!({"layer": pixel.0, "mode": "replace"})).unwrap();
    app.run("layer.setProps", json!({"layer": pixel.0, "locks": {"position": true}})).unwrap();

    let (rows, _) = menu(&app, &target(pixel));
    for id in [SELECT_LINKED, BLENDING, "layer.delete"] {
        assert_eq!(entry(&rows, id), Some(true), "{id} still applies to the linked layer");
    }
    assert_clean(&rows);
}
