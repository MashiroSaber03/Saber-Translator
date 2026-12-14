//! Single layer rows offer New Layer…, New Group…, Lock Layers…, Hide/Show Layers, Collapse All
//! Groups, New Artboard and (on some kinds) Mask All Objects in the measured places (#18483).

use craft::layers::ui::panel::{LayersEvent, MenuTarget};
use craft::layers::ui::tree::LayerRowKey;
use photocraft_doc::{LayerContent, LayerId};
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{menu_position as at, row_menu_values as menu};
use crate::panels::layers_tree::COLLAPSE_ALL;

fn doc_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 48, "height": 32, "background": "white"})).unwrap();
    app
}

fn active(app: &PhotocraftApp) -> LayerId {
    app.session.active().and_then(|st| st.active_layer).expect("a layer is active")
}

fn background(app: &PhotocraftApp) -> LayerId {
    let st = app.session.active().unwrap();
    st.doc.walk().into_iter().map(|(_, _, l)| l.id).find(|id| st.doc.is_background(*id)).expect("Background")
}

fn values(menu: &[Option<(String, bool)>]) -> Vec<Option<String>> {
    menu.iter().map(|e| e.as_ref().map(|(v, _)| v.clone())).collect()
}

fn has(menu: &[Option<(String, bool)>], id: &str) -> bool {
    values(menu).iter().any(|v| v.as_deref() == Some(id))
}

#[test]
fn a_pixel_row_lists_the_common_entries_in_order() {
    let mut app = doc_app();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    let id = active(&app);
    let m = menu(&app, id);
    let new_layer = at(&m, "layer.new.layer");
    let new_group = at(&m, "layer.new.group");
    let duplicate = at(&m, "layer.duplicate");
    let from_layers = at(&m, "layer.new.groupFromLayers");
    let collapse = at(&m, COLLAPSE_ALL);
    let artboard = at(&m, "layer.new.artboard");
    let from_artboards = at(&m, "layer.new.artboardFromLayers");
    let convert = at(&m, "layer.smartObjects.convertToSmartObject");
    let mask_all = at(&m, "layer.maskAllObjects");
    let lock = at(&m, "layer.lockLayers");
    let rename = at(&m, crate::panels::layers_tree::RENAME);
    let hide = at(&m, "layer.hideLayers");
    assert!(new_layer < new_group && new_group < duplicate, "New Layer… / New Group… before Duplicate: {m:?}");
    assert!(from_layers < collapse && collapse < artboard, "Collapse All after Group from Layers…: {m:?}");
    assert!(artboard < from_artboards, "New Artboard… before Artboard from Layers…: {m:?}");
    assert!(!has(&m, "layer.new.artboardFromGroup"), "pixel rows omit Artboard from Group");
    assert!(convert < mask_all, "Mask All Objects after Convert to Smart Object: {m:?}");
    assert_eq!((lock, rename, hide), (lock, lock + 1, lock + 2), "Lock / Rename / Hide form one block: {m:?}");
    assert_eq!(m[collapse].as_ref().map(|(_, on)| *on), Some(app.session.is_enabled("layer.setExpanded")));
    assert_eq!(m[lock].as_ref().map(|(_, on)| *on), Some(crate::menus::is_enabled(&app, "layer.lockLayers")));
    assert!(!has(&m, "layer.showLayers"));
}

#[test]
fn a_hidden_layer_offers_show_layers() {
    let mut app = doc_app();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    let id = active(&app);
    app.run("layer.hideLayers", json!({})).unwrap();
    let m = menu(&app, id);
    assert!(has(&m, "layer.showLayers"));
    assert!(!has(&m, "layer.hideLayers"));
}

#[test]
fn type_shape_and_adjustment_rows_get_the_common_block() {
    let mut app = doc_app();
    app.run("type.create", json!({"text": "Hi", "x": 4, "y": 12})).unwrap();
    let type_id = active(&app);
    let type_menu = menu(&app, type_id);
    assert!(has(&type_menu, "layer.new.layer") && has(&type_menu, COLLAPSE_ALL) && has(&type_menu, "layer.new.artboard"));
    assert!(!has(&type_menu, "layer.maskAllObjects"), "type rows omit Mask All Objects");

    app.run("shape.create", json!({"kind": "rect", "rect": [2, 2, 10, 8]})).unwrap();
    let shape_id = active(&app);
    let shape_menu = menu(&app, shape_id);
    assert!(has(&shape_menu, "layer.new.group") && has(&shape_menu, "layer.lockLayers"));
    assert!(!has(&shape_menu, "layer.maskAllObjects"), "shape rows omit Mask All Objects");

    app.run("layer.newAdjustmentLayer.curves", json!({})).unwrap();
    let adj_id = active(&app);
    assert!(matches!(app.session.active().unwrap().doc.layer(adj_id).unwrap().content, LayerContent::Adjustment(_)));
    let adj_menu = menu(&app, adj_id);
    assert!(has(&adj_menu, "layer.maskAllObjects") && has(&adj_menu, "layer.hideLayers"));
}

#[test]
fn background_and_smart_object_rows_offer_mask_all_objects() {
    let mut app = doc_app();
    let bg = background(&app);
    app.run("layer.select", json!({"layer": bg.0, "mode": "replace"})).unwrap();
    assert!(has(&menu(&app, bg), "layer.maskAllObjects"));

    app.run("layer.new.layer", json!({"name": "SO"})).unwrap();
    app.session
        .edit("paint", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(1, 1, 6, 6), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    let so = LayerId(app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].as_u64().unwrap());
    let m = menu(&app, so);
    let mask_all = at(&m, "layer.maskAllObjects");
    assert!(mask_all > at(&m, "layer.smartObjects.convertToLayers"), "after the smart object block: {m:?}");
    let rasterize = at(&m, "layer.rasterize.smartObject");
    assert!(rasterize > mask_all + 1 && m[mask_all + 1].is_none(), "a separator sets Rasterize Layer off: {m:?}");
}

#[test]
fn an_artboard_row_keeps_today_s_menu() {
    let mut app = doc_app();
    app.run("layer.new.layer", json!({"name": "Inside"})).unwrap();
    app.run("layer.groupLayers", json!({"name": "Board"})).unwrap();
    let group = active(&app);
    app.run("layer.new.artboardFromGroup", json!({"layer": group.0})).unwrap();
    let m = menu(&app, group);
    assert!(!has(&m, "layer.new.layer") && !has(&m, COLLAPSE_ALL) && !has(&m, "layer.lockLayers"));
    assert!(!has(&m, "layer.maskAllObjects"));
}

#[test]
fn picking_collapse_all_groups_closes_every_group() {
    let mut app = doc_app();
    app.run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    app.run("layer.groupLayers", json!({"name": "G"})).unwrap();
    let group = active(&app);
    app.run("layer.setExpanded", json!({"layer": group.0, "expanded": true})).unwrap();
    let ink = app.session.active().unwrap().doc.layer(group).unwrap().children().unwrap()[0].id;
    app.run("layer.select", json!({"layer": ink.0, "mode": "replace"})).unwrap();
    let ctx = app.ctx().clone();
    let pick = LayersEvent::menu(MenuTarget::new(Some(LayerRowKey::Layer(ink))), COLLAPSE_ALL);
    crate::panels::layers_events::apply_layers_events(&mut app, &ctx, vec![pick]);
    let open = matches!(
        &app.session.active().unwrap().doc.layer(group).unwrap().content,
        LayerContent::Group(g) if g.expanded
    );
    assert!(!open, "Collapse All Groups closed the group");
}
