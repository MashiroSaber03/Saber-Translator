//! Edit › Transform's split warp entries follow the Warp box (#12494): greyed with none open,
//! also on a warped smart object (#12942), enabled in one. Remove Warp Split waits for an inner
//! anchor to be picked (#12942). Several layers, a link group and editable type still grey them.

use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use crate::PhotocraftApp;

#[path = "group_warp_menu_greyed_tests.rs"]
mod group_warp_menu_greyed_tests;

const SPLITS: [&str; 3] = ["edit.transform.splitWarpCrosswise", "edit.transform.splitWarpHorizontally", "edit.transform.splitWarpVertically"];
const REMOVE: &str = "edit.transform.removeWarpSplit";

fn four() -> impl Iterator<Item = &'static str> {
    SPLITS.into_iter().chain([REMOVE])
}

/// A 100 × 100 document with a pixel layer "Paint" holding a red block, active.
fn app() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 100, "background": "white"})).unwrap();
    app.sync_views();
    let paint = LayerId(app.run("layer.new.layer", json!({"name": "Paint"})).unwrap()["layer"].as_u64().unwrap());
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 50, "height": 30})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    (app, paint)
}

/// The Edit › Transform row's state as the menu builds it.
fn enabled(app: &PhotocraftApp, id: &str) -> bool {
    let rows = crate::menus::menu_rows(app);
    let row = crate::menus::items::row(&rows, id).map(|r| (r.path.clone(), r.enabled));
    let (path, enabled) = row.unwrap_or_else(|| panic!("{id} is in the menu"));
    assert_eq!(path, ["Edit", "Transform"], "{id}");
    enabled
}

fn choose(app: &mut PhotocraftApp, id: &str) -> Result<serde_json::Value, String> {
    let app_ctx = app.ctx().clone();
    crate::menus::invoke(app, &app_ctx, id, json!({}))
}

fn warped_smart_object(app: &mut PhotocraftApp) {
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    app.run("layer.smartObjects.warp", json!({"style": "arc", "bend": 30, "rect": [10, 10, 60, 40]})).unwrap();
    assert!(crate::transform_tool::warps_active_layer(app), "the smart object has a stored warp");
}

fn stored_warp(app: &PhotocraftApp) -> Option<photocraft_geom::warp::Warp> {
    let st = app.session.active().unwrap();
    match &st.doc.layer(st.active_layer.unwrap()).unwrap().content {
        LayerContent::Smart(sm) => sm.warp.clone(),
        _ => None,
    }
}

#[test]
fn the_split_entries_are_greyed_until_warp_opens() {
    let (mut app, _) = app();
    for id in four() {
        assert!(!enabled(&app, id), "{id} is greyed with no Warp box");
    }
    choose(&mut app, "edit.transform.warp").unwrap();
    assert!(app.ui.transform.as_ref().is_some_and(|t| t.session.warp().is_some()), "Warp is open");
    for id in SPLITS {
        assert!(enabled(&app, id), "{id} is enabled in Warp");
    }
    assert!(!enabled(&app, REMOVE), "a fresh grid has no split line to remove");
    let open_warp = |app: &PhotocraftApp| app.ui.transform.as_ref().and_then(|t| t.session.warp()).map(|w| w.warp.clone());
    let before = open_warp(&app);
    choose(&mut app, "edit.transform.splitWarpCrosswise").unwrap();
    assert_ne!(open_warp(&app), before, "the menu's split cuts the open grid");
    assert!(!enabled(&app, REMOVE), "a split line with no point picked on it is not removable yet");
    crate::transform_tool::cancel(&mut app);
    assert!(app.ui.transform.is_none());
    for id in four() {
        assert!(!enabled(&app, id), "{id} is greyed again once Warp closes");
    }
}

/// Only the menu greys: the commands with the warp passed inline still run without a Warp box.
#[test]
fn inline_warp_commands_run_without_a_warp_box() {
    let (mut app, _) = app();
    let warp = json!({"style": "bulge", "bend": 30.0, "bounds": [10.0, 10.0, 60.0, 40.0]});
    let at = json!([30.0, 20.0]);
    for id in ["edit.transform.splitWarpHorizontally", "edit.transform.splitWarpVertically"] {
        let r = app.run(id, json!({"warp": warp, "at": at})).unwrap();
        assert!(r["warp"]["mesh"].is_object(), "{id} returns the split mesh");
    }
    // The control channel's `ui.menu.invoke` path.
    let ctx = egui::Context::default();
    let split = crate::menus::invoke(&mut app, &ctx, "edit.transform.splitWarpCrosswise", json!({"warp": warp, "at": at})).unwrap()["warp"].clone();
    assert!(split["mesh"].is_object(), "Split Warp Crosswise returns the split mesh");
    let r = crate::menus::invoke(&mut app, &ctx, REMOVE, json!({"warp": split, "at": at})).unwrap();
    assert!(r["warp"]["mesh"].is_object(), "Remove Warp Split returns the mesh");
}

/// The reference greys the four entries on a warped smart object with no Warp open (#12942).
#[test]
fn a_warped_smart_object_greys_them_until_warp_opens() {
    let (mut app, _) = app();
    warped_smart_object(&mut app);
    for id in four() {
        assert!(!enabled(&app, id), "{id} is greyed on a warped smart object with no Warp box");
    }
    // Automation still splits the stored warp without a box.
    let before = stored_warp(&app);
    choose(&mut app, "edit.transform.splitWarpCrosswise").unwrap();
    assert!(app.ui.transform.is_none(), "the split edits the stored warp, without a box");
    assert_ne!(stored_warp(&app), before, "the smart object's stored warp is split");

    choose(&mut app, "edit.transform.warp").unwrap();
    assert!(app.ui.transform.as_ref().is_some_and(|t| t.session.warp().is_some()), "Warp is open on the smart object");
    for id in SPLITS {
        assert!(enabled(&app, id), "{id} is enabled in the smart object's Warp");
    }
}

#[test]
fn several_layers_a_link_group_and_type_still_grey_them() {
    let (mut app, paint) = app();
    let other = LayerId(app.run("layer.new.layer", json!({"name": "Other"})).unwrap()["layer"].as_u64().unwrap());
    app.run("layer.select", json!({"layer": paint.0})).unwrap();
    warped_smart_object(&mut app);
    let smart = app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.select", json!({"layer": other.0, "mode": "add"})).unwrap();
    for id in four() {
        assert!(!enabled(&app, id), "{id} is greyed for several layers");
    }
    assert_eq!(app.run("layer.linkLayers", json!({})).unwrap()["linked"], true);
    app.run("layer.select", json!({"layer": smart.0})).unwrap();
    for id in four() {
        assert!(!enabled(&app, id), "{id} is greyed for a layer of a link group");
    }
    app.run("layer.linkLayers", json!({"linked": false})).unwrap();
    choose(&mut app, "edit.transform.warp").unwrap();
    for id in SPLITS {
        assert!(enabled(&app, id), "{id} is back in Warp once the layer is unlinked");
    }
    crate::transform_tool::cancel(&mut app);

    let text = LayerId(app.run("type.create", json!({"x": 20, "y": 80, "text": "Hi", "size": 20})).unwrap()["layer"].as_u64().unwrap());
    app.run("layer.select", json!({"layer": text.0})).unwrap();
    choose(&mut app, "edit.transform.warp").unwrap();
    assert!(app.ui.transform.as_ref().is_some_and(|t| t.session.warp().is_some()), "Warp is open on the type");
    for id in four() {
        assert!(!enabled(&app, id), "{id} is greyed for editable type in Warp");
    }
}

type Harness = egui_kittest::Harness<'static, Box<PhotocraftApp>>;

/// Warp open on a 400 × 400 document's red block, in a window, split vertically at x = 200: the
/// split line's anchors are (1, 0) and (1, 3) on the edges and (1, 1), (1, 2) inside, where the
/// grid's kept thirds cross it.
fn split_warp_harness() -> Harness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 400, "background": "white"})).unwrap();
    app.sync_views();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    app.run("select.rect", json!({"x": 50, "y": 50, "width": 300, "height": 300})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    choose(&mut app, "edit.transform.warp").unwrap();
    let mut h = egui_kittest::Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(1400.0, 900.0))
        .with_max_steps(64)
        .with_step_dt(1.0 / 60.0)
        .build_eframe(move |cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
            app
        });
    h.run_steps(3);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "edit.transform.splitWarpVertically", json!({"at": [200, 200]})).unwrap();
    h.run_steps(3);
    h
}

/// Picks the grid's anchor in `column`, `row` on the canvas, as a click on it does.
fn pick(h: &mut Harness, column: usize, row: usize) {
    let anchor = h.state().ui.transform.as_ref().and_then(|t| t.session.warp()).unwrap().mesh.point(3 * column, 3 * row);
    let p = crate::canvas::document_display::active_view(h.state()).unwrap().to_screen(anchor);
    h.hover_at(p);
    h.run_steps(1);
    h.drag_at(p);
    h.run_steps(1);
    h.drop_at(p);
    h.run_steps(2);
}

/// The reference enables Remove Warp Split only while an inner anchor of a split is selected:
/// greyed with none, with a corner and with an edge anchor of the split picked (#12942).
#[test]
fn remove_warp_split_waits_for_an_inner_anchor() {
    let mut h = split_warp_harness();
    let columns = |h: &Harness| h.state().ui.transform.as_ref().and_then(|t| t.session.warp()).unwrap().mesh.columns();
    assert!(columns(&h) > 1, "the grid has a split line");
    assert!(!enabled(h.state(), REMOVE), "greyed with no point picked");
    pick(&mut h, 0, 0);
    assert!(!enabled(h.state(), REMOVE), "greyed with a corner picked");
    pick(&mut h, 1, 0);
    assert!(!enabled(h.state(), REMOVE), "greyed with the split's edge anchor picked");
    pick(&mut h, 1, 1);
    assert!(enabled(h.state(), REMOVE), "enabled with an inner anchor of the split picked");

    let before = columns(&h);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, REMOVE, json!({})).unwrap();
    h.run_steps(3);
    assert!(columns(&h) < before, "the picked split line is gone");
    assert!(!enabled(h.state(), REMOVE), "greyed again: the pick went with the line");
}

/// The drawn menu reads the cached model, rebuilt only when its facts change: a pick changes no
/// session revision, so the pick itself must refresh the row.
#[test]
fn the_cached_menu_model_follows_the_pick() {
    let mut h = split_warp_harness();
    let shown = |h: &mut Harness| {
        let ctx = h.ctx.clone();
        let model = crate::menus::items::model(h.state_mut(), &ctx);
        crate::menus::items::row(model.rows(), REMOVE).expect("Remove Warp Split is in the menu").enabled
    };
    assert!(!shown(&mut h), "greyed with no point picked");
    pick(&mut h, 1, 1);
    assert!(shown(&mut h), "the inner anchor's pick enables the drawn row");
    pick(&mut h, 0, 0);
    assert!(!shown(&mut h), "a corner's pick greys it again");
}
