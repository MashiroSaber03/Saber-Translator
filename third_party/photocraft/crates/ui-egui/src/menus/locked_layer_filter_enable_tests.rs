//! The Filter menu on a locked layer, as measured in Photoshop 28.0.0: Lock All and Lock Image
//! Pixels grey the filters that would edit the layer's pixels, so a filter dialog can't open and
//! then refuse its OK. Render's Flame, Picture Frame and Tree stay available, and so does Convert
//! for Smart Filters under Lock Image Pixels; on a smart object Lock All greys them all.

use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;

/// Not measured on a locked layer: kept as they are today.
const UNMEASURED: [&str; 2] = ["filter.lastFilter", "filter.render.lightingEffects"];
/// Available in Photoshop with either lock on a pixel layer.
const RENDER_KEPT: [&str; 3] = ["filter.render.flame", "filter.render.pictureFrame", "filter.render.tree"];
const CONVERT: &str = "filter.convertForSmartFilters";

/// Every Filter menu item but the unmeasured ones.
fn filters() -> impl Iterator<Item = &'static str> {
    crate::menu_catalog::CATALOG.iter().filter(|c| c.0.first() == Some(&"Filter") && c.3 != "---").map(|c| c.3).filter(|id| !UNMEASURED.contains(id))
}

/// A 100 × 100 document with an active pixel layer "Paint" holding a red block.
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

/// Each Filter item's state as the menu builds it.
fn states(app: &PhotocraftApp) -> Vec<(&'static str, bool)> {
    let rows = crate::menus::menu_rows(app);
    filters()
        .map(|id| {
            let row = crate::menus::items::row(&rows, id).unwrap_or_else(|| panic!("{id} is in the menu"));
            (id, row.enabled)
        })
        .collect()
}

fn lock(app: &mut PhotocraftApp, which: &str, on: bool) {
    let mut p = json!({});
    p[which] = json!(on);
    app.run("layer.lockLayers", p).unwrap();
}

/// The items enabled before the lock that the lock greys, and those it should keep.
fn greyed_by(before: &[(&'static str, bool)], after: &[(&'static str, bool)]) -> Vec<&'static str> {
    before.iter().zip(after).filter(|((_, was), (_, is))| *was && !*is).map(|((id, _), _)| *id).collect()
}

#[test]
fn lock_image_pixels_greys_the_filters_but_render_s_drawings_and_convert() {
    let (mut app, _) = app();
    let before = states(&app);
    assert!(before.iter().any(|(id, on)| *id == "filter.cameraRaw" && *on), "RAW Develop is live on an unlocked pixel layer");
    lock(&mut app, "pixels", true);
    let after = states(&app);
    for ((id, was), (_, is)) in before.iter().zip(&after) {
        if RENDER_KEPT.contains(id) || *id == CONVERT {
            assert_eq!(was, is, "{id} keeps its state under Lock Image Pixels");
        } else {
            assert!(!is, "{id} is greyed under Lock Image Pixels");
        }
    }
    lock(&mut app, "pixels", false);
    assert_eq!(states(&app), before, "unlocking puts the menu back");
}

#[test]
fn lock_all_also_greys_convert_for_smart_filters() {
    let (mut app, _) = app();
    let before = states(&app);
    assert!(before.iter().any(|(id, on)| *id == CONVERT && *on), "Convert for Smart Filters is live on an unlocked pixel layer");
    lock(&mut app, "all", true);
    let after = states(&app);
    for ((id, was), (_, is)) in before.iter().zip(&after) {
        if RENDER_KEPT.contains(id) {
            assert_eq!(was, is, "{id} keeps its state under Lock All");
        } else {
            assert!(!is, "{id} is greyed under Lock All");
        }
    }
}

#[test]
fn lock_all_on_a_smart_object_greys_every_filter() {
    let (mut app, _) = app();
    app.run("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let before = states(&app);
    assert!(before.iter().any(|(id, on)| *id == "filter.cameraRaw" && *on), "RAW Develop is live on an unlocked smart object");
    lock(&mut app, "all", true);
    assert!(states(&app).iter().all(|(_, on)| !on), "every Filter item is greyed on a smart object with Lock All");
}

#[test]
fn position_and_transparency_locks_leave_the_menu_as_it_was() {
    let (mut app, _) = app();
    let before = states(&app);
    for which in ["position", "transparency"] {
        lock(&mut app, which, true);
        assert!(greyed_by(&before, &states(&app)).is_empty(), "the {which} lock greys no filter");
        lock(&mut app, which, false);
    }
}

/// A lock inherited from a group and a targeted layer mask were not measured: kept as today.
#[test]
fn a_locked_group_and_a_targeted_mask_keep_today_s_menu() {
    let (mut app, paint) = app();
    let before = states(&app);
    app.run("layer.new.groupFromLayers", json!({"name": "G"})).unwrap();
    lock(&mut app, "all", true);
    app.run("layer.select", json!({"layer": paint.0})).unwrap();
    assert!(greyed_by(&before, &states(&app)).is_empty(), "a group's Lock All greys no filter on a layer inside it");

    let (mut app, _) = self::app();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    let before = states(&app);
    lock(&mut app, "pixels", true);
    assert!(greyed_by(&before, &states(&app)).is_empty(), "with the mask targeted, Lock Image Pixels greys no filter");
}

#[test]
fn the_raw_develop_shortcut_on_a_locked_layer_opens_nothing_and_says_why() {
    let (mut app, _) = app();
    lock(&mut app, "pixels", true);
    let ctx = app.ctx().clone();
    crate::shortcut_dispatch::dispatch(&mut app, &ctx, "filter.cameraRaw");
    assert!(app.raw.is_none(), "RAW Develop did not open");
    assert!(app.ui.status_error && app.ui.status.contains("locked"), "the status bar says the layer is locked: {}", app.ui.status);
}

/// The open dialogs' messages (an alert's text), in stack order.
fn messages(app: &PhotocraftApp) -> Vec<String> {
    app.framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

/// Render's Flame, Picture Frame and Tree stay live on a locked layer, but answer with an alert that
/// names the filter and the lock instead of opening a dialog that would refuse at OK.
#[test]
fn render_s_drawings_on_a_locked_layer_alert_before_their_dialog() {
    for (id, name) in [("filter.render.flame", "Flame"), ("filter.render.pictureFrame", "Picture Frame"), ("filter.render.tree", "Tree")] {
        for which in ["pixels", "all"] {
            let (mut locked, _) = app();
            lock(&mut locked, which, true);
            let ctx = locked.ctx().clone();
            let r = crate::menus::invoke(&mut locked, &ctx, id, json!({}));
            assert_eq!(locked.framework.dialogs.open_dialogs().len(), 1, "{id} with the {which} lock: one dialog opens, not the filter's");
            let shown = messages(&locked);
            assert_eq!(shown.len(), 1, "{id} with the {which} lock: the one dialog is the alert");
            assert!(shown[0].contains(name) && shown[0].contains("locked"), "{id}: the alert names the filter and the lock: {}", shown[0]);
            assert_eq!(r, Err(crate::shortcut_dispatch::LAYER_LOCKED.into()), "{id} with the {which} lock: automation gets the English reason");

            let (mut unlocked, _) = app();
            let ctx = unlocked.ctx().clone();
            crate::menus::invoke(&mut unlocked, &ctx, id, json!({})).unwrap();
            assert!(messages(&unlocked).is_empty() && !unlocked.framework.dialogs.open_dialogs().is_empty(), "{id} opens its dialog on an unlocked layer");
        }
    }
}
