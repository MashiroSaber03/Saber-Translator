//! #17782: the Color Replacement tool recolours a pixel layer's full colour composite only. A press on a layer mask,
//! an adjustment layer (its mask or its content), a group's mask, an alpha channel or the Quick Mask opens the
//! reference application's alert with OK and changes nothing; the target decides before the hidden, locked and 32-bit
//! checks. A vector-mask-only layer still paints its pixels.

use serde_json::json;

use super::brush_refusal_alert_tests::{active, alerts, app, refused, steps, stroke};
use super::*;
use crate::control::{ControlRequest, Reply, handle};

const MASK: &str = "Could not use the Color Replacement tool because it only works in full color modes.";
const ADJUSTMENT: &str = "Could not use the Color Replacement tool because the target is an adjustment layer.";
const GROUP: &str = "Could not use the Color Replacement tool because the target is a group.";
const ALPHA: &str = "Could not use the Color Replacement tool because it does not work with alpha channels.";

/// The fixture's painted layer with a Reveal All mask, the mask targeted.
fn masked() -> Box<PhotocraftApp> {
    let mut app = app(Tool::ColorReplacement);
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.ui.mask_target = true;
    app.sync_views();
    app
}

/// A Levels adjustment layer above the painted layer, its Reveal All mask targeted.
fn levels() -> Box<PhotocraftApp> {
    let mut app = app(Tool::ColorReplacement);
    app.run("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    app.sync_views();
    assert!(app.ui.mask_target, "a new adjustment layer targets its mask");
    app
}

/// The error `paint.colorReplacement` returns for a short stroke with `target`.
fn command_error(app: &mut PhotocraftApp, target: serde_json::Value) -> String {
    let before = steps(app);
    let err = app.session.execute("paint.colorReplacement", json!({"points": [[20, 32], [44, 32]], "target": target})).unwrap_err().to_string();
    assert_eq!(steps(app), before, "no History state");
    err
}

#[test]
fn a_layer_mask() {
    let mut app = masked();
    refused(&mut app, MASK);
    assert!(!app.ui.status_error, "no status-bar error as well: {:?}", app.ui.status);
}

#[test]
fn a_disabled_layer_mask() {
    let mut app = masked();
    let id = active(&app);
    app.run("layer.layerMask.enabled", json!({"layer": id, "enabled": false})).unwrap();
    app.ui.mask_target = true;
    refused(&mut app, MASK);
}

/// The target decides first: a hidden or locked layer's mask and a mask in a 32-bit document get the mask text.
#[test]
fn a_mask_on_a_hidden_or_locked_layer_or_in_32_bit() {
    let mut app = masked();
    let id = active(&app);
    app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
    app.ui.mask_target = true;
    refused(&mut app, MASK);
    assert_eq!(command_error(&mut app, json!("mask")), MASK);

    let mut app = masked();
    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    app.ui.mask_target = true;
    refused(&mut app, MASK);
    assert_eq!(command_error(&mut app, json!("mask")), MASK);

    let mut app = masked();
    app.run("image.mode.bits32", json!({})).unwrap();
    app.ui.mask_target = true;
    refused(&mut app, MASK);
    assert_eq!(command_error(&mut app, json!("mask")), MASK);
}

#[test]
fn an_adjustment_layer_mask_and_content() {
    let mut app = levels();
    refused(&mut app, ADJUSTMENT);
    app.run("channel.target.composite", json!({})).unwrap();
    assert!(!app.ui.mask_target, "the content is targeted");
    refused(&mut app, ADJUSTMENT);
    assert_eq!(command_error(&mut app, json!("mask")), ADJUSTMENT);
    assert_eq!(command_error(&mut app, json!("pixels")), ADJUSTMENT);
}

#[test]
fn a_hidden_adjustment_layer_mask() {
    let mut app = levels();
    let id = active(&app);
    app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
    app.ui.mask_target = true;
    refused(&mut app, ADJUSTMENT);
    assert_eq!(command_error(&mut app, json!("mask")), ADJUSTMENT);
}

#[test]
fn a_group_mask() {
    let mut app = app(Tool::ColorReplacement);
    app.run("layer.new.group", json!({})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.ui.mask_target = true;
    app.sync_views();
    refused(&mut app, GROUP);
    assert_eq!(command_error(&mut app, json!("mask")), GROUP);
}

#[test]
fn an_alpha_channel_and_the_quick_mask() {
    let mut alpha = app(Tool::ColorReplacement);
    alpha.run("channel.new", json!({"name": "Alpha", "fill": "white"})).unwrap();
    alpha.run("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
    refused(&mut alpha, ALPHA);
    assert_eq!(command_error(&mut alpha, json!({"channel": 0})), ALPHA);

    let mut quick = app(Tool::ColorReplacement);
    quick.run("select.editInQuickMaskMode", json!({})).unwrap();
    quick.sync_views();
    refused(&mut quick, ALPHA);
    assert_eq!(command_error(&mut quick, json!("quickMask")), ALPHA);
}

#[test]
fn the_alert_is_listed_and_confirmed_over_the_control_channel() {
    let ctx = egui::Context::default();
    let mut app = masked();
    stroke(&mut app);
    let mut call = |method: &str, params: serde_json::Value| {
        let (req, _rx) = ControlRequest::new(method, params);
        match handle(&mut app, &ctx, &req) {
            Reply::Done(v) => v,
            _ => panic!("{method}: expected an immediate reply"),
        }
    };
    let inspect = call("ui.inspect", json!({}));
    let dialog = &inspect["result"]["dialogs"][0];
    assert_eq!(dialog["fields"]["message"], MASK, "{inspect}");
    assert_eq!(call("ui.dialog.confirm", json!({"dialog": dialog["id"]}))["ok"], true);
    assert!(alerts(&app).is_empty());
}

#[test]
fn a_vector_mask_only_layer_still_paints_its_pixels() {
    let mut app = app(Tool::ColorReplacement);
    app.run("layer.vectorMask.revealAll", json!({})).unwrap();
    app.sync_views();
    let before = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty(), "no alert: {:?}", alerts(&app));
    assert_eq!(steps(&app), before + 1, "the stroke was applied");
}
