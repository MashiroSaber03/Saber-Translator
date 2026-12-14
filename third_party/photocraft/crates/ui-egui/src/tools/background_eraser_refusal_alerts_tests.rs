use super::brush_refusal_alert_tests::{active, alerts, app, steps, stroke};
use crate::control::{ControlRequest, Reply, handle};
use crate::{PhotocraftApp, state::Tool};
use serde_json::{Value, json};

const COMPOSITE: &str = "Could not use the background eraser because the target channels do not cover the composite.";
const CONTENT: &str = "Could not use the background eraser because the content of the layer is not directly editable.";
const GROUP: &str = "Could not use the background eraser because the pixels in a group cannot be edited without merging the group.";
const HIDDEN: &str = "Could not use the background eraser because the target layer is hidden.";

fn select_mask(app: &mut PhotocraftApp) {
    app.run("channel.target.layerMask", json!({})).unwrap();
    assert!(app.ui.mask_target);
}

fn hide_layer(app: &mut PhotocraftApp) {
    app.run("layer.setProps", json!({"layer": active(app), "visible": false})).unwrap();
}

fn assert_refused(app: &mut PhotocraftApp, want: &str) {
    app.sync_views();
    let doc = app.session.active().unwrap().doc.clone();
    let history = steps(app);
    let error = app.session.execute("paint.backgroundEraser", json!({"points": [[20, 32, 1]]})).unwrap_err();
    assert_eq!(error.to_string(), want, "the command reports the same refusal");

    stroke(app);
    assert_eq!(alerts(app), [want], "one modal alert for the whole stroke");
    assert!(!app.ui.status_error, "the refusal did not also show a status-bar error");
    assert!(std::sync::Arc::ptr_eq(&app.session.active().unwrap().doc, &doc));
    assert_eq!(steps(app), history);

    let ctx = app.ctx().clone();
    let mut call = |method: &str, params: Value| {
        let (request, _) = ControlRequest::new(method, params);
        let Reply::Done(result) = handle(app, &ctx, &request) else { panic!("{method} did not reply immediately") };
        result
    };
    let inspect = call("ui.inspect", json!({}));
    let dialog = &inspect["result"]["dialogs"][0];
    assert_eq!(dialog["fields"]["message"], want);
    assert_eq!(call("ui.dialog.confirm", json!({"dialog": dialog["id"]}))["ok"], true);
    let reply = call("engine.execute", json!({"command": "paint.backgroundEraser", "params": {"points": [[20, 32, 1]]}}));
    assert_eq!(reply["error"], want);
    assert!(alerts(app).is_empty(), "a rejected command returns an error to automation");
    assert!(std::sync::Arc::ptr_eq(&app.session.active().unwrap().doc, &doc));
    assert_eq!(steps(app), history);
}

#[test]
fn adjustment_layers_distinguish_content_masks_and_hidden_masks() {
    let mut app = app(Tool::BackgroundEraser);
    app.run("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    app.run("channel.target.composite", json!({})).unwrap();
    assert!(!app.ui.mask_target);
    assert_refused(&mut app, CONTENT);
    app.run("channel.target", json!({"channel": "Red"})).unwrap();
    assert_refused(&mut app, CONTENT);

    select_mask(&mut app);
    assert_refused(&mut app, COMPOSITE);
    hide_layer(&mut app);
    select_mask(&mut app);
    assert_refused(&mut app, HIDDEN);
}

#[test]
fn groups_distinguish_the_composite_and_mask() {
    let mut app = app(Tool::BackgroundEraser);
    app.run("layer.new.group", json!({})).unwrap();
    assert_refused(&mut app, GROUP);

    app.run("channel.target", json!({"channel": "Red"})).unwrap();
    assert_refused(&mut app, GROUP);
    app.run("channel.target.composite", json!({})).unwrap();

    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    select_mask(&mut app);
    assert_refused(&mut app, COMPOSITE);

    hide_layer(&mut app);
    app.run("channel.target", json!({"channel": "Red"})).unwrap();
    assert_refused(&mut app, HIDDEN);
}

#[test]
fn a_layer_mask_is_checked_after_visibility_and_before_pixel_locks() {
    let mut app = app(Tool::BackgroundEraser);
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("layer.lockLayers", json!({"all": true})).unwrap();

    select_mask(&mut app);
    assert_refused(&mut app, COMPOSITE);
    hide_layer(&mut app);
    select_mask(&mut app);
    assert_refused(&mut app, HIDDEN);

    app.run("channel.target.composite", json!({})).unwrap();
    assert_refused(&mut app, HIDDEN);
}

#[test]
fn a_partial_rgb_target_is_refused_even_when_locked() {
    let mut app = app(Tool::BackgroundEraser);
    app.run("channel.target", json!({"channel": "Red"})).unwrap();
    assert_refused(&mut app, COMPOSITE);

    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    app.run("channel.target", json!({"channel": "Red"})).unwrap();
    assert_refused(&mut app, COMPOSITE);
}

#[test]
fn the_visible_composite_still_erases_unless_locked() {
    let mut app = app(Tool::BackgroundEraser);
    let history = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    assert_eq!(steps(&app), history + 1);

    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    let doc = app.session.active().unwrap().doc.clone();
    let history = steps(&app);
    let error = app.session.execute("paint.backgroundEraser", json!({"points": [[20, 32, 1]]})).unwrap_err();
    assert!(error.to_string().contains("is locked"));
    stroke(&mut app);
    assert!(app.ui.status_error && app.ui.status.contains("is locked"), "{}", app.ui.status);
    assert!(alerts(&app).is_empty());
    assert!(std::sync::Arc::ptr_eq(&app.session.active().unwrap().doc, &doc));
    assert_eq!(steps(&app), history);
}
