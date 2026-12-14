//! #17749: a Mixer Brush press on a hidden, fully locked or group target opens a modal alert that
//! names the Mixer Brush, instead of a status-bar line. Nothing is painted and no History state is
//! added. `paint.mixerBrush` over the control channel still returns an error (no dialog).

use serde_json::json;

use super::brush_refusal_alert_tests::{active, alerts, app, refused, steps};
use super::*;

#[test]
fn a_hidden_target_layer() {
    let mut app = app(Tool::MixerBrush);
    let id = active(&app);
    app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
    refused(&mut app, "Could not use the Mixer Brush tool because the target layer is hidden.");
    assert!(app.ui.status.is_empty() || !app.ui.status_error, "no status-bar error as well: {:?}", app.ui.status);
}

#[test]
fn a_hidden_layer_with_its_mask_targeted() {
    let mut app = app(Tool::MixerBrush);
    let id = active(&app);
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.ui.mask_target = true;
    app.sync_views();
    app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
    refused(&mut app, "Could not use the Mixer Brush tool because the target layer is hidden.");
}

#[test]
fn lock_all() {
    let mut app = app(Tool::MixerBrush);
    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    refused(&mut app, "Could not use the Mixer Brush tool because the layer is locked.");
}

#[test]
fn a_group_is_active() {
    let mut app = app(Tool::MixerBrush);
    app.run("layer.new.group", json!({})).unwrap();
    refused(&mut app, "Could not use the Mixer Brush tool because the pixels in a group cannot be edited without merging the group.");
}

#[test]
fn paint_mixer_brush_over_the_control_channel_returns_an_error_with_no_dialog() {
    let mut app = app(Tool::MixerBrush);
    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    let before = steps(&app);
    let err = app.run("paint.mixerBrush", json!({"points": [[30.0, 30.0, 1.0]], "target": "pixels"})).unwrap_err();
    assert!(!err.is_empty(), "an error string: {err}");
    assert!(alerts(&app).is_empty(), "no dialog from the control channel");
    assert_eq!(steps(&app), before);
}
