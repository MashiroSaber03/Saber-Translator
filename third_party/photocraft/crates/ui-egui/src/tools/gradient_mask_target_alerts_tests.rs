//! #18637: a Gradient mode drag into the layer mask of a hidden or Lock All pixel layer opens the reference
//! application's one-button alert on release, changes nothing and adds no History state. A disabled mask on a shown,
//! unlocked layer is still drawn into. CLI and automation callers get the same words from `paint.gradient` with
//! `"classic": false`. Classic mode, and a call without the flag, keep the refusals from before (#18902).

use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const HIDDEN: &str = "Could not use the gradient tool because the target layer mask is hidden.";
const LOCKED: &str = "Could not use the gradient tool because the layer is locked.";

/// A new pixel layer with a Reveal All mask, the mask targeted, the Gradient tool in Gradient mode.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "LockMask"})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = false;
    app
}

/// Drags across the mask; no alert may open before the release.
fn drag(app: &mut PhotocraftApp) {
    let none = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: 20.0, y: 60.0, pressure: 1.0 }, none);
    assert!(alerts(app).is_empty(), "no alert on the press: {:?}", alerts(app));
    for x in [100.0, 180.0] {
        tool_event(app, ToolEvent::Move { x, y: 60.0, pressure: 1.0 }, none);
        assert!(alerts(app).is_empty(), "no alert while dragging: {:?}", alerts(app));
    }
    tool_event(app, ToolEvent::Up { x: 180.0, y: 60.0 }, none);
}

/// The messages of the open alerts.
fn alerts(app: &PhotocraftApp) -> Vec<String> {
    app.framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_string)).collect()
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn mask_pixels(app: &PhotocraftApp) -> Vec<f32> {
    let st = app.session.active().unwrap();
    let l = st.doc.layer(st.active_layer.unwrap()).unwrap();
    (0..200).step_by(20).flat_map(|x| l.mask.as_ref().unwrap().surface.pixel(x, 60)).collect()
}

fn assert_refused(app: &mut PhotocraftApp, message: &str, case: &str) {
    let (steps, before) = (history(app), mask_pixels(app));
    drag(app);
    assert_eq!(alerts(app), [message.to_string()], "{case}: one alert with the reference text");
    assert_eq!(history(app), steps, "{case}: no History state");
    assert_eq!(mask_pixels(app), before, "{case}: the mask is unchanged");
    assert!(!app.ui.status_error || !app.ui.status.contains("Could not"), "{case}: not (also) on the status bar: {}", app.ui.status);
}

#[test]
fn a_hidden_layers_mask_alerts() {
    let mut app = app();
    app.run("layer.setProps", json!({"visible": false})).unwrap();
    assert_refused(&mut app, HIDDEN, "hidden layer");
}

#[test]
fn a_lock_all_layers_mask_alerts() {
    let mut app = app();
    app.run("layer.setProps", json!({"locks": {"all": true}})).unwrap();
    assert_refused(&mut app, LOCKED, "Lock All");
}

#[test]
fn a_disabled_mask_on_a_shown_unlocked_layer_is_still_drawn_into() {
    let mut app = app();
    app.run("layer.layerMask.enabled", json!({"enabled": false})).unwrap();
    let (steps, before) = (history(&app), mask_pixels(&app));
    drag(&mut app);
    assert!(alerts(&app).is_empty(), "{:?}", alerts(&app));
    assert_eq!(history(&app), steps + 1);
    assert_ne!(mask_pixels(&app), before, "the gradient is drawn into the mask");
}

/// Automation callers that ask for Gradient mode get the same words.
#[test]
fn the_engine_refuses_with_the_same_text() {
    let gradient = json!({"from": [20.0, 60.0], "to": [180.0, 60.0], "target": "mask", "classic": false});
    for (props, message) in [(json!({"visible": false}), HIDDEN), (json!({"locks": {"all": true}}), LOCKED)] {
        let mut app = app();
        app.run("layer.setProps", props).unwrap();
        let err = app.session.execute("paint.gradient", gradient.clone()).unwrap_err().to_string();
        assert!(err.contains(message), "{err}");
    }
}

/// A Classic call, or one that doesn't say its mode, keeps the generic refusals (#18902).
#[test]
fn a_classic_or_unflagged_call_keeps_the_generic_refusals() {
    for classic in [Some(true), None] {
        for (props, gradient_text) in [(json!({"visible": false}), HIDDEN), (json!({"locks": {"all": true}}), LOCKED)] {
            let mut app = app();
            app.run("layer.setProps", props).unwrap();
            let mut gradient = json!({"from": [20.0, 60.0], "to": [180.0, 60.0], "target": "mask"});
            if let Some(classic) = classic {
                gradient["classic"] = json!(classic);
            }
            let err = app.session.execute("paint.gradient", gradient).unwrap_err().to_string();
            assert!(!err.contains(gradient_text) && err.contains("Could not complete your request"), "{classic:?}: {err}");
        }
    }
}

/// Classic mode on a Lock All layer's mask: the status bar keeps the generic text that names the layer, no alert (#18902).
#[test]
fn classic_lock_all_mask_keeps_the_status_bar_text() {
    let mut app = app();
    app.ui.tool_options.gradient_classic = true;
    app.run("layer.setProps", json!({"locks": {"all": true}})).unwrap();
    let (steps, before) = (history(&app), mask_pixels(&app));
    drag(&mut app);
    assert!(alerts(&app).is_empty(), "{:?}", alerts(&app));
    assert!(app.ui.status_error && app.ui.status.contains("\"LockMask\" is locked"), "{}", app.ui.status);
    assert_eq!(history(&app), steps);
    assert_eq!(mask_pixels(&app), before);
}

/// Classic mode on a hidden layer's mask keeps its press-time alert and text (#18902).
#[test]
fn classic_hidden_mask_keeps_the_press_alert() {
    let mut app = app();
    app.ui.tool_options.gradient_classic = true;
    app.run("layer.setProps", json!({"visible": false})).unwrap();
    let none = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 60.0, pressure: 1.0 }, none);
    assert_eq!(alerts(&app), ["Could not use the gradient tool because the target layer is hidden.".to_string()]);
}
