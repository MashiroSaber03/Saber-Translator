//! #14193: the four Fill Settings (Color Adaptation, Rotation Adaptation, Scale, Mirror) open at
//! their defaults each time, after OK, Apply and Cancel alike; Sampling and Output To are still
//! remembered.

use serde_json::{Value, json};

use super::*;
use crate::control::dialogs::workspace_ui;

/// A small synthetic checker and gradient, with room around the selection for 7 px donor patches.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    const WIDTH: i32 = 64;
    const HEIGHT: i32 = 56;
    const SIDE: i32 = 12;
    app.session.execute("file.new", json!({"width": WIDTH, "height": HEIGHT, "depth": 8})).unwrap();
    app.session.execute("layer.new.layer", json!({})).unwrap();
    app.session
        .edit("paint", |doc, active| {
            let s = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let v = ((x / 6 + y / 6) % 2) as f32 * 0.5 + x as f32 / (2 * WIDTH) as f32;
                    s.write_pixel(x, y, &[v, 0.3, 1.0 - v, 1.0]);
                }
            }
            Ok(())
        })
        .unwrap();
    let x = (WIDTH - SIDE) / 2;
    let y = (HEIGHT - SIDE) / 2;
    app.session.execute("select.rect", json!({"x": x, "y": y, "width": SIDE, "height": SIDE})).unwrap();
    app.sync_views();
    app
}

/// One pass of the host with the app's taker, as a frame runs them.
fn pass(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    crate::canvas::testing::frame(app);
    take(app, &ctx);
}

/// A `{ui: …}` request to the open workspace, then the passes that report what it queued.
fn ui(app: &mut PhotocraftApp, request: Value) -> Result<Value, String> {
    let ctx = app.ctx().clone();
    let r = workspace_ui(app, &ctx, CMD, &request);
    pass(app);
    pass(app);
    r
}

fn close_all(app: &mut PhotocraftApp) {
    for _ in 0..20 {
        if app.caf.is_none() {
            return;
        }
        pass(app);
    }
}

/// Opens the workspace, sets every Fill Setting away from its default along with Sampling and Output To, ends it
/// with `end`, and returns the settings the next opening shows.
fn reopened_after(end: &[Value], fill_steps: usize) -> Value {
    let mut app = app();
    open(&mut app).unwrap();
    pass(&mut app);
    let set = json!({"colorAdaptation": "high", "rotation": "medium", "scale": true, "mirror": true, "sampling": "rectangular", "output": "current"});
    ui(&mut app, set).unwrap();
    let history_before = app.session.active().unwrap().history.past_len();
    for request in end {
        ui(&mut app, request.clone()).unwrap();
    }
    close_all(&mut app);
    assert!(app.caf.is_none(), "the workspace closed");
    assert_eq!(app.session.active().unwrap().history.past_len(), history_before + fill_steps, "fill history after {end:?}");
    open(&mut app).unwrap();
    pass(&mut app);
    pass(&mut app);
    describe(&app).expect("the workspace is open")["settings"].clone()
}

fn assert_fill_settings_reset(settings: &Value, end: &str) {
    assert_eq!(settings["colorAdaptation"], "default", "after {end}: {settings}");
    assert_eq!(settings["rotation"], "none", "after {end}: {settings}");
    assert_eq!(settings["scale"], false, "after {end}: {settings}");
    assert_eq!(settings["mirror"], false, "after {end}: {settings}");
    assert_eq!(settings["sampling"], "rectangular", "Sampling is still remembered after {end}: {settings}");
    assert_eq!(settings["output"], "current", "Output To is still remembered after {end}: {settings}");
}

#[test]
fn fill_settings_open_at_their_defaults_after_ok() {
    assert_fill_settings_reset(&reopened_after(&[json!({"commit": true})], 1), "OK");
}

#[test]
fn fill_settings_open_at_their_defaults_after_apply_and_cancel() {
    assert_fill_settings_reset(&reopened_after(&[json!({"apply": true}), json!({"cancel": true})], 1), "Apply and Cancel");
}

#[test]
fn fill_settings_open_at_their_defaults_after_cancel() {
    assert_fill_settings_reset(&reopened_after(&[json!({"cancel": true})], 0), "Cancel");
}
