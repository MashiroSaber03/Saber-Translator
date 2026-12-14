//! #17522: Escape during a Gradient mode drag ends the drag and keeps the fill, as in the reference application. A new
//! fill keeps the geometry of the move that started the drag; a redrawn fill keeps the geometry at the moment of
//! Escape. Either is one History step, and later moves and the release change nothing. Escape before the drag has
//! started, and Escape in Classic mode, make nothing.

use egui::{Key, Modifiers};
use photocraft_doc::{Layer, LayerId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{key, move_to, press, release};
use crate::state::Tool;

const A: [f64; 2] = [40.0, 60.0];
/// The first move, which starts the drag.
const M: [f64; 2] = [80.0, 70.0];
const B: [f64; 2] = [160.0, 100.0];
/// Where the pointer goes after Escape.
const C: [f64; 2] = [180.0, 30.0];

/// A 200×150 document with the Gradient tool in Classic or Gradient (fill layer) mode.
fn app(classic: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 150})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = classic;
    app.ui.extras.snap = false;
    app
}

/// [`app`] in Gradient mode with a Gradient Fill layer drawn from `[20, 20]` to `[60, 20]` and active.
fn app_with_fill() -> Box<PhotocraftApp> {
    let mut app = app(false);
    let made = app.session.execute("gradient.fill.create", json!({"from": [20, 20], "to": [60, 20]})).unwrap();
    app.session.select_layer(LayerId(made["layer"].as_u64().unwrap())).unwrap();
    app.sync_views();
    app
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn newest(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.entries().pop()
}

/// The document's layers, top to bottom, with their ids left out: ids are numbered across the process, so two
/// documents made the same way get different ones.
fn layers(app: &PhotocraftApp) -> Vec<Layer> {
    let mut layers: Vec<Layer> = app.session.active().unwrap().doc.layers.iter().cloned().collect();
    for layer in &mut layers {
        layer.id = LayerId(0);
    }
    layers
}

/// The left button down at `from`, moved through `path`, still held.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], path: &[[f64; 2]]) {
    press(app, from, Modifiers::NONE);
    for &at in path {
        move_to(app, at, Modifiers::NONE);
    }
}

/// Escape, then the pointer moved on to C and released there.
fn escape_then_release_at_c(app: &mut PhotocraftApp) {
    key(app, Key::Escape, Modifiers::NONE);
    move_to(app, C, Modifiers::NONE);
    release(app, C, Modifiers::NONE);
}

/// The layers and newest step that a plain drag `from` through `path`, released at its last point, makes on `fresh`.
fn released(mut fresh: Box<PhotocraftApp>, from: [f64; 2], path: &[[f64; 2]]) -> (Vec<Layer>, Option<String>) {
    drag(&mut fresh, from, path);
    release(&mut fresh, *path.last().unwrap(), Modifiers::NONE);
    (layers(&fresh), newest(&fresh))
}

#[test]
fn escape_keeps_a_new_fill_with_the_geometry_of_the_move_that_started_the_drag() {
    let mut app = app(false);
    let before = steps(&app);
    drag(&mut app, A, &[M, B]);
    escape_then_release_at_c(&mut app);
    assert_eq!(steps(&app), before + 1, "one History step");
    let (reference, step) = released(self::app(false), A, &[M]);
    assert_eq!(newest(&app), step, "the step a release at the first move makes");
    assert!(layers(&app) == reference, "the fill a drag released at the first move makes");
    assert!(layers(&app) != released(self::app(false), A, &[M, B]).0, "not the fill at the moment of Escape");
}

#[test]
fn escape_keeps_a_redrawn_fill_with_the_geometry_at_the_moment_of_escape() {
    // Pressed away from the fill's handles at 20,20 and 60,20, which the canvas body would take.
    let from = [100.0, 40.0];
    let mut app = app_with_fill();
    let before = steps(&app);
    drag(&mut app, from, &[M, B]);
    escape_then_release_at_c(&mut app);
    assert_eq!(steps(&app), before + 1, "one History step");
    let (reference, step) = released(app_with_fill(), from, &[M, B]);
    assert_eq!(newest(&app), step, "the step a redraw released at B makes");
    assert!(layers(&app) == reference, "the fill a redraw released at B makes");
}

#[test]
fn escape_before_the_drag_starts_or_in_classic_mode_makes_nothing() {
    // A move of under the drag threshold has not started the drag.
    let near = [A[0] + 1.0, A[1]];
    for (classic, path) in [(false, vec![near]), (true, vec![M, B])] {
        let mut app = app(classic);
        let (before, shown) = (steps(&app), layers(&app));
        drag(&mut app, A, &path);
        escape_then_release_at_c(&mut app);
        assert_eq!(steps(&app), before, "no step (classic: {classic})");
        assert!(layers(&app) == shown, "the document is unchanged (classic: {classic})");
    }
}
