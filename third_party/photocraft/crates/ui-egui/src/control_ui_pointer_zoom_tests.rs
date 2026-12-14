//! #17971: `ui.pointer` drives the Zoom and Hand tools (click step, scrub, marquee, press-and-hold,
//! Alt, Hand pan) through the same canvas tool host path a real pointer uses.

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::state::Tool;

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new(method, params);
    match handle(app, &ctx, &req) {
        Reply::Done(v) => v,
        _ => panic!("{method}: expected an immediate reply"),
    }
}

/// `ui.pointer` through the canvas testing helper: shows the canvas, queues the events, then runs
/// frames until the host is idle (including an event's `wait` rest).
fn pointer(app: &mut PhotocraftApp, params: Value) -> Value {
    crate::canvas::testing::control(app, "ui.pointer", params)
}

/// A 64×64 document at 100 %, Zoom selected; `animated` and Scrubby Zoom match the case.
fn zoom_app(animated: bool, scrubby: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    app.run("prefs.set", json!({"values": {"general.animatedZoom": animated, "tools.zoomClickedPointToCenter": false}})).unwrap();
    app.ui.tool = Tool::Zoom;
    app.ui.tool_options.zoom_in = true;
    app.ui.tool_options.zoom_scrubby = scrubby;
    app.sync_views();
    crate::canvas::testing::shown(&mut app);
    app
}

fn zoom(app: &PhotocraftApp) -> f32 {
    app.ui.views[0].zoom
}

fn center(app: &PhotocraftApp) -> [f32; 2] {
    app.ui.views[0].center
}

/// A down/up at one document point steps one zoom stop about it (100 % → 200 %).
#[test]
fn zoom_click_steps_one_stop() {
    let mut app = zoom_app(false, true);
    assert_eq!(zoom(&app), 1.0);
    let reply = pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16},
            {"kind": "up", "x": 16, "y": 16},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(app.ui.tool, Tool::Zoom);
    assert!((zoom(&app) - 2.0).abs() < 1e-5, "click steps to 200 %: {}", zoom(&app));
}

/// Shift has no Zoom behaviour of its own, so a Shift click, given at the top level or under `modifiers`,
/// steps the same one stop as a plain click (it is accepted, not an error, and does not change the step).
#[test]
fn zoom_shift_click_steps_like_a_plain_click() {
    let plain = {
        let mut app = zoom_app(false, true);
        pointer(&mut app, json!({"tool": "zoom", "events": [{"kind": "down", "x": 16, "y": 16}, {"kind": "up", "x": 16, "y": 16}]}));
        zoom(&app)
    };
    assert!(plain > 1.0, "precondition: the plain click zooms in: {plain}");
    for params in [
        json!({"tool": "zoom", "shift": true, "events": [{"kind": "down", "x": 16, "y": 16}, {"kind": "up", "x": 16, "y": 16}]}),
        json!({"tool": "zoom", "modifiers": {"shift": true}, "events": [{"kind": "down", "x": 16, "y": 16}, {"kind": "up", "x": 16, "y": 16}]}),
    ] {
        let mut app = zoom_app(false, true);
        let reply = pointer(&mut app, params.clone());
        assert_eq!(reply["ok"], true, "{params}: {reply}");
        assert_eq!(app.ui.tool, Tool::Zoom);
        assert!((zoom(&app) - plain).abs() < 1e-5, "{params}: Shift click {} vs plain {plain}", zoom(&app));
    }
}

/// With Scrubby Zoom on, a horizontal drag zooms continuously (right in), counting from the move 12 points out that starts it.
#[test]
fn zoom_scrub_drag_raises_zoom() {
    let mut app = zoom_app(false, true);
    let before = zoom(&app);
    let reply = pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16},
            {"kind": "move", "x": 28, "y": 16},
            {"kind": "move", "x": 128, "y": 16},
            {"kind": "up", "x": 128, "y": 16},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert!(zoom(&app) > before * 1.5, "scrub zooms in: {} -> {}", before, zoom(&app));
}

/// With Scrubby Zoom off, a drag draws a marquee and the release fits that rectangle.
#[test]
fn zoom_marquee_drag_fits_on_release() {
    let mut app = zoom_app(false, false);
    let before = zoom(&app);
    let reply = pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 8, "y": 8},
            {"kind": "move", "x": 40, "y": 40},
            {"kind": "up", "x": 40, "y": 40},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert!(zoom(&app) > before, "marquee release zooms in: {} -> {}", before, zoom(&app));
}

/// Alt on a click steps out one stop (200 % → 100 %).
#[test]
fn zoom_alt_click_steps_out() {
    let mut app = zoom_app(false, true);
    pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16},
            {"kind": "up", "x": 16, "y": 16},
        ]}),
    );
    assert!((zoom(&app) - 2.0).abs() < 1e-5, "precondition 200 %: {}", zoom(&app));
    let reply = pointer(
        &mut app,
        json!({"tool": "zoom", "alt": true, "events": [
            {"kind": "down", "x": 16, "y": 16},
            {"kind": "up", "x": 16, "y": 16},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert!((zoom(&app) - 1.0).abs() < 1e-5, "Alt click steps out to 100 %: {}", zoom(&app));
}

/// A `wait` between down and up (Animated Zoom on) drives press-and-hold zoom in one request.
#[test]
fn zoom_wait_between_events_holds_zoom() {
    let mut app = zoom_app(true, true);
    assert!(app.session.prefs().general.animated_zoom);
    let before = zoom(&app);
    // HoldZoom delay is 0.3 s; rest longer so the hold zooms continuously instead of a one-stop click (2×).
    let reply = pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16},
            {"kind": "wait", "x": 16, "y": 16, "wait": 1.0},
            {"kind": "up", "x": 16, "y": 16},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    // Hold past the delay replaces the click step with continuous zoom.
    assert!(zoom(&app) > before && (zoom(&app) - before * 2.0).abs() > 1e-3, "hold zooms in, not a click step: {} -> {}", before, zoom(&app));
}

/// `wait` on the down event rests while the button is held (same hold path).
#[test]
fn zoom_wait_on_down_holds_zoom() {
    let mut app = zoom_app(true, true);
    let before = zoom(&app);
    let reply = pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16, "wait": 1.0},
            {"kind": "up", "x": 16, "y": 16},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert!(zoom(&app) > before && (zoom(&app) - before * 2.0).abs() > 1e-3, "wait on down holds, not a click step: {} -> {}", before, zoom(&app));
}

/// A Hand tool drag pans the view over `ui.pointer`.
#[test]
fn hand_drag_pans_the_view() {
    let mut app = zoom_app(false, true);
    // Start above 100 % so there is room to pan.
    pointer(
        &mut app,
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16},
            {"kind": "up", "x": 16, "y": 16},
        ]}),
    );
    let before = center(&app);
    let reply = pointer(
        &mut app,
        json!({"tool": "hand", "events": [
            {"kind": "down", "x": 32, "y": 32},
            {"kind": "move", "x": 10, "y": 32},
            {"kind": "up", "x": 10, "y": 32},
        ]}),
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(app.ui.tool, Tool::Hand);
    assert_ne!(center(&app), before, "Hand drag moves the view centre: {before:?} -> {:?}", center(&app));
}

/// An out-of-range `wait` is refused before any event is queued.
#[test]
fn pointer_rejects_wait_outside_range() {
    let mut app = zoom_app(false, true);
    let before = zoom(&app);
    let reply = call(
        &mut app,
        "ui.pointer",
        json!({"tool": "zoom", "events": [
            {"kind": "down", "x": 16, "y": 16, "wait": 11},
        ]}),
    );
    assert_eq!(reply["ok"], false, "{reply}");
    let error = reply["error"].as_str().unwrap_or_default();
    assert!(error.contains("wait"), "{error}");
    assert_eq!(zoom(&app), before, "a refused call changes nothing");
}
