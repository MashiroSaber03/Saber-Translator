//! The Eyedropper's Ctrl press on a colour sampler (#11749): in the reference application a Ctrl+drag that starts on a
//! sampler moves the sampler and leaves the layer alone; off a sampler it is the temporary Move tool ("Move"); a
//! Ctrl+click on a sampler does nothing; and with Ctrl held over a sampler the cursor is the arrow with the sampler
//! target, as the Color Sampler tool shows over one.

use craft::behavior::Cursor;
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{self, ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;

const SAMPLER: [f64; 2] = [200.5, 150.5];
const SAMPLER_TO: [f64; 2] = [240.5, 170.5];
const OFF: [f64; 2] = [100.5, 80.5];

/// A 400 x 300 document with a filled layer above the background, one colour sampler at 200,150 and the Eyedropper.
fn document() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#3366cc"})).unwrap();
    app.run("view.colorSamplers.add", json!({"x": SAMPLER[0], "y": SAMPLER[1]})).unwrap();
    app.ui.tool = Tool::Eyedropper;
    app.sync_views();
    let v = &mut app.ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 150.0];
    v.clear_pending();
    app
}

fn samplers(app: &PhotocraftApp) -> Vec<[f64; 2]> {
    app.session.active().unwrap().color_samplers.clone()
}

fn last_step(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.undo_label().map(str::to_string)
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Move { x: from[0], y: from[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, mods);
    let mid = [(from[0] + to[0]) / 2.0, (from[1] + to[1]) / 2.0];
    tool_event(app, ToolEvent::Move { x: mid[0], y: mid[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, mods);
}

fn hover_cursor(app: &mut PhotocraftApp, at: [f64; 2], mods: Modifiers) -> Option<Cursor> {
    tool_event_response(app, ToolEvent::Move { x: at[0], y: at[1], pressure: 1.0 }, mods).cursor
}

fn near(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1.0 && (a[1] - b[1]).abs() <= 1.0
}

#[test]
fn ctrl_drag_on_a_sampler_moves_the_sampler_not_the_layer() {
    let mut app = document();
    let (step, foreground) = (last_step(&app), app.session.tools.foreground);
    drag(&mut app, SAMPLER, SAMPLER_TO, Modifiers::COMMAND);
    let points = samplers(&app);
    assert_eq!(points.len(), 1, "{points:?}");
    assert!(near(points[0], SAMPLER_TO), "the sampler went where the drag ended: {points:?}");
    assert_eq!(last_step(&app), step, "no Move step: the layer stays");
    assert_eq!(app.session.tools.foreground, foreground, "the drag sampled nothing");
}

#[test]
fn ctrl_drag_off_a_sampler_still_moves_the_layer() {
    let mut app = document();
    drag(&mut app, OFF, [OFF[0] + 30.0, OFF[1] + 10.0], Modifiers::COMMAND);
    assert_eq!(last_step(&app).as_deref(), Some("Move"), "the temporary Move tool took the drag");
    assert!(near(samplers(&app)[0], SAMPLER), "the sampler stayed: {:?}", samplers(&app));
}

#[test]
fn ctrl_click_on_a_sampler_does_nothing() {
    let mut app = document();
    let (step, foreground, before) = (last_step(&app), app.session.tools.foreground, samplers(&app));
    tool_event(&mut app, ToolEvent::Move { x: SAMPLER[0], y: SAMPLER[1], pressure: 1.0 }, Modifiers::COMMAND);
    tool_event(&mut app, ToolEvent::Down { x: SAMPLER[0], y: SAMPLER[1], pressure: 1.0 }, Modifiers::COMMAND);
    tool_event(&mut app, ToolEvent::Up { x: SAMPLER[0], y: SAMPLER[1] }, Modifiers::COMMAND);
    assert_eq!(samplers(&app), before);
    assert_eq!(last_step(&app), step);
    assert_eq!(app.session.tools.foreground, foreground);
}

/// A click on a pixel next to the sampler, still within reach, carries it nowhere: only a drag moves it.
#[test]
fn ctrl_click_next_to_a_sampler_leaves_it_in_place() {
    let mut app = document();
    let before = samplers(&app);
    let beside = [SAMPLER[0] + 2.0, SAMPLER[1]];
    tool_event(&mut app, ToolEvent::Move { x: beside[0], y: beside[1], pressure: 1.0 }, Modifiers::COMMAND);
    tool_event(&mut app, ToolEvent::Down { x: beside[0], y: beside[1], pressure: 1.0 }, Modifiers::COMMAND);
    tool_event(&mut app, ToolEvent::Up { x: beside[0], y: beside[1] }, Modifiers::COMMAND);
    assert_eq!(samplers(&app), before);
}

#[test]
fn ctrl_over_a_sampler_shows_the_sampler_target_and_off_one_the_move_cursor() {
    let mut app = document();
    app.ui.tool = Tool::ColorSampler;
    let target = hover_cursor(&mut app, SAMPLER, Modifiers::NONE);
    assert!(target.is_some());
    app.ui.tool = Tool::Eyedropper;
    let plain = hover_cursor(&mut app, SAMPLER, Modifiers::NONE);
    assert_ne!(plain, target, "without Ctrl the Eyedropper keeps its own cursor over a sampler");
    assert_eq!(hover_cursor(&mut app, SAMPLER, Modifiers::COMMAND), target, "Ctrl over the sampler: the arrow with the target");
    let off = hover_cursor(&mut app, OFF, Modifiers::COMMAND);
    assert_ne!(off, target, "Ctrl off a sampler is the Move tool's");
    assert_ne!(off, plain, "Ctrl off a sampler is the Move tool's, not the Eyedropper's");
}

#[test]
fn the_control_channel_ctrl_drag_moves_the_sampler() {
    let mut app = document();
    let step = last_step(&app);
    let events = json!([
        {"kind": "move", "x": SAMPLER[0], "y": SAMPLER[1]},
        {"kind": "down", "x": SAMPLER[0], "y": SAMPLER[1]},
        {"kind": "move", "x": 220.5, "y": 160.5},
        {"kind": "move", "x": SAMPLER_TO[0], "y": SAMPLER_TO[1]},
        {"kind": "up", "x": SAMPLER_TO[0], "y": SAMPLER_TO[1]},
    ]);
    let reply = testing::control(&mut app, "ui.pointer", json!({"command": true, "events": events}));
    assert_eq!(reply["ok"], true, "{reply}");
    assert!(near(samplers(&app)[0], SAMPLER_TO), "{:?}", samplers(&app));
    assert_eq!(last_step(&app), step, "no Move step");
}
