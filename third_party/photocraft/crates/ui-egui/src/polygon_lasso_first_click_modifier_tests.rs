//! Polygonal Lasso through the real canvas: Shift or Alt held since the first click only sets the operation (#18115).
//! Until the key is released and pressed again, Shift doesn't snap and an Alt drag doesn't draw freehand; the
//! operation the first click chose stays for the whole outline.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A 500 x 400 document with the selection `rect` (x, y, width, height) and the Polygonal Lasso.
fn polygon_app(rect: [u32; 4]) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 500, "height": 400, "background": "transparent"})).unwrap();
    app.sync_views();
    app.run("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::PolygonLasso;
    app
}

fn down(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
}

/// A pointer move: a drag with the button down, a hover with it up.
fn moved(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, m);
}

fn up(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Up { x, y }, m);
}

fn click(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    down(app, x, y, m);
    up(app, x, y, m);
}

/// Whether document pixel `(x, y)` ended up selected.
fn selected(app: &PhotocraftApp, x: i32, y: i32) -> bool {
    app.session.active().unwrap().doc.selection.as_ref().is_some_and(|s| s.sample_channel(x, y, 0) > 0.5)
}

/// Shift down at the first click (Add) and still down at the second: the vertex stays where it was clicked. Released
/// and pressed again, Shift snaps the next vertex, and the outline is still added.
#[test]
fn a_shift_held_since_the_first_click_does_not_snap_until_pressed_again() {
    let mut app = polygon_app([0, 0, 50, 50]);
    click(&mut app, 300.0, 350.0, Modifiers::SHIFT);
    click(&mut app, 450.0, 380.0, Modifiers::SHIFT);
    moved(&mut app, 460.0, 300.0, Modifiers::NONE);
    click(&mut app, 470.0, 200.0, Modifiers::SHIFT);
    click(&mut app, 300.0, 350.0, Modifiers::NONE);
    assert!(!app.canvas_tools.selection.outline_open(), "a click on the start closes");
    assert!(selected(&app, 440, 372), "the second vertex is where it was clicked, not snapped to the first's row");
    assert!(!selected(&app, 460, 215), "after a new press Shift puts the third vertex above the second");
    assert!(selected(&app, 25, 25), "the outline is added to the selection");
}

/// Alt down at the first click (Subtract) and still down through a later drag: the drag ends in a straight segment to
/// the release. Released and pressed again, an Alt drag draws freehand, and the outline still subtracts.
#[test]
fn an_alt_held_since_the_first_click_does_not_draw_freehand_until_pressed_again() {
    let mut app = polygon_app([0, 0, 500, 400]);
    click(&mut app, 100.0, 100.0, Modifiers::ALT);
    down(&mut app, 300.0, 100.0, Modifiers::ALT);
    moved(&mut app, 400.0, 200.0, Modifiers::ALT);
    up(&mut app, 300.0, 300.0, Modifiers::ALT);
    moved(&mut app, 250.0, 300.0, Modifiers::NONE);
    down(&mut app, 200.0, 300.0, Modifiers::ALT);
    moved(&mut app, 150.0, 390.0, Modifiers::ALT);
    moved(&mut app, 100.0, 300.0, Modifiers::ALT);
    up(&mut app, 100.0, 300.0, Modifiers::ALT);
    click(&mut app, 100.0, 100.0, Modifiers::NONE);
    assert!(!app.canvas_tools.selection.outline_open(), "a click on the start closes");
    assert!(selected(&app, 280, 150), "no freehand trail via the drag's path: the segment goes straight to the release");
    assert!(!selected(&app, 150, 350), "after a new press the Alt drag draws freehand");
    assert!(!selected(&app, 150, 250), "the outline subtracts from the selection");
    assert!(selected(&app, 450, 50), "outside the outline the selection stays");
}
