//! #11803: with View › Snap and Snap To › Document Bounds on, a Perspective Crop box dragged from
//! the pasteboard beyond a canvas corner starts at that corner, and one started within the snap
//! distance of an edge starts on it, already while it is dragged. Snap off, Document Bounds off and
//! clicked corners are as before. The rule lives in the framework's tool; these tests drive it
//! through the app's canvas, which hands it View › Snap To.

use egui::Modifiers;
use serde_json::json;

use super::*;
use crate::canvas::testing::{ToolEvent, tool_event};

/// A small document, so the canvas shows it at 100 % with pasteboard all round; the Perspective
/// Crop tool with Snap and Document Bounds as given.
fn app(snap: bool, document_bounds: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 150})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::PerspectiveCrop;
    app.ui.extras.snap = snap;
    app.ui.view.snap_to.document_bounds = document_bounds;
    app
}

fn press_and_move(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, Modifiers::NONE);
    let mid = [(from[0] + to[0]) / 2.0, (from[1] + to[1]) / 2.0];
    tool_event(app, ToolEvent::Move { x: mid[0], y: mid[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, Modifiers::NONE);
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    press_and_move(app, from, to);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, Modifiers::NONE);
}

fn click(app: &mut PhotocraftApp, p: [f64; 2]) {
    tool_event(app, ToolEvent::Down { x: p[0], y: p[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: p[0], y: p[1] }, Modifiers::NONE);
}

/// Whether the quad's corners are `want` (the drag maps through the view, a fraction of a pixel off).
fn quad_is(app: &PhotocraftApp, want: [[f64; 2]; 4]) -> bool {
    quad(app).is_some_and(|q| q.iter().flatten().zip(want.iter().flatten()).all(|(got, want)| (got - want).abs() < 1e-2))
}

#[test]
fn a_drag_from_the_pasteboard_beyond_a_corner_starts_at_it() {
    let mut app = app(true, true);
    press_and_move(&mut app, [-30.0, -40.0], [150.0, 100.0]);
    assert!(quad_is(&app, [[0.0, 0.0], [150.0, 0.0], [150.0, 100.0], [0.0, 100.0]]), "while dragging: {:?}", quad(&app));
    tool_event(&mut app, ToolEvent::Up { x: 150.0, y: 100.0 }, Modifiers::NONE);
    assert!(quad_is(&app, [[0.0, 0.0], [150.0, 0.0], [150.0, 100.0], [0.0, 100.0]]), "{:?}", quad(&app));
    // The bottom right corner too, from the pasteboard below the image, where the image layer's task bar (#16482)
    // would take the press.
    let mut app = self::app(true, true);
    app.ui.panels.context_task_bar = false;
    drag(&mut app, [240.0, 190.0], [50.0, 40.0]);
    assert!(quad_is(&app, [[50.0, 40.0], [200.0, 40.0], [200.0, 150.0], [50.0, 150.0]]), "{:?}", quad(&app));
}

#[test]
fn a_drag_near_an_edge_starts_on_it_and_one_inside_stays() {
    let mut app = app(true, true);
    drag(&mut app, [2.0, 3.0], [150.0, 100.0]);
    assert!(quad_is(&app, [[0.0, 0.0], [150.0, 0.0], [150.0, 100.0], [0.0, 100.0]]), "{:?}", quad(&app));
    let mut app = self::app(true, true);
    drag(&mut app, [60.0, 50.0], [150.0, 100.0]);
    assert!(quad_is(&app, [[60.0, 50.0], [150.0, 50.0], [150.0, 100.0], [60.0, 100.0]]), "{:?}", quad(&app));
    // Outside on one axis only, beyond the snap distance: the start stays.
    let mut app = self::app(true, true);
    drag(&mut app, [-30.0, 50.0], [150.0, 100.0]);
    assert!(quad_is(&app, [[-30.0, 50.0], [150.0, 50.0], [150.0, 100.0], [-30.0, 100.0]]), "{:?}", quad(&app));
}

#[test]
fn with_snap_or_document_bounds_off_the_drag_starts_where_it_was_pressed() {
    for (snap, bounds) in [(false, true), (true, false)] {
        let mut app = app(snap, bounds);
        drag(&mut app, [-30.0, -40.0], [150.0, 100.0]);
        assert!(quad_is(&app, [[-30.0, -40.0], [150.0, -40.0], [150.0, 100.0], [-30.0, 100.0]]), "snap {snap}, bounds {bounds}: {:?}", quad(&app));
    }
}

#[test]
fn clicked_corners_stay_where_they_were_clicked() {
    let mut app = app(true, true);
    for p in [[-30.0, -30.0], [100.0, 2.0], [180.0, 140.0], [2.0, 120.0]] {
        click(&mut app, p);
    }
    assert!(quad_is(&app, [[-30.0, -30.0], [100.0, 2.0], [180.0, 140.0], [2.0, 120.0]]), "{:?}", quad(&app));
}
