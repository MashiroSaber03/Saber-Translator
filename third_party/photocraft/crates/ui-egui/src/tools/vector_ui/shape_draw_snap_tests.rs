//! #16864: a shape drawn with the Rectangle tool does not snap its corners to other layers' edges or centres, as in
//! the reference application, and draws no smart guides; guides and the grid keep snapping it.

use craft::behavior::geometry::SnapLine;
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;

/// The measured test document: 1000 × 800 with layers A (100,100 to 300,260), C (400,100 to 500,200) and B
/// (600,400 to 750,520, top and active), fitted in the window, with Snap, Snap To › Layers and Smart Guides on and the Rectangle
/// tool picked.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    crate::canvas::testing::open_fitted(&mut app);
    for (name, [x, y, width, height]) in [("A", [100, 100, 200, 160]), ("C", [400, 100, 100, 100]), ("B", [600, 400, 150, 120])] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.extras.snap = true;
    app.ui.view.snap_to.layers = true;
    app.ui.view.show.smart_guides = true;
    app.ui.tool = Tool::Rectangle;
    app
}

/// A Rectangle drag from `from` to `to`; the snap lines the tool host reported while it moved.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) -> Vec<SnapLine> {
    let m = Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    let mut lines = tool_event_response(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, m).snapped;
    lines.extend(tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m).snapped);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
    lines
}

/// The drawn shape layer's live rectangle as `[x0, y0, x1, y1]`.
fn drawn_box(app: &mut PhotocraftApp) -> [f64; 4] {
    let id = app.session.active().unwrap().active_layer.unwrap();
    let info = app.session.execute("shape.info", json!({"layer": id.0})).unwrap();
    let [x, y, w, h]: [f64; 4] = serde_json::from_value(info["live"]["rect"].clone()).unwrap_or_else(|_| panic!("a live rectangle: {}", info["live"]));
    [x, y, x + w, y + h]
}

/// The measured drag 4 px inside A's left edge to 3 px inside its right edge keeps its corners where they were
/// dropped, and no smart guide shows while it is drawn.
#[test]
fn a_drawn_shape_stays_off_other_layers_edges() {
    let mut app = app();
    let lines = drag(&mut app, [104.0, 300.0], [298.0, 387.0]);
    assert_eq!(drawn_box(&mut app), [104.0, 300.0, 298.0, 387.0], "the corners stay where they were dropped");
    assert!(lines.iter().all(|l| !l.kind.is_smart()), "no smart guides while drawing: {lines:?}");
}

/// A corner 3 px from layer C's centre line stays put too.
#[test]
fn a_drawn_shape_stays_off_other_layers_centres() {
    let mut app = app();
    drag(&mut app, [420.0, 300.0], [453.0, 380.0]);
    assert_eq!(drawn_box(&mut app), [420.0, 300.0, 453.0, 380.0], "C's centre at x 450 does not pull the corner");
}

/// A guide still pulls a corner within reach onto it.
#[test]
fn a_drawn_shape_still_snaps_to_a_guide() {
    let mut app = app();
    app.run("view.newGuide", json!({"orientation": "vertical", "position": 650})).unwrap();
    drag(&mut app, [520.0, 600.0], [646.0, 703.0]);
    assert_eq!(drawn_box(&mut app), [520.0, 600.0, 650.0, 703.0], "the right edge snaps to the guide");
}

/// The grid still pulls the corners onto its lines.
#[test]
fn a_drawn_shape_still_snaps_to_the_grid() {
    let mut app = app();
    app.run("prefs.set", json!({"path": "guidesGridAndSlices", "value": {"gridUnit": "pixels", "gridlineEvery": 50, "subdivisions": 1}})).unwrap();
    app.ui.extras.grid = true;
    app.ui.view.snap_to.grid = true;
    drag(&mut app, [503.0, 603.0], [646.0, 703.0]);
    assert_eq!(drawn_box(&mut app), [500.0, 600.0, 650.0, 700.0], "every corner snaps to the 50 px grid");
}
