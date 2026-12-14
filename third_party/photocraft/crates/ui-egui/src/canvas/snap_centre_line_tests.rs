//! #16856: a Move-tool drag that lines a layer's centre up with another layer's centre draws the smart guide from one
//! centre to the other, not across both layers; edge guides still run from the far end of one layer to the far end
//! of the other, and the canvas centre line runs across the whole canvas.

use craft::behavior::Axis;
use craft::behavior::geometry::{SnapKind, SnapLine};
use serde_json::json;

use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// The epic's test document: 1000 x 800, white Background, A red (100,100)-(300,260), C green (400,100)-(500,200)
/// and B blue (600,400)-(750,520) on top and active; the Move tool without Auto-Select, Snap and Smart Guides on, the view fitted
/// (the test window is smaller than the document at 100 %; the 2 px offsets below are within the snap distance at
/// any zoom that fits).
fn test_document() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    for (name, rect, color) in [("A", [100, 100, 200, 160], "#ff0000"), ("C", [400, 100, 100, 100], "#00ff00"), ("B", [600, 400, 150, 120], "#0000ff")] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        app.run("edit.fill", json!({"color": color})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = true;
    app
}

/// Drags B from its centre (675, 460) by `by` and returns the snap lines of the last move.
fn drag_b(app: &mut PhotocraftApp, by: [f64; 2]) -> Vec<SnapLine> {
    let m = egui::Modifiers::NONE;
    let (x, y) = (675.0 + by[0], 460.0 + by[1]);
    tool_event(app, ToolEvent::Down { x: 675.0, y: 460.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: 675.0 + by[0] / 2.0, y: 460.0 + by[1] / 2.0, pressure: 1.0 }, m);
    let lines = tool_event_response(app, ToolEvent::Move { x, y, pressure: 1.0 }, m).snapped;
    tool_event(app, ToolEvent::Up { x, y }, m);
    lines
}

fn vertical(lines: &[SnapLine], x: f64, kind: SnapKind) -> Option<(f64, f64)> {
    lines.iter().find(|l| l.along == Axis::Y && l.position == x && l.kind == kind).and_then(|l| l.span)
}

#[test]
fn a_centre_guide_runs_from_centre_to_centre() {
    let mut app = test_document();
    // B's centre x to 452 (2 px off C's 450) and its top to 500: B spans y 500..620, centre y 560.
    let lines = drag_b(&mut app, [-223.0, 100.0]);
    let (from, to) = vertical(&lines, 450.0, SnapKind::LayerCenter).unwrap_or_else(|| panic!("a centre guide at x=450: {lines:?}"));
    // The drag runs in screen points, so B's centre lands within a rounding error of 560.
    assert!((from - 150.0).abs() < 0.5 && (to - 560.0).abs() < 0.5, "from C's centre to B's centre: {from}..{to}");
}

#[test]
fn an_edge_guide_still_spans_both_layers() {
    let mut app = test_document();
    // B's left to 102 (2 px off A's 100), B still spanning y 400..520.
    let lines = drag_b(&mut app, [-498.0, 0.0]);
    let (from, to) = vertical(&lines, 100.0, SnapKind::LayerEdge).unwrap_or_else(|| panic!("an edge guide at x=100: {lines:?}"));
    assert_eq!((from, to), (100.0, 520.0), "from A's top to B's bottom");
}

#[test]
fn the_canvas_centre_guide_runs_across_the_canvas() {
    let mut app = test_document();
    // B's centre y to 402 (2 px off the canvas centre 400), away from every layer's edge and centre.
    let lines = drag_b(&mut app, [0.0, -58.0]);
    let line = lines.iter().find(|l| l.along == Axis::X && l.position == 400.0 && l.kind == SnapKind::Center);
    let (from, to) = line.and_then(|l| l.span).unwrap_or_else(|| panic!("a canvas centre guide at y=400: {lines:?}"));
    assert!(from <= 0.0 && to >= 1000.0, "across the whole canvas: {from}..{to}");
}
