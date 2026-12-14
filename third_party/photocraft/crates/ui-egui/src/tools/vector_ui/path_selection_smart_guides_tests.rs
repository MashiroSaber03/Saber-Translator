//! #19818: while a Path Selection drag moves a shape layer's path and it snaps, the smart guides of that snap go to
//! the host: an edge line from the far end of the target to where the moved outline meets it (an ellipse's anchor,
//! not the corner of its bounds), a canvas centre or edge line over the whole canvas. No line to the path's own start
//! position; Smart Guides off, View › Snap off or Control during the drag draw none, and a saved path snaps with
//! none. Every expected value is derived from the rectangles this file sets up.

use craft::behavior::Axis;
use craft::behavior::geometry::SnapLine;
use egui::Modifiers;
use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;

const W: f64 = 1000.0;
const H: f64 = 800.0;
const A: [f64; 4] = [100.0, 100.0, 300.0, 260.0];
const C: [f64; 4] = [400.0, 100.0, 500.0, 200.0];
const B: [f64; 4] = [600.0, 400.0, 750.0, 520.0];
/// The live ellipse S, on top and active.
const S: [f64; 4] = [150.0, 450.0, 300.0, 600.0];
/// The saved path's rectangle, below S and clear of every layer.
const R: [f64; 4] = [150.0, 640.0, 250.0, 720.0];
const SAVED: &str = "Path 1";

fn pixel_layer(app: &mut PhotocraftApp, name: &str, r: [f64; 4]) {
    app.run("layer.new.layer", json!({"name": name})).unwrap();
    app.run("select.rect", json!({"x": r[0] as i64, "y": r[1] as i64, "width": (r[2] - r[0]) as i64, "height": (r[3] - r[1]) as i64})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
}

/// The issue's test document at 100 %: white Background, pixel layers A, C, B and the live ellipse S on top, active,
/// with Snap on to guides, layers and document bounds, Smart Guides on and Path Selection.
fn test_document() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": W, "height": H, "background": "white"})).unwrap();
    app.sync_views();
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [(W / 2.0) as f32, (H / 2.0) as f32];
    app.ui.views[0].clear_pending();
    pixel_layer(&mut app, "A", A);
    pixel_layer(&mut app, "C", C);
    pixel_layer(&mut app, "B", B);
    app.run("shape.create", json!({"kind": "ellipse", "rect": [S[0], S[1], S[2] - S[0], S[3] - S[1]], "fill": "#2050c0"})).unwrap();
    let s = app.session.active().unwrap().active_layer.unwrap();
    app.sync_views();
    app.ui.extras.snap = true;
    app.ui.extras.guides = true;
    app.ui.view.snap_to.guides = true;
    app.ui.view.snap_to.layers = true;
    app.ui.view.snap_to.document_bounds = true;
    app.ui.view.show.smart_guides = true;
    app.ui.tool = Tool::PathSelection;
    (app, s)
}

fn centre(r: [f64; 4]) -> [f64; 2] {
    [(r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0]
}

/// A drag from `from` by `by`, with `mods` held once the button is down: the snap lines of its last move.
fn drag_lines(app: &mut PhotocraftApp, from: [f64; 2], by: [f64; 2], mods: Modifiers) -> Vec<SnapLine> {
    let to = [from[0] + by[0], from[1] + by[1]];
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, mods);
    let lines = tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, mods).snapped;
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, mods);
    lines
}

fn shape_bounds(app: &PhotocraftApp, id: LayerId) -> [f64; 4] {
    match &app.session.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Shape(sh) => {
            let (x0, y0, x1, y1) = sh.path.control_bounds().unwrap();
            [x0, y0, x1, y1]
        }
        _ => panic!("not a shape layer"),
    }
}

fn line(lines: &[SnapLine], along: Axis, at: f64) -> Option<SnapLine> {
    lines.iter().copied().find(|l| l.along == along && (l.position - at).abs() < 1e-6)
}

/// The drag that puts S's left edge on A's left and its centre on B's bottom: the pointer alone leaves them 4 px and
/// 5 px off.
fn onto_a_and_b(app: &mut PhotocraftApp, mods: Modifiers) -> Vec<SnapLine> {
    drag_lines(app, centre(S), [A[0] - S[0] + 4.0, 0.0], mods)
}

#[test]
fn an_edge_line_runs_from_the_target_to_where_the_outline_meets_it() {
    let (mut app, s) = test_document();
    let lines = onto_a_and_b(&mut app, Modifiers::NONE);
    let b = shape_bounds(&app, s);
    assert_eq!((b[0], (b[1] + b[3]) / 2.0), (A[0], B[3]), "the drag snapped: {b:?}");
    let x = line(&lines, Axis::Y, A[0]).unwrap_or_else(|| panic!("a vertical line at A's left: {lines:?}"));
    let (top, bottom) = x.span.expect("an edge line has a span");
    assert_eq!(top, A[1], "from A's far end");
    // The ellipse meets x=100 only at its left anchor, halfway down: the line ends there, inside S's bounds.
    let anchor_y = (b[1] + b[3]) / 2.0;
    assert!((bottom - anchor_y).abs() < 0.01, "to S's left anchor at y {anchor_y}, not its bounds' bottom {}: {x:?}", b[3]);
}

#[test]
fn the_line_ends_on_the_outline_a_fractional_drag_draws() {
    let (mut app, s) = test_document();
    // 30.4 px down: nothing pulls across, so only x snaps; the outline lands 30 px down, on whole pixels.
    let lines = drag_lines(&mut app, centre(S), [A[0] - S[0] + 4.0, 30.4], Modifiers::NONE);
    let b = shape_bounds(&app, s);
    assert_eq!((b[0], b[1]), (A[0], S[1] + 30.0), "the drag snapped across only: {b:?}");
    let x = line(&lines, Axis::Y, A[0]).unwrap_or_else(|| panic!("a vertical line at A's left: {lines:?}"));
    let anchor_y = (b[1] + b[3]) / 2.0;
    assert!(x.span.is_some_and(|(_, bottom)| (bottom - anchor_y).abs() < 0.01), "to the anchor the release puts at y {anchor_y}: {x:?}");
}

#[test]
fn a_centre_line_runs_from_the_outline_to_the_target_s_far_end() {
    let (mut app, s) = test_document();
    let lines = onto_a_and_b(&mut app, Modifiers::NONE);
    let b = shape_bounds(&app, s);
    let y = line(&lines, Axis::X, B[3]).unwrap_or_else(|| panic!("a horizontal line at B's bottom: {lines:?}"));
    let (left, right) = y.span.expect("a layer line has a span");
    assert!((left - b[0]).abs() < 0.01, "from S's left anchor: {y:?}");
    assert_eq!(right, B[2], "to B's far end");
}

#[test]
fn a_canvas_centre_or_edge_line_runs_over_the_canvas_height() {
    let (mut app, _) = test_document();
    let lines = drag_lines(&mut app, centre(S), [W / 2.0 - 3.0 - centre(S)[0], 0.0], Modifiers::NONE);
    let mid = line(&lines, Axis::Y, W / 2.0).unwrap_or_else(|| panic!("the canvas centre line: {lines:?}"));
    assert!(mid.span.is_none_or(|(lo, hi)| lo <= 0.0 && hi >= H), "{mid:?}");

    let (mut app, _) = test_document();
    let lines = drag_lines(&mut app, centre(S), [W - 4.0 - S[2], 0.0], Modifiers::NONE);
    let edge = line(&lines, Axis::Y, W).unwrap_or_else(|| panic!("the canvas edge line: {lines:?}"));
    assert!(edge.span.is_none_or(|(lo, hi)| lo <= 0.0 && hi >= H), "{edge:?}");
}

#[test]
fn no_line_to_the_path_s_own_start_position() {
    let (mut app, s) = test_document();
    for name in ["A", "C", "B"] {
        let id = app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == name).unwrap().2.id;
        app.run("layer.hideLayers", json!({"layer": id.0})).unwrap();
    }
    app.run("layer.select", json!({"layer": s.0})).unwrap();
    // 3 px left of where it started: its start edges and centre are all within the pull distance.
    let lines = drag_lines(&mut app, centre(S), [-3.0, 0.0], Modifiers::NONE);
    for at in [S[0], S[2], centre(S)[0]] {
        assert!(line(&lines, Axis::Y, at).is_none(), "no line at its start x {at}: {lines:?}");
    }
}

#[test]
fn smart_guides_off_snap_off_or_control_draw_no_lines() {
    let (mut app, s) = test_document();
    app.ui.view.show.smart_guides = false;
    assert!(onto_a_and_b(&mut app, Modifiers::NONE).is_empty(), "Smart Guides off");
    assert_eq!(shape_bounds(&app, s)[0], A[0], "and it still snaps");

    let (mut app, _) = test_document();
    app.ui.extras.snap = false;
    // Even dragged exactly onto A's left.
    assert!(drag_lines(&mut app, centre(S), [A[0] - S[0], 0.0], Modifiers::NONE).is_empty(), "View › Snap off");

    let (mut app, _) = test_document();
    // Control: the command key the window host reports off macOS.
    let suspend = if cfg!(target_os = "macos") { Modifiers::CTRL } else { Modifiers::COMMAND };
    assert!(onto_a_and_b(&mut app, suspend).is_empty(), "Control during the drag");
}

#[test]
fn shift_during_the_drag_keeps_the_line() {
    let (mut app, _) = test_document();
    let lines = onto_a_and_b(&mut app, Modifiers::SHIFT);
    assert!(line(&lines, Axis::Y, A[0]).is_some(), "{lines:?}");
}

#[test]
fn a_saved_path_snaps_with_no_lines() {
    let (mut app, _) = test_document();
    let rect = json!({"subpaths": [{"closed": true, "knots": [[R[0], R[1]], [R[2], R[1]], [R[2], R[3]], [R[0], R[3]]]}]});
    app.run("path.set", json!({"name": SAVED, "path": rect})).unwrap();
    app.ui.selected_path = Some(SAVED.into());
    // A pixel layer active, so the press targets the saved path and not S.
    let a = app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == "A").unwrap().2.id;
    app.run("layer.select", json!({"layer": a.0})).unwrap();
    app.ui.views[0].center = centre(R).map(|v| v as f32);
    app.ui.views[0].clear_pending();
    crate::canvas::testing::shown(&mut app);
    let lines = drag_lines(&mut app, centre(R), [A[0] + 4.0 - R[0], 0.0], Modifiers::NONE);
    let saved = app.session.active().unwrap().doc.paths.iter().find(|p| p.name == SAVED).unwrap().path.control_bounds().unwrap();
    assert_eq!(saved.0, A[0], "the saved path snapped onto A's left");
    assert!(lines.is_empty(), "{lines:?}");
}
