//! #19817: a Path Selection drag snaps the moved path's bounds (edges and centres) to other layers, the canvas and
//! guides, as a layer move does, for a live shape's path and for a saved path. Control or View › Snap off gives the
//! pointer's own offset; Smart Guides off still snaps. The dragged shape is no target of its own drag. Every expected
//! value is derived from the rectangles this file sets up.

use egui::Modifiers;
use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use super::path_ops::path_selection_preview;
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const W: f64 = 1000.0;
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
fn app_with(shape: serde_json::Value) -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": W, "height": 800, "background": "white"})).unwrap();
    app.sync_views();
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [500.0, 400.0];
    app.ui.views[0].clear_pending();
    pixel_layer(&mut app, "A", A);
    pixel_layer(&mut app, "C", C);
    pixel_layer(&mut app, "B", B);
    app.run("shape.create", shape).unwrap();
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

fn ellipse_app() -> (Box<PhotocraftApp>, LayerId) {
    app_with(json!({"kind": "ellipse", "rect": [S[0], S[1], S[2] - S[0], S[3] - S[1]], "fill": "#2050c0"}))
}

/// Pans the view so the press at `from` shows at the canvas's left edge: a long drag to the right then stays inside
/// the window and starts no auto-scroll.
fn press_at_left(app: &mut PhotocraftApp, from: [f64; 2], travel: f64) {
    crate::canvas::testing::clear_of_dialogs(app, from);
    let width = crate::canvas::testing::view(app).map(|v| f64::from(v.rect.width()));
    // The press sits 40 px in from the left edge; the pointer stays a few pixels inside the right one.
    assert!(width.is_some_and(|w| w > 40.0 + travel + 16.0), "the canvas is wide enough for a {travel} px drag: {width:?}");
}

/// The suspend key: Control, which the window host reports as the command key off macOS.
fn suspend_key() -> Modifiers {
    if cfg!(target_os = "macos") { Modifiers::CTRL } else { Modifiers::COMMAND }
}

fn centre(r: [f64; 4]) -> [f64; 2] {
    [(r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0]
}

fn press_and_move(app: &mut PhotocraftApp, from: [f64; 2], by: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, Modifiers::NONE);
    let to = [from[0] + by[0], from[1] + by[1]];
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, mods);
}

/// A drag from `from` by `by`, with `mods` held once the button is down.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], by: [f64; 2], mods: Modifiers) {
    press_and_move(app, from, by, mods);
    tool_event(app, ToolEvent::Up { x: from[0] + by[0], y: from[1] + by[1] }, mods);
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

fn saved_bounds(app: &PhotocraftApp) -> [f64; 4] {
    let (x0, y0, x1, y1) = app.session.active().unwrap().doc.paths.iter().find(|p| p.name == SAVED).unwrap().path.control_bounds().unwrap();
    [x0, y0, x1, y1]
}

/// The left edge of S after S's path is dragged by `dx`, with `mods` held during the drag.
fn left_after(app: &mut PhotocraftApp, s: LayerId, dx: f64, mods: Modifiers) -> f64 {
    drag(app, centre(S), [dx, 0.0], mods);
    shape_bounds(app, s)[0]
}

#[test]
fn a_drag_snaps_the_left_edge_and_the_centre_in_one_move() {
    let (mut app, s) = ellipse_app();
    // The pointer alone leaves the left edge 4 px right of A's left and the centre 5 px below B's bottom.
    let b = {
        drag(&mut app, centre(S), [A[0] - S[0] + 4.0, 0.0], Modifiers::NONE);
        shape_bounds(&app, s)
    };
    assert_eq!(b[0], A[0], "the left edge lands on A's left: {b:?}");
    assert_eq!((b[1] + b[3]) / 2.0, B[3], "the centre lands on B's bottom in the same drag: {b:?}");
    assert_eq!([b[2] - b[0], b[3] - b[1]], [S[2] - S[0], S[3] - S[1]], "the move keeps the size");
}

#[test]
fn a_drag_snaps_to_the_canvas_centre_and_edge() {
    let (mut app, s) = ellipse_app();
    drag(&mut app, centre(S), [W / 2.0 - 3.0 - centre(S)[0], 0.0], Modifiers::NONE);
    let b = shape_bounds(&app, s);
    assert_eq!((b[0] + b[2]) / 2.0, W / 2.0, "the centre lands on the canvas centre: {b:?}");

    let (mut app, s) = ellipse_app();
    press_at_left(&mut app, centre(S), W - 4.0 - S[2]);
    drag(&mut app, centre(S), [W - 4.0 - S[2], 0.0], Modifiers::NONE);
    assert_eq!(shape_bounds(&app, s)[2], W, "the right edge lands on the canvas edge");
}

#[test]
fn a_drag_snaps_to_a_guide() {
    let (mut app, s) = ellipse_app();
    // Clear of every other edge and centre: the nearest, B's left and centre, are 36 px from S's edges there.
    let guide = 560.0;
    app.run("view.newGuide", json!({"orientation": "vertical", "position": guide})).unwrap();
    assert_eq!(left_after(&mut app, s, guide + 4.0 - S[0], Modifiers::NONE), guide);
}

#[test]
fn the_pull_reaches_as_far_as_a_layer_move() {
    let (mut app, s) = ellipse_app();
    assert_eq!(left_after(&mut app, s, A[0] + 7.0 - S[0], Modifiers::NONE), A[0], "7 px off snaps");
    let (mut app, s) = ellipse_app();
    let far = A[0] + 9.0;
    assert_eq!(left_after(&mut app, s, far - S[0], Modifiers::NONE), far, "beyond the pull distance the path stays put");
}

#[test]
fn control_or_snap_off_gives_the_raw_offset_and_smart_guides_off_still_snaps() {
    let raw = A[0] + 4.0;
    let (mut app, s) = ellipse_app();
    assert_eq!(left_after(&mut app, s, raw - S[0], suspend_key()), raw, "Control held during the drag");

    let (mut app, s) = ellipse_app();
    app.ui.extras.snap = false;
    assert_eq!(left_after(&mut app, s, raw - S[0], Modifiers::NONE), raw, "View › Snap off");

    let (mut app, s) = ellipse_app();
    app.ui.view.show.smart_guides = false;
    assert_eq!(left_after(&mut app, s, raw - S[0], Modifiers::NONE), A[0], "Smart Guides off still snaps");
}

#[test]
fn the_dragged_shape_is_no_target_of_its_own_drag() {
    let (mut app, s) = ellipse_app();
    // With A, C and B hidden nothing else is near S's own edges and centres.
    for name in ["A", "C", "B"] {
        let id = app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == name).unwrap().2.id;
        app.run("layer.hideLayers", json!({"layer": id.0})).unwrap();
    }
    app.run("layer.select", json!({"layer": s.0})).unwrap();
    // 3 px from where it started: its own start edge would pull it back.
    assert_eq!(left_after(&mut app, s, -3.0, Modifiers::NONE), S[0] - 3.0);
}

#[test]
fn a_drag_snapped_back_to_its_start_leaves_no_history_step() {
    let (mut app, s) = ellipse_app();
    let steps = |app: &PhotocraftApp| app.session.active().unwrap().history.entries().len();
    // B hidden, so nothing pulls S's centre down to B's bottom.
    let b = app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == "B").unwrap().2.id;
    app.run("layer.hideLayers", json!({"layer": b.0})).unwrap();
    app.run("layer.select", json!({"layer": s.0})).unwrap();
    let n = steps(&app);
    // S's right edge starts on A's right: 3 px off it, A's right pulls the path back to where it started.
    assert_eq!(left_after(&mut app, s, -3.0, Modifiers::NONE), S[0], "the path is back at its start");
    assert_eq!(steps(&app), n, "a move of nothing is no History step");
}

#[test]
fn the_outline_shown_during_the_drag_is_where_the_release_puts_it() {
    let (mut app, s) = ellipse_app();
    press_and_move(&mut app, centre(S), [A[0] + 4.0 - S[0], 0.0], Modifiers::NONE);
    let (_, shown) = path_selection_preview(&app, &app.session.active().unwrap().doc).expect("the drag shows its outline");
    assert_eq!(shown.control_bounds().map(|b| b.0), Some(A[0]), "the outline follows the snap during the drag");
    tool_event(&mut app, ToolEvent::Up { x: centre(S)[0] + A[0] + 4.0 - S[0], y: centre(S)[1] }, Modifiers::NONE);
    assert_eq!(shape_bounds(&app, s)[0], A[0]);
}

#[test]
fn a_saved_path_snaps_the_same_way() {
    let (mut app, s) = ellipse_app();
    let rect = json!({"subpaths": [{"closed": true, "knots": [[R[0], R[1]], [R[2], R[1]], [R[2], R[3]], [R[0], R[3]]]}]});
    app.run("path.set", json!({"name": SAVED, "path": rect})).unwrap();
    app.ui.selected_path = Some(SAVED.into());
    // A pixel layer active, so the press targets the saved path and not S.
    let a = app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == "A").unwrap().2.id;
    app.run("layer.select", json!({"layer": a.0})).unwrap();
    let before = shape_bounds(&app, s);
    app.ui.views[0].center = centre(R).map(|v| v as f32);
    app.ui.views[0].clear_pending();
    crate::canvas::testing::shown(&mut app);
    drag(&mut app, centre(R), [A[0] + 4.0 - R[0], 0.0], Modifiers::NONE);
    let w = R[2] - R[0];
    assert_eq!(saved_bounds(&app), [A[0], R[1], A[0] + w, R[3]], "the saved path's left lands on A's left");
    assert_eq!(shape_bounds(&app, s), before, "the shape stays");
}

#[test]
fn the_work_path_keeps_the_raw_offset() {
    // Not measured: a Work Path that was never saved keeps today's unsnapped move.
    let (mut app, _) = ellipse_app();
    let rect = json!({"subpaths": [{"closed": true, "knots": [[R[0], R[1]], [R[2], R[1]], [R[2], R[3]], [R[0], R[3]]]}]});
    app.run("path.set", json!({"name": "work", "path": rect})).unwrap();
    app.ui.selected_path = Some("work".into());
    let a = app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.name == "A").unwrap().2.id;
    app.run("layer.select", json!({"layer": a.0})).unwrap();
    app.ui.views[0].center = centre(R).map(|v| v as f32);
    app.ui.views[0].clear_pending();
    crate::canvas::testing::shown(&mut app);
    let raw = A[0] + 4.0;
    drag(&mut app, centre(R), [raw - R[0], 0.0], Modifiers::NONE);
    let (x0, ..) = app.session.active().unwrap().doc.work_path.as_ref().unwrap().control_bounds().unwrap();
    assert_eq!(x0, raw);
}

#[test]
fn a_shape_with_align_edges_keeps_the_raw_offset() {
    // Not measured: Align Edges keeps today's unsnapped move.
    let (mut app, s) = app_with(json!({"kind": "ellipse", "rect": [S[0], S[1], S[2] - S[0], S[3] - S[1]], "fill": "#2050c0", "useAlignedRendering": true}));
    let raw = A[0] + 4.0;
    assert_eq!(left_after(&mut app, s, raw - S[0], Modifiers::NONE), raw);
}
