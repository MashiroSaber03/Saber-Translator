//! #19821: a Direct Selection anchor drag snaps to guides only, as in the reference application: layer edges, layer
//! centres (its own layer's too), the document's bounds and the selection no longer pull it, and no smart guide is
//! drawn. A guide still pulls it; handles, the grid and the other path tools keep today's behaviour.

use craft::behavior::geometry::SnapLine;
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::dialogs::alerts;
use crate::dialogs::live_shape_prompt::LiveShapeAsk;
use crate::state::Tool;

/// The measured test document: 1000 × 800 with pixel layers A (100,100 to 300,260), C (400,100 to 500,200) and B
/// (600,400 to 750,520), fitted in the window, with Snap, Snap To › Layers and Smart Guides on and Direct Selection
/// picked.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    for (name, [x, y, width, height]) in [("A", [100, 100, 200, 160]), ("C", [400, 100, 100, 100]), ("B", [600, 400, 150, 120])] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.extras.snap = true;
    app.ui.view.snap_to.layers = true;
    app.ui.view.show.smart_guides = true;
    app.ui.tool = Tool::DirectSelection;
    app
}

/// [`app`] with the measured shape layer S on top and active: a live ellipse 150,450 to 300,600.
fn with_live_ellipse() -> (Box<PhotocraftApp>, u64) {
    let mut app = app();
    let shape = app.run("shape.create", json!({"kind": "ellipse", "rect": [150, 450, 150, 150], "fill": "#000000"})).unwrap()["layer"].as_u64().unwrap();
    (app, shape)
}

/// [`app`] with a square work path whose left side runs down x = `x` from y 300 to 360.
fn with_work_path(x: f64) -> Box<PhotocraftApp> {
    let mut app = app();
    let path = json!({"subpaths": [{"closed": true, "knots": [[x, 300.0], [x + 60.0, 300.0], [x + 60.0, 360.0], [x, 360.0]]}]});
    app.run("path.set", json!({"name": "work", "path": path})).unwrap();
    app
}

/// A Direct Selection drag from `from` to `to`; the snap lines the tool host reported while it moved. The pointer
/// passes 30 px below `to` first, so a drag of a few pixels gets past the drag threshold.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) -> Vec<SnapLine> {
    let m = Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    let mut lines = tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1] + 30.0, pressure: 1.0 }, m).snapped;
    lines.extend(tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m).snapped);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
    lines
}

/// Answers the live-shape question the release asked with Yes.
fn answer_yes(app: &mut PhotocraftApp) {
    let id = alerts::prompt_tagged::<LiveShapeAsk>(app).expect("the drag of a live shape's anchor asks first");
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(app, &ctx, id).unwrap();
}

/// The anchors of `shape`'s path, document points.
fn shape_anchors(app: &mut PhotocraftApp, shape: u64) -> Vec<[f64; 2]> {
    let info = app.run("shape.info", json!({"layer": shape})).unwrap();
    serde_json::from_value::<Vec<serde_json::Value>>(info["path"]["subpaths"][0]["knots"].clone())
        .unwrap()
        .iter()
        .map(|k| serde_json::from_value(k["anchor"].clone()).unwrap())
        .collect()
}

/// The work path's anchor `k`.
fn work_anchor(app: &PhotocraftApp, k: usize) -> [f64; 2] {
    let p = app.session.active().unwrap().doc.work_path.as_ref().unwrap().subpaths[0].knots[k].anchor;
    [p.x, p.y]
}

/// Whether `a` is `b`, up to the view's `f32` mapping of a pointer to document pixels.
fn at(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-2 && (a[1] - b[1]).abs() < 1e-2
}

/// The measured drag: S's left anchor (150,525) by (−46,+3) ends at (104,528), off A's left edge at x 100 and off S's
/// own centre at y 525, and no smart guide shows while it moves.
#[test]
fn a_live_shapes_anchor_stays_off_layer_edges_and_its_own_centre() {
    let (mut app, shape) = with_live_ellipse();
    let lines = drag(&mut app, [150.0, 525.0], [104.0, 528.0]);
    answer_yes(&mut app);
    let anchors = shape_anchors(&mut app, shape);
    assert!(anchors.iter().any(|a| at(*a, [104.0, 528.0])), "the anchor ends where it was dropped: {anchors:?}");
    assert!(lines.iter().all(|l| !l.kind.is_smart()), "no smart guides while the anchor moves: {lines:?}");
}

/// An anchor 4 px right of a vertical guide, dragged 3 px left, lands on the guide.
#[test]
fn an_anchor_still_snaps_to_a_guide() {
    let mut app = with_work_path(104.0);
    app.run("view.newGuide", json!({"orientation": "vertical", "position": 100})).unwrap();
    drag(&mut app, [104.0, 300.0], [101.0, 300.0]);
    assert!(at(work_anchor(&app, 0), [100.0, 300.0]), "the guide pulls the anchor onto it: {:?}", work_anchor(&app, 0));
}

/// Without the guide, an anchor at 105 dragged 3 px left stops at 102: A's left edge at 100 does not pull it.
#[test]
fn an_anchor_stays_off_a_layers_edge_without_a_guide() {
    let mut app = with_work_path(105.0);
    drag(&mut app, [105.0, 300.0], [102.0, 300.0]);
    assert!(at(work_anchor(&app, 0), [102.0, 300.0]), "the anchor ends where it was dropped: {:?}", work_anchor(&app, 0));
}
