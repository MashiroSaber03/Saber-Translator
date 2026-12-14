//! #12830: a Freeform Pen stroke closes only when it is released within 3 screen px of its start
//! on each axis, as in Photoshop. Other zoom levels keep the screen-based scaling.

use egui::Modifiers;
use photocraft_doc::vector::Subpath;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;
use craft::draw::ui::VectorMode;

/// The measured document: 800 × 600 px with the Freeform Pen in Path mode at `zoom`.
fn app(zoom: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.sync_views();
    // A window the 800 × 600 document fits in at every zoom the cases use.
    crate::canvas::testing::window(&mut app, egui::vec2(2600.0, 2000.0));
    app.ui.views[0].zoom = zoom;
    // The view keeps this zoom: a pending fit would show the document at the window's fit.
    app.ui.views[0].clear_pending();
    app.ui.tool = Tool::FreeformPen;
    app.ui.tool_options.vector_mode = VectorMode::Path;
    app
}

/// The measured stroke: a circle around (600, 300) of radius 100 from (700, 300) in 60 moves,
/// released `off` document px from its start. Returns the stroke's subpath.
fn circle(app: &mut PhotocraftApp, off: [f64; 2]) -> Subpath {
    let mods = Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: 700.0, y: 300.0, pressure: 1.0 }, mods);
    for i in 1..60 {
        let a = std::f64::consts::TAU * f64::from(i) / 60.0;
        tool_event(app, ToolEvent::Move { x: 600.0 + 100.0 * a.cos(), y: 300.0 + 100.0 * a.sin(), pressure: 1.0 }, mods);
    }
    let [x, y] = [700.0 + off[0], 300.0 + off[1]];
    tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x, y }, mods);
    let st = app.session.active().unwrap();
    assert_eq!(st.history.undo_label(), Some("Freeform Pen"), "one History step");
    st.doc.work_path.as_ref().unwrap().subpaths.last().unwrap().clone()
}

/// The measured cases at 100 %: within ±3 px on each axis (a square) closes, 4 px off does not.
#[test]
fn at_100_percent_a_release_within_3_px_on_each_axis_closes_the_circle() {
    let mut app = app(1.0);
    let start = app.session.active().unwrap();
    assert!(start.doc.work_path.is_none());
    let steps = start.history.past_len();
    let inside = [[0.0, 0.0], [3.0, 0.0], [0.0, -3.0], [3.0, 3.0], [-3.0, 3.0]];
    let outside = [[4.0, 0.0], [0.0, 4.0], [5.0, 0.0], [4.0, 4.0], [5.0, 3.0], [-4.0, 0.0]];

    for (closed, offsets) in [(true, inside.as_slice()), (false, outside.as_slice())] {
        for &off in offsets {
            assert_eq!(circle(&mut app, off).closed, closed, "released {off:?} off the start");
            assert_eq!(app.session.active().unwrap().history.past_len(), steps + 1);
            assert!(app.session.undo());

            let restored = app.session.active().unwrap();
            assert!(restored.doc.work_path.is_none(), "{off:?}: undo restores the empty canvas path");
            assert_eq!(restored.history.past_len(), steps);
        }
    }
}

/// Not measured: a trace with ⌥-clicked straight segments closes like a freehand one. It ends in
/// a freehand run released near the start: an ⌥-click there would be the outline's own grab.
#[test]
fn a_trace_with_straight_segments_closes_within_the_same_box() {
    for (off, closed) in [([3.0, 3.0], true), ([4.0, 0.0], false)] {
        let mut app = app(1.0);
        for [x, y] in [[100.0, 100.0], [300.0, 100.0], [300.0, 300.0]] {
            tool_event(&mut app, ToolEvent::Down { x, y, pressure: 1.0 }, Modifiers::ALT);
            tool_event(&mut app, ToolEvent::Up { x, y }, Modifiers::ALT);
        }
        tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 300.0, pressure: 1.0 }, Modifiers::ALT);
        let end = [100.0 + off[0], 100.0 + off[1]];
        for i in 1..=10 {
            let y = 300.0 + (end[1] - 300.0) * f64::from(i) / 10.0;
            tool_event(&mut app, ToolEvent::Move { x: 100.0 + off[0] * f64::from(i) / 10.0, y, pressure: 1.0 }, Modifiers::ALT);
        }
        tool_event(&mut app, ToolEvent::Up { x: end[0], y: end[1] }, Modifiers::NONE);
        let st = app.session.active().unwrap();
        assert_eq!(st.history.undo_label(), Some("Freeform Pen"), "one History step");
        let sub = &st.doc.work_path.as_ref().unwrap().subpaths[0];
        assert_eq!(sub.knots[0].out_ctrl, sub.knots[0].anchor, "the first segment is straight");
        assert_eq!(sub.closed, closed, "released {off:?} off the start");
    }
}

/// The release decides: a short last run that fitting shortens past the box still closes.
#[test]
fn a_release_in_the_box_closes_even_when_fitting_moves_the_last_anchor() {
    let trace = [[100.0, 100.0], [200.0, 100.0], [200.0, 200.0], [103.01, 100.0], [103.0, 100.0]];
    let (pen, closed) = super::fit_with_straight_segments(&trace, &[1, 2, 3], 2.0, true);
    assert!(closed);
    assert_eq!(pen.triples().len(), 3, "the last anchor became the first one");
}
