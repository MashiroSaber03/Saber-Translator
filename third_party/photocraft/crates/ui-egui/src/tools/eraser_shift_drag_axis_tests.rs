//! #17668: Shift+drag with the Eraser locks to horizontal or vertical only, in Brush, Pencil and
//! Block mode, as the Brush does (#11889). Driven through the real canvas input path; the
//! assertions read the erased layer's alpha.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const MODES: [&str; 3] = ["brush", "pencil", "block"];

fn app(mode: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 600, "height": 500, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#dc1e1e"})).unwrap();
    app.ui.tool = Tool::Eraser;
    app.ui.tool_options.eraser_mode = mode.into();
    app.session.tools.brush.smoothing.amount = 0.0;
    app.sync_views();
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [300.0, 250.0];
    app.ui.views[0].clear_pending();
    app
}

/// A Shift+drag through `points` (the first is the press, the last the release).
fn shift_drag(app: &mut PhotocraftApp, points: &[[f64; 2]]) {
    let shift = Modifiers::SHIFT;
    let [x, y] = points[0];
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, shift);
    for &[x, y] in &points[1..] {
        tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, shift);
    }
    let [x, y] = points[points.len() - 1];
    tool_event(app, ToolEvent::Up { x, y }, shift);
}

/// Whether the pixel at (x, y) of the active layer is erased.
fn erased(app: &PhotocraftApp, x: i32, y: i32) -> bool {
    let state = app.session.active().unwrap();
    let path = state.doc.layers.index().path(state.active_layer.unwrap()).unwrap();
    state.doc.layer_at(path).unwrap().surface().unwrap().rgba(x, y)[3] < 0.5
}

#[test]
fn a_mostly_horizontal_or_vertical_shift_drag_erases_only_that_axis() {
    for mode in MODES {
        let mut app = app(mode);
        shift_drag(&mut app, &[[100.0, 200.0], [200.0, 230.0], [300.0, 260.0]]);
        assert!(erased(&app, 100, 200) && erased(&app, 200, 200) && erased(&app, 299, 200), "{mode}: the horizontal band");
        assert!(!erased(&app, 200, 230) && !erased(&app, 299, 259), "{mode}: nothing towards the diagonal");

        let mut app = self::app(mode);
        shift_drag(&mut app, &[[500.0, 100.0], [520.0, 250.0], [540.0, 400.0]]);
        assert!(erased(&app, 500, 100) && erased(&app, 500, 250) && erased(&app, 500, 399), "{mode}: the vertical band");
        assert!(!erased(&app, 520, 250) && !erased(&app, 539, 399), "{mode}: nothing towards the diagonal");
    }
}

#[test]
fn a_near_diagonal_shift_drag_erases_no_45_degree_band() {
    for mode in MODES {
        // 42° below the horizontal: the wider axis wins.
        let mut app = app(mode);
        shift_drag(&mut app, &[[100.0, 100.0], [150.0, 145.0], [200.0, 190.0]]);
        assert!(erased(&app, 150, 100) && erased(&app, 199, 100), "{mode}: the horizontal band");
        assert!(!erased(&app, 150, 150) && !erased(&app, 190, 190), "{mode}: no diagonal band");

        // 48°: the taller axis wins.
        let mut app = self::app(mode);
        shift_drag(&mut app, &[[300.0, 100.0], [345.0, 150.0], [390.0, 200.0]]);
        assert!(erased(&app, 300, 150) && erased(&app, 300, 199), "{mode}: the vertical band");
        assert!(!erased(&app, 350, 150) && !erased(&app, 390, 199), "{mode}: no diagonal band");
    }
}

#[test]
fn the_axis_comes_from_the_first_movement_and_is_kept() {
    for mode in MODES {
        let mut app = app(mode);
        shift_drag(&mut app, &[[100.0, 200.0], [150.0, 200.0], [150.0, 275.0], [150.0, 350.0]]);
        assert!(erased(&app, 100, 200) && erased(&app, 149, 200), "{mode}: the horizontal band");
        assert!(!erased(&app, 150, 275) && !erased(&app, 150, 349), "{mode}: no vertical band");
    }
}

#[test]
fn an_exact_45_degree_shift_drag_erases_only_its_start() {
    for mode in MODES {
        let mut app = app(mode);
        shift_drag(&mut app, &[[100.0, 100.0], [175.0, 175.0], [250.0, 250.0]]);
        assert!(erased(&app, 100, 100), "{mode}: the start");
        for (x, y) in [(140, 140), (175, 175), (249, 249), (175, 100), (100, 175)] {
            assert!(!erased(&app, x, y), "{mode}: ({x}, {y}) stays");
        }
    }
}
