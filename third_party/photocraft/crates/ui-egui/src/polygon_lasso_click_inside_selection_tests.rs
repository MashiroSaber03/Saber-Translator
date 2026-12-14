//! The Polygonal Lasso pressed inside the selection (#18116), as measured in the reference application: in New mode,
//! with no outline open, a click deselects ("Deselect", no outline) and a drag moves the selection outline ("Move
//! Selection", the pixels stay), with the move cursor over the selection. A first click outside the selection, and the
//! Add, Subtract and Intersect modes, start an outline as before. Driven through the real canvas.

use craft::behavior::{Cursor, CursorIcon};
use egui::Modifiers;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// The measured selection: 400,100 to 600,300.
const SELECTED: Rect = Rect::new(400, 100, 600, 300);

/// An 800 x 500 document with an opaque red block on its own layer, selected, and the Polygonal Lasso.
fn selected() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 500})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": SELECTED.x0, "y": SELECTED.y0, "width": SELECTED.width(), "height": SELECTED.height()})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.ui.tool = Tool::PolygonLasso;
    app
}

fn click(app: &mut PhotocraftApp, p: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: p[0], y: p[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: p[0], y: p[1] }, mods);
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, mods);
}

fn selection(app: &PhotocraftApp) -> Option<Rect> {
    let st = app.session.active()?;
    st.doc.selection.as_ref().map(|s| s.content_bounds()).filter(|b| !b.is_empty())
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.entries().len()
}

fn last_step(app: &PhotocraftApp) -> Option<String> {
    app.session.active()?.history.entries().last().map(ToString::to_string)
}

fn alpha_at(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().pixel(x, y)[3]
}

fn outline_open(app: &PhotocraftApp) -> bool {
    app.canvas_tools.selection.outline_open()
}

#[test]
fn a_new_mode_click_inside_the_selection_deselects_without_an_outline() {
    let mut app = selected();
    let before = steps(&app);
    click(&mut app, [500.0, 200.0], Modifiers::NONE);
    assert_eq!(selection(&app), None, "the click deselects");
    assert!(!outline_open(&app), "no outline was opened");
    assert_eq!(steps(&app), before + 1, "one step");
    assert_eq!(last_step(&app).as_deref(), Some("Deselect"));
}

#[test]
fn a_new_mode_drag_inside_the_selection_moves_its_outline_and_leaves_the_pixels() {
    let mut app = selected();
    let before = steps(&app);
    drag(&mut app, [500.0, 200.0], [550.0, 250.0], Modifiers::NONE);
    assert_eq!(selection(&app), Some(Rect::new(450, 150, 650, 350)), "the outline moved by the drag");
    assert!(!outline_open(&app), "no outline was opened");
    assert_eq!(steps(&app), before + 1, "one step");
    assert_eq!(last_step(&app).as_deref(), Some("Move Selection"));
    assert_eq!(alpha_at(&app, 420, 120), 1.0, "the pixels stay where they were");
    assert_eq!(alpha_at(&app, 620, 320), 0.0, "nothing was painted where the outline went");
}

#[test]
fn a_click_outside_and_the_other_modes_start_an_outline_and_keep_the_selection() {
    let mut app = selected();
    click(&mut app, [100.0, 400.0], Modifiers::NONE);
    assert!(outline_open(&app), "a first click outside starts an outline");
    assert_eq!(selection(&app), Some(SELECTED));

    // The options bar's Add, Subtract and Intersect, and Shift and Alt at the first click in New mode.
    let cases = [(1, Modifiers::NONE), (2, Modifiers::NONE), (3, Modifiers::NONE), (0, Modifiers::SHIFT), (0, Modifiers::ALT)];
    for (bar, mods) in cases {
        let mut app = selected();
        app.ui.set_selection_mode(bar);
        let before = steps(&app);
        click(&mut app, [500.0, 200.0], mods);
        assert!(outline_open(&app), "mode {bar}, {mods:?}: the click starts an outline");
        assert_eq!(selection(&app), Some(SELECTED), "mode {bar}, {mods:?}: the selection stays");
        assert_eq!(steps(&app), before, "mode {bar}, {mods:?}: nothing recorded");
    }
}

#[test]
fn the_move_cursor_shows_over_the_selection_in_new_mode() {
    use crate::guide_cursor_tests::{harness, hover};
    let cursor_at = |h: &mut egui_kittest::Harness<'static, Box<PhotocraftApp>>, x: f32, y: f32, mods: Modifiers| {
        hover(h, x, y, mods);
        h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
    };
    let moving = Some(Cursor::System(CursorIcon::Move));
    // The harness's guide is at x = 200, away from the selection.
    let mut h = harness(Tool::PolygonLasso);
    h.state_mut().run("select.rect", json!({"x": 60, "y": 100, "width": 100, "height": 100})).unwrap();
    h.run_steps(2);
    assert_eq!(cursor_at(&mut h, 110.0, 150.0, Modifiers::NONE), moving, "over the selection");
    assert_ne!(cursor_at(&mut h, 300.0, 150.0, Modifiers::NONE), moving, "outside it, the tool's own cursor");
    assert_ne!(cursor_at(&mut h, 110.0, 150.0, Modifiers::SHIFT), moving, "Shift adds, so the tool's own cursor");
}
