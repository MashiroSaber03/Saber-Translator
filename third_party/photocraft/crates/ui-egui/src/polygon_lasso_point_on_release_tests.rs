//! Polygonal Lasso through the real canvas: each vertex is set where the button goes up (#18111). A drag without Alt
//! carries the pressed vertex to the release, the first vertex too, and after an Alt freehand part whose Alt was let
//! go during the drag the release sets the next vertex.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

fn polygon_app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 500, "height": 400, "background": "transparent"})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::PolygonLasso;
    app
}

fn down(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
}

fn drag(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, m);
}

fn up(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Up { x, y }, m);
}

fn click(app: &mut PhotocraftApp, x: f64, y: f64) {
    down(app, x, y, Modifiers::NONE);
    up(app, x, y, Modifiers::NONE);
}

/// Whether document pixel `(x, y)` ended up selected.
fn selected(app: &PhotocraftApp, x: i32, y: i32) -> bool {
    app.session.active().unwrap().doc.selection.as_ref().is_some_and(|s| s.sample_channel(x, y, 0) > 0.5)
}

/// A press-drag-release without modifiers sets one vertex, at the release, and nothing at the press.
#[test]
fn a_drag_sets_the_vertex_at_the_release() {
    let mut app = polygon_app();
    click(&mut app, 100.0, 100.0);
    down(&mut app, 300.0, 100.0, Modifiers::NONE);
    drag(&mut app, 450.0, 200.0, Modifiers::NONE);
    up(&mut app, 400.0, 300.0, Modifiers::NONE);
    click(&mut app, 100.0, 300.0);
    click(&mut app, 100.0, 100.0);
    assert!(!app.canvas_tools.selection.outline_open(), "a click on the start closes");
    assert!(selected(&app, 350, 290), "the release point is a vertex");
    assert!(!selected(&app, 290, 110), "the press point is not a vertex");
}

/// The first vertex of a polygon set by a drag lands at the release.
#[test]
fn the_first_vertex_set_by_a_drag_lands_at_the_release() {
    let mut app = polygon_app();
    down(&mut app, 100.0, 100.0, Modifiers::NONE);
    drag(&mut app, 130.0, 130.0, Modifiers::NONE);
    up(&mut app, 150.0, 150.0, Modifiers::NONE);
    click(&mut app, 300.0, 150.0);
    click(&mut app, 300.0, 300.0);
    click(&mut app, 150.0, 150.0);
    assert!(!app.canvas_tools.selection.outline_open(), "a click on the start closes");
    let bounds = app.session.active().unwrap().doc.selection.as_ref().map(|s| s.content_bounds()).expect("a selection");
    assert!(bounds.x0 > 140 && bounds.y0 > 140, "the outline starts at the release, not the press: {bounds:?}");
    assert!(selected(&app, 290, 200));
}

/// After an Alt freehand part whose Alt was let go during the drag, the rest is a rubber band and the release sets
/// the next vertex.
#[test]
fn the_release_after_a_freehand_part_sets_the_next_vertex() {
    let mut app = polygon_app();
    click(&mut app, 100.0, 100.0);
    click(&mut app, 300.0, 100.0);
    down(&mut app, 300.0, 100.0, Modifiers::ALT);
    drag(&mut app, 350.0, 150.0, Modifiers::ALT);
    drag(&mut app, 400.0, 200.0, Modifiers::ALT);
    drag(&mut app, 350.0, 250.0, Modifiers::NONE);
    up(&mut app, 300.0, 300.0, Modifiers::NONE);
    click(&mut app, 100.0, 300.0);
    click(&mut app, 100.0, 100.0);
    assert!(!app.canvas_tools.selection.outline_open(), "a click on the start closes");
    assert!(selected(&app, 380, 200), "the freehand part stays");
    assert!(selected(&app, 320, 270), "the release point is a vertex");
}
