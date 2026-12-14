//! Polygonal Lasso through the real canvas: a Shift-click goes onto the axis through the last vertex while the shorter
//! offset is at most half the longer one, keeping the pointer's coordinate along the axis, and onto the 45° line at
//! the shorter offset past that (#18114).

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

fn click(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x, y }, m);
}

/// Clicks `points`, the second with Shift, then the first again to close; the bounds of the selection it makes.
fn outline(points: &[(f64, f64)]) -> (Box<PhotocraftApp>, (i32, i32, i32, i32)) {
    let mut app = polygon_app();
    for (i, &(x, y)) in points.iter().chain(&points[..1]).enumerate() {
        click(&mut app, x, y, if i == 1 { Modifiers::SHIFT } else { Modifiers::NONE });
    }
    assert!(!app.canvas_tools.selection.outline_open(), "a click on the start closes");
    let b = app.session.active().unwrap().doc.selection.as_ref().map(|s| s.content_bounds()).expect("a selection");
    (app, (b.x0, b.y0, b.x1, b.y1))
}

/// Whether document pixel `(x, y)` ended up selected.
fn selected(app: &PhotocraftApp, x: i32, y: i32) -> bool {
    app.session.active().unwrap().doc.selection.as_ref().is_some_and(|s| s.sample_channel(x, y, 0) > 0.5)
}

/// From 100,100 a Shift-click at 200,150 (a 1:2 slope) still lands on the horizontal, at the pointer's x: the outline
/// is the rectangle up to x 200, not a turn onto the diagonal or a vertex at the segment's length.
#[test]
fn a_shift_click_up_to_a_one_to_two_slope_keeps_the_pointers_x_on_the_horizontal() {
    let (app, (_, y0, x1, _)) = outline(&[(100.0, 100.0), (200.0, 150.0), (200.0, 300.0), (100.0, 300.0)]);
    assert!(y0 <= 101, "the vertex is on the horizontal through the start, top {y0}");
    assert!((199..=201).contains(&x1), "the vertex keeps the pointer's x, right edge {x1}");
    assert!(selected(&app, 195, 105), "the corner at 200,100 is inside");
}

/// From 100,100 a Shift-click at 180,300 lands on the vertical at the pointer's y, not further down.
#[test]
fn a_shift_click_near_the_vertical_keeps_the_pointers_y() {
    let (_, (x0, _, _, y1)) = outline(&[(100.0, 100.0), (180.0, 300.0), (300.0, 300.0), (300.0, 100.0)]);
    assert!(x0 <= 101, "the vertex is on the vertical through the start, left {x0}");
    assert!((299..=301).contains(&y1), "the vertex keeps the pointer's y, bottom {y1}");
}

/// Past a 1:2 slope the vertex goes onto the 45° line at the shorter offset: from 300,300 a Shift-click at 200,180
/// lands on 200,200.
#[test]
fn a_shift_click_past_a_one_to_two_slope_goes_onto_the_diagonal_at_the_shorter_offset() {
    let (app, (x0, y0, _, _)) = outline(&[(300.0, 300.0), (200.0, 180.0), (300.0, 200.0)]);
    assert!((199..=201).contains(&x0) && (199..=201).contains(&y0), "the vertex is 200,200: {x0},{y0}");
    assert!(selected(&app, 290, 210) && !selected(&app, 210, 290), "the triangle above the diagonal");
}
