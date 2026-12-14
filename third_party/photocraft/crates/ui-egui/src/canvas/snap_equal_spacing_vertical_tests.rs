//! #19830: equal gaps between layers stacked in a column are marked as in a row (#16854), turned: an arrow down each
//! gap at the mean of the two neighbours' centre x, whatever their widths, labelled with its length. Each neighbouring
//! pair must overlap in x; gaps must be equal to the pixel. The arrowheads and the pill left of the line are drawn by
//! craft-libs' smart guides and tested there. Runs of four or more objects and zooms other than 100 % were not
//! measured: the three-object rule stays.

use craft::behavior::kurbo::Point;
use craft::ui::canvas_controls::Measure;
use serde_json::json;

use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// The issue's 1000 x 800 test document at 100 %: white Background and the pixel layers `layers` (name, x, y, width,
/// height), the last on top and active; the Move tool without Auto-Select, Snap on.
fn document(layers: &[(&str, [i32; 4])], smart_guides: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.run("view.actualPixels", json!({})).unwrap();
    app.sync_views();
    for (name, [x, y, width, height]) in layers {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#3366ff"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = smart_guides;
    app
}

/// A (100,50)-(300,150) and C (120,250)-(220,310) in a column, B (600,500)-(750,580) on top and active.
fn column(smart_guides: bool) -> Box<PhotocraftApp> {
    document(&[("A", [100, 50, 200, 100]), ("C", [120, 250, 100, 60]), ("B", [600, 500, 150, 80])], smart_guides)
}

/// Drags the active layer, whose top left corner is `from`, so that corner lands on `to`; the measures of the last
/// move.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) -> Vec<Measure> {
    let none = egui::Modifiers::NONE;
    let [x, y] = [from[0] + 10.0, from[1] + 10.0];
    let by = [to[0] - from[0], to[1] - from[1]];
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, none);
    tool_event(app, ToolEvent::Move { x: x + by[0] / 2.0, y: y + by[1] / 2.0, pressure: 1.0 }, none);
    let measures = tool_event_response(app, ToolEvent::Move { x: x + by[0], y: y + by[1], pressure: 1.0 }, none).measures;
    tool_event(app, ToolEvent::Up { x: x + by[0], y: y + by[1] }, none);
    measures
}

/// B dragged under C with its top left corner at `to`.
fn drag_b(to: [f64; 2]) -> Vec<Measure> {
    drag(&mut column(true), [600.0, 500.0], to)
}

/// The ends of the vertical gap lines among `measures`.
fn column_ends(measures: &[Measure]) -> Vec<(Point, Point)> {
    measures.iter().filter(|m| m.gap && m.a.x == m.b.x).map(|m| (m.a, m.b)).collect()
}

#[test]
fn equal_gaps_in_a_column_get_an_arrow_at_the_mean_centre_x_each() {
    let measures = drag_b([145.0, 410.0]);
    let ends = column_ends(&measures);
    assert_eq!((ends.len(), measures.len()), (2, 2), "two column gaps and nothing else: {measures:?}");
    assert!(ends.contains(&(Point::new(185.0, 150.0), Point::new(185.0, 250.0))), "A to C at x 185: {ends:?}");
    assert!(ends.contains(&(Point::new(195.0, 310.0), Point::new(195.0, 410.0))), "C to B at x 195: {ends:?}");
    assert!(measures.iter().all(|m| m.label.as_deref() == Some("100 px")), "{measures:?}");
}

#[test]
fn the_moved_layer_in_the_middle_marks_both_its_gaps() {
    // A (100,50)-(300,150), C (120,450)-(220,510); B (600,600)-(750,680) dropped between them at (160,260)-(310,340):
    // gaps of 110 and 110.
    let mut app = document(&[("A", [100, 50, 200, 100]), ("C", [120, 450, 100, 60]), ("B", [600, 600, 150, 80])], true);
    let measures = drag(&mut app, [600.0, 600.0], [160.0, 260.0]);
    let ends = column_ends(&measures);
    assert_eq!(ends.len(), 2, "{measures:?}");
    assert!(ends.contains(&(Point::new(217.5, 150.0), Point::new(217.5, 260.0))), "A to B at x 217.5: {ends:?}");
    assert!(ends.contains(&(Point::new(202.5, 340.0), Point::new(202.5, 450.0))), "B to C at x 202.5: {ends:?}");
    assert!(measures.iter().all(|m| m.label.as_deref() == Some("110 px")), "{measures:?}");
}

#[test]
fn gaps_a_pixel_rule_apart_or_without_a_neighbour_overlapping_in_x_mark_nothing() {
    for (to, why) in [
        ([145.0, 425.0], "gaps of 100 and 115"),
        ([600.0, 410.0], "B overlaps neither A nor C in x"),
        ([225.0, 410.0], "B overlaps A in x but not its neighbour C"),
    ] {
        let measures = drag_b(to);
        assert!(column_ends(&measures).is_empty(), "{why}: {measures:?}");
    }
}

#[test]
fn ten_pixels_of_overlap_with_the_neighbour_are_enough() {
    let measures = drag_b([210.0, 410.0]);
    let ends = column_ends(&measures);
    assert_eq!(ends.len(), 2, "{measures:?}");
    assert!(ends.contains(&(Point::new(227.5, 310.0), Point::new(227.5, 410.0))), "C to B at x 227.5, right of C: {ends:?}");
}

#[test]
fn smart_guides_off_marks_no_column_gaps() {
    let mut app = column(false);
    let measures = drag(&mut app, [600.0, 500.0], [145.0, 410.0]);
    assert!(measures.is_empty(), "{measures:?}");
}

#[test]
fn the_gaps_stay_shown_while_the_drag_rests() {
    let mut app = column(true);
    let none = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 610.0, y: 510.0, pressure: 1.0 }, none);
    tool_event(&mut app, ToolEvent::Move { x: 380.0, y: 465.0, pressure: 1.0 }, none);
    let moving = tool_event_response(&mut app, ToolEvent::Move { x: 155.0, y: 420.0, pressure: 1.0 }, none).measures;
    assert_eq!(column_ends(&moving).len(), 2, "{moving:?}");
    // A pass with no input: the button is still down and the pointer has not moved.
    crate::canvas::testing::frame(&mut app);
    let resting = app.canvas_tools.last_response.take().unwrap_or_default().measures;
    assert_eq!(resting, moving, "the resting pass shows the last move's gaps once");
    tool_event(&mut app, ToolEvent::Up { x: 155.0, y: 420.0 }, none);
}

#[test]
fn holding_the_suspend_key_mid_drag_hides_the_gaps() {
    let mut app = column(true);
    let none = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 610.0, y: 510.0, pressure: 1.0 }, none);
    tool_event(&mut app, ToolEvent::Move { x: 380.0, y: 465.0, pressure: 1.0 }, none);
    let moving = tool_event_response(&mut app, ToolEvent::Move { x: 155.0, y: 420.0, pressure: 1.0 }, none).measures;
    assert_eq!(column_ends(&moving).len(), 2, "{moving:?}");
    let suspend = if cfg!(target_os = "macos") { egui::Modifiers::CTRL } else { egui::Modifiers::COMMAND };
    crate::canvas::testing::modifiers(&mut app, suspend);
    let held = app.canvas_tools.last_response.take().unwrap_or_default().measures;
    assert!(held.is_empty(), "the suspend key held shows no gaps: {held:?}");
    tool_event(&mut app, ToolEvent::Up { x: 155.0, y: 420.0 }, suspend);
}
