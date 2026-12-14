//! #16854: while the Move tool drags a layer with View > Snap and Smart Guides on, the equal gaps between it and the
//! layers beside it get a line across each gap and an "N px" label: in a row at the mean of the neighbours' centre y,
//! in a column (the same rule turned) at the mean of their centre x. Unequal gaps, Smart Guides off, Snap off and the
//! suspend key mark none.

use craft::behavior::kurbo::Point;
use craft::ui::canvas_controls::Measure;
use serde_json::json;

use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// A 1000 x 800 document with white Background and the pixel layers `layers` (name, x, y, width, height), the last
/// on top and active; the Move tool without Auto-Select, the view fitted.
fn document(layers: &[(&str, [i32; 4])], snap: bool, smart_guides: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    app.sync_views();
    for (name, [x, y, width, height]) in layers {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#3366ff"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = snap;
    app.ui.view.show.smart_guides = smart_guides;
    app
}

/// The epic's test document: A (100,100)-(300,260), C (400,100)-(500,200) and B (600,400)-(750,520) on top.
fn row(snap: bool, smart_guides: bool) -> Box<PhotocraftApp> {
    document(&[("A", [100, 100, 200, 160]), ("C", [400, 100, 100, 100]), ("B", [600, 400, 150, 120])], snap, smart_guides)
}

/// Drags the active layer from `from` by `by` with `mods` held and returns the measures of the last move.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], by: [f64; 2], mods: egui::Modifiers) -> Vec<Measure> {
    let [x, y] = from;
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, egui::Modifiers::NONE);
    tool_event(app, ToolEvent::Move { x: x + by[0] / 2.0, y: y + by[1] / 2.0, pressure: 1.0 }, mods);
    let measures = tool_event_response(app, ToolEvent::Move { x: x + by[0], y: y + by[1], pressure: 1.0 }, mods).measures;
    tool_event(app, ToolEvent::Up { x: x + by[0], y: y + by[1] }, mods);
    measures
}

/// B dragged up from its centre so its top is at 100: A, C, B in a row with gaps of 100 and 100.
fn drag_b_into_the_row(app: &mut PhotocraftApp, dx: f64, mods: egui::Modifiers) -> Vec<Measure> {
    drag(app, [675.0, 460.0], [dx, -300.0], mods)
}

fn ends(measures: &[Measure]) -> Vec<(Point, Point)> {
    measures.iter().map(|m| (m.a, m.b)).collect()
}

#[test]
fn equal_gaps_in_a_row_get_a_line_and_a_label_each() {
    let mut app = row(true, true);
    let measures = drag_b_into_the_row(&mut app, 0.0, egui::Modifiers::NONE);
    let ends = ends(&measures);
    assert_eq!(ends.len(), 2, "{measures:?}");
    assert!(ends.contains(&(Point::new(300.0, 165.0), Point::new(400.0, 165.0))), "A to C at y 165: {ends:?}");
    assert!(ends.contains(&(Point::new(500.0, 155.0), Point::new(600.0, 155.0))), "C to B at y 155: {ends:?}");
    assert!(measures.iter().all(|m| m.gap && m.label.as_deref() == Some("100 px")), "{measures:?}");
}

#[test]
fn unequal_gaps_get_no_lines() {
    let mut app = row(true, true);
    let measures = drag_b_into_the_row(&mut app, 40.0, egui::Modifiers::NONE);
    assert!(measures.is_empty(), "gaps of 100 and 140: {measures:?}");
}

#[test]
fn smart_guides_off_or_snap_off_mark_no_gaps() {
    for (snap, smart_guides) in [(true, false), (false, true)] {
        let mut app = row(snap, smart_guides);
        let measures = drag_b_into_the_row(&mut app, 0.0, egui::Modifiers::NONE);
        assert!(measures.is_empty(), "snap {snap}, smart guides {smart_guides}: {measures:?}");
    }
}

#[test]
fn the_suspend_key_marks_no_gaps() {
    let mut app = row(true, true);
    let ctrl = if cfg!(target_os = "macos") { egui::Modifiers::CTRL } else { egui::Modifiers::COMMAND };
    let measures = drag_b_into_the_row(&mut app, 0.0, ctrl);
    assert!(measures.is_empty(), "{measures:?}");
}

#[test]
fn a_column_of_unequal_sizes_follows_the_same_rule_turned() {
    // A (100,50)-(300,150), C (120,300)-(220,360); B (600,680)-(750,760) dragged to (145,510)-(295,590). The gaps are
    // wide enough that no other edge, the document centre or B's own former edges are in snap reach.
    let mut app = document(&[("A", [100, 50, 200, 100]), ("C", [120, 300, 100, 60]), ("B", [600, 680, 150, 80])], true, true);
    let measures = drag(&mut app, [675.0, 720.0], [-455.0, -170.0], egui::Modifiers::NONE);
    let ends = ends(&measures);
    assert_eq!(ends.len(), 2, "{measures:?}");
    assert!(ends.contains(&(Point::new(185.0, 150.0), Point::new(185.0, 300.0))), "A to C at x 185: {ends:?}");
    assert!(ends.contains(&(Point::new(195.0, 360.0), Point::new(195.0, 510.0))), "C to B at x 195: {ends:?}");
}
