//! #13871: with View › Snap on, an empty frame being moved snaps its edges onto other layers'
//! edges, never back onto its own starting edges; with Snap off it goes where the pointer does.
use super::*;
use crate::canvas::{ToolEvent, tool_event};

/// A 600 × 400 document with a layer whose pixels span x 53..136 and y 40..89 (edges at 53, 137,
/// 40 and 90), viewed at 100 %, the document bounds not a snap target.
fn app(snap: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width":600,"height":400,"background":"white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x":53,"y":40,"width":84,"height":50})).unwrap();
    app.run("edit.fill", json!({"color":"#2266aa"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.sync_views();
    let v = &mut app.ui.views[0];
    v.zoom = 1.0;
    v.center = [300.0, 200.0];
    v.clear_pending();
    app.ui.view.snap_to.document_bounds = false;
    app.ui.extras.snap = snap;
    app.ui.tool = Tool::Frame;
    app
}

fn frames(app: &PhotocraftApp) -> Vec<[i32; 4]> {
    let st = app.session.active().unwrap();
    st.doc.walk().into_iter().filter_map(|(_, _, l)| l.frame.as_ref().map(|f| f.bounds())).map(|b| [b.x0, b.y0, b.x1, b.y1]).collect()
}

fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    let m = egui::Modifiers::NONE;
    crate::canvas::testing::frame(app);
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    let mid = [(from[0] + to[0]) / 2.0, (from[1] + to[1]) / 2.0];
    tool_event(app, ToolEvent::Move { x: mid[0], y: mid[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
}

/// A move from `from` that goes out 40 px first, past any click distance, and ends at `to`.
fn move_frame(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    let m = egui::Modifiers::NONE;
    crate::canvas::testing::frame(app);
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: from[0] + 40.0, y: from[1] + 40.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
}

/// An empty 40 × 30 frame at 140..180 × 93..123, clear of the layer (a frame drawn over the active
/// layer's pixels would take them in), drawn with Snap off.
fn with_frame(snap: bool) -> Box<PhotocraftApp> {
    let mut app = app(false);
    drag(&mut app, [140.0, 93.0], [180.0, 123.0]);
    assert_eq!(frames(&app), vec![[140, 93, 180, 123]]);
    app.ui.extras.snap = snap;
    app
}

#[test]
fn an_empty_frame_moved_snaps_its_edges() {
    let mut app = with_frame(true);
    // -2,-2 by the pointer: the left edge (138) lands on the layer's right edge (137) and the top
    // (91) on its bottom edge (90).
    move_frame(&mut app, [160.0, 108.0], [158.0, 106.0]);
    assert_eq!(frames(&app), vec![[137, 90, 177, 120]], "moved -3,-3");
    let entries = app.session.active().unwrap().history.entries();
    assert_eq!(entries.last().map(String::as_str), Some("Move"), "one Move step");
    assert_eq!(app.ui.frame_tool.moving, None, "the move ended");
}

#[test]
fn a_moved_frame_does_not_snap_back_to_where_it_started() {
    let mut app = with_frame(true);
    // Away from the layer: +7,+7 moves by the pointer, not back onto its own starting edges (7 px away, within the
    // 8 px reach); the layer's edges are 10 px away, out of reach.
    move_frame(&mut app, [160.0, 108.0], [167.0, 115.0]);
    assert_eq!(frames(&app), vec![[147, 100, 187, 130]]);
}

#[test]
fn with_snap_off_a_moved_frame_goes_where_the_pointer_does() {
    let mut app = with_frame(false);
    move_frame(&mut app, [160.0, 108.0], [158.0, 106.0]);
    assert_eq!(frames(&app), vec![[138, 91, 178, 121]], "moved by the pointer, -2,-2");
}

fn click(app: &mut PhotocraftApp, at: [f64; 2]) {
    let m = egui::Modifiers::NONE;
    crate::canvas::testing::frame(app);
    tool_event(app, ToolEvent::Down { x: at[0], y: at[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: at[0], y: at[1] }, m);
}

/// An empty frame at `r`, clear of the layer, drawn with Snap off; Snap is `snap` afterwards.
fn frame_at_rect(r: [f64; 4], snap: bool) -> Box<PhotocraftApp> {
    let mut app = app(false);
    drag(&mut app, [r[0], r[1]], [r[2], r[3]]);
    assert_eq!(frames(&app), vec![r.map(|v| v as i32)]);
    app.ui.extras.snap = snap;
    app
}

/// CodeRabbit on #15141: a moved frame snaps by its edges. Its centre line near another layer's edge is no
/// alignment: a 40 px frame whose centre ends 3 px from the layer's right edge (137) has no edge near one.
#[test]
fn a_moved_frame_does_not_snap_its_centre_to_an_edge() {
    let mut app = frame_at_rect([117.0, 100.0, 157.0, 130.0], true);
    move_frame(&mut app, [135.0, 115.0], [138.0, 115.0]);
    assert_eq!(frames(&app), vec![[120, 100, 160, 130]], "moved by the pointer, +3 px: its centre did not jump to 137");
}

/// CodeRabbit on #15160: Shift holds a move to the direction of the raw drag. Moved down with Shift, a frame whose
/// left edge is 3 px from the layer's edge at x 137 must not be pulled sideways onto it.
#[test]
fn a_shift_moved_frame_keeps_its_direction() {
    let mut app = frame_at_rect([140.0, 100.0, 190.0, 130.0], true);
    let m = egui::Modifiers { shift: true, ..Default::default() };
    crate::canvas::testing::frame(&mut app);
    tool_event(&mut app, ToolEvent::Down { x: 150.0, y: 110.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 150.0, y: 150.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 151.0, y: 120.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x: 151.0, y: 120.0 }, m);
    assert_eq!(frames(&app), vec![[140, 110, 190, 140]], "moved down by 10 only");
}

/// CodeRabbit on #15141: a click on an empty frame does not move it, even with a layer edge in reach of the
/// frame's own edge.
#[test]
fn a_click_on_an_empty_frame_does_not_move_it() {
    let mut app = frame_at_rect([140.0, 100.0, 190.0, 130.0], true);
    let before = app.session.active().unwrap().history.entries();
    click(&mut app, [150.0, 110.0]);
    assert_eq!(frames(&app), vec![[140, 100, 190, 130]], "still where it was, 3 px from the layer's edge at 137");
    assert_eq!(app.session.active().unwrap().history.entries(), before, "no Move step");
}

/// CodeRabbit on #15141: what a press hits is decided at the pointer, not where Snap puts a new frame's corner. A
/// press just outside an empty frame starts a new frame; it does not edit the frame whose edge is in snap reach.
#[test]
fn a_press_just_outside_a_frame_draws_a_new_frame() {
    let mut app = frame_at_rect([137.0, 200.0, 217.0, 260.0], true);
    // The pixel layer active, so the frame is not selected: a selected frame's box takes a press on the band along
    // its sides, which reaches past the snap reach.
    let pixels =
        app.session.active().unwrap().doc.walk().into_iter().find(|(_, _, l)| l.frame.is_none() && l.name != "Background").map(|(_, _, l)| l.id.0).unwrap();
    app.run("layer.select", json!({"layer": pixels})).unwrap();
    drag(&mut app, [130.0, 220.0], [150.0, 240.0]);
    let all = frames(&app);
    assert_eq!(all.len(), 2, "a second frame, not an edit of the first: {all:?}");
    assert!(all.contains(&[137, 200, 217, 260]), "the first frame is where it was: {all:?}");
}
