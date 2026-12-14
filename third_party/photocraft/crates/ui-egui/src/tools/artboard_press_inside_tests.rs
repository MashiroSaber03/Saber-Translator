//! The Artboard tool's presses inside a board (#19827): the board moves by its name label, a press on an empty part of
//! the board hands its drag to the Move tool, which stays selected, and a press on the board's content still moves it.

use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{self, ToolEvent, tool_event};
use crate::state::Tool;

/// The issue's document: "Artboard 1" at 100,100-400,400 holding a filled square at 150,150-210,210, with the Artboard
/// tool selected and the board active. Returns the app and the board.
fn board() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let s = &mut app.session;
    s.execute("file.new", json!({"width": 1000, "height": 800, "background": "transparent"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 150, "y": 150, "width": 60, "height": 60})).unwrap();
    s.execute("edit.fill", json!({"color": "#c02020"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    let board = LayerId(s.execute("layer.new.artboardFromLayers", json!({"name": "Artboard 1"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.artboard.set", json!({"layer": board.0, "rect": [100, 100, 300, 300], "moveContents": false})).unwrap();
    s.execute("layer.select", json!({"layer": board.0})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    app.ui.tool = Tool::Artboard;
    testing::shown(&mut app);
    (app, board)
}

fn rect(app: &PhotocraftApp, board: LayerId) -> photocraft_geom::Rect {
    app.session.active().unwrap().doc.layer(board).and_then(|l| l.artboard()).unwrap().rect
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// A drag from `from` to `to` in document coordinates; `during` runs after the first move, with the button still down.
fn drag(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2], during: impl FnOnce(&mut PhotocraftApp)) {
    let m = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m);
    during(app);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
}

/// A point on the board's name label: just above its top-left corner on screen, where the name shows.
fn on_label(app: &PhotocraftApp, board: LayerId) -> [f64; 2] {
    let zoom = testing::view(app).expect("the canvas was shown").zoom;
    let r = rect(app, board);
    [f64::from(r.x0) + 8.0 / zoom, f64::from(r.y0) - 10.0 / zoom]
}

#[test]
fn dragging_the_name_label_moves_the_board_as_one_history_step() {
    let (mut app, board) = board();
    let (before, s0) = (rect(&app, board), steps(&app));
    let from = on_label(&app, board);
    drag(&mut app, from, [from[0] + 40.0, from[1] + 30.0], |_| {});
    let after = rect(&app, board);
    assert!(after.x0 > before.x0 && after.y0 > before.y0, "the board moved down and right: {before:?} -> {after:?}");
    assert_eq!(after.width(), before.width(), "a move keeps the board's size");
    assert_eq!(steps(&app), s0 + 1, "one history step");
    assert_eq!(app.ui.tool, Tool::Artboard, "the Artboard tool stays selected");
}

#[test]
fn a_press_on_an_empty_part_of_a_board_hands_the_drag_to_the_move_tool() {
    let (mut app, board) = board();
    app.ui.tool_options.move_auto_select = true;
    let before = rect(&app, board);
    let mut moving = false;
    drag(&mut app, [330.0, 330.0], [360.0, 350.0], |app| {
        moving = app.ui.tool == Tool::Move && app.canvas_tools.mover.dragging();
    });
    assert!(moving, "the Move tool runs the drag while the button is down");
    assert_eq!(app.ui.tool, Tool::Move, "the Move tool stays selected after the release");
    assert_eq!(rect(&app, board), before, "the board does not move");
}

#[test]
fn a_click_on_an_empty_part_of_a_board_selects_the_move_tool_and_moves_nothing() {
    let (mut app, board) = board();
    let (before, s0) = (rect(&app, board), steps(&app));
    drag(&mut app, [330.0, 330.0], [330.0, 330.0], |_| {});
    assert_eq!(app.ui.tool, Tool::Move);
    assert_eq!(rect(&app, board), before);
    assert_eq!(steps(&app), s0, "a click adds no history step");
}

#[test]
fn a_drag_on_the_boards_content_still_moves_the_board() {
    let (mut app, board) = board();
    let (before, s0) = (rect(&app, board), steps(&app));
    drag(&mut app, [180.0, 180.0], [200.0, 190.0], |_| {});
    let after = rect(&app, board);
    assert!(after.x0 > before.x0 && after.y0 > before.y0, "the board moved: {before:?} -> {after:?}");
    assert_eq!(steps(&app), s0 + 1);
    assert_eq!(app.ui.tool, Tool::Artboard, "no hand-over on content");
}

#[test]
fn a_hidden_layer_is_no_content_to_press() {
    let (mut app, board) = board();
    let square = app.session.active().unwrap().doc.layer(board).and_then(|l| l.children()).and_then(|c| c.first()).map(|l| l.id).unwrap();
    app.session.execute("layer.hideLayers", json!({"layer": square.0})).unwrap();
    app.session.execute("layer.select", json!({"layer": board.0})).unwrap();
    let before = rect(&app, board);
    drag(&mut app, [180.0, 180.0], [180.0, 180.0], |_| {});
    assert_eq!(app.ui.tool, Tool::Move, "a press over a hidden layer is a press on an empty part of the board");
    assert_eq!(rect(&app, board), before);
}

#[test]
fn a_pixel_selection_off_the_content_leaves_the_content_pressable() {
    let (mut app, board) = board();
    app.session.execute("select.rect", json!({"x": 300, "y": 300, "width": 40, "height": 40})).unwrap();
    let before = rect(&app, board);
    drag(&mut app, [180.0, 180.0], [200.0, 190.0], |_| {});
    let after = rect(&app, board);
    assert_eq!(app.ui.tool, Tool::Artboard, "a press on the content is no hand-over, whatever the selection holds");
    assert!(after.x0 > before.x0 && after.y0 > before.y0, "the board moved: {before:?} -> {after:?}");
}

#[test]
fn a_quick_click_on_an_empty_part_of_a_board_leaves_no_press_behind() {
    let (mut app, _) = board();
    testing::click(&mut app, [330.0, 330.0], egui::Modifiers::NONE);
    assert_eq!(app.ui.tool, Tool::Move);
    assert!(!app.canvas_tools.mover.has_active_press(), "the click ended with its pass; the Move tool waits for no drag");
}

#[test]
fn a_small_move_after_the_hand_over_moves_the_selected_pixels() {
    let (mut app, board) = board();
    let square = app.session.active().unwrap().doc.layer(board).and_then(|l| l.children()).and_then(|c| c.first()).map(|l| l.id).unwrap();
    app.session.execute("layer.select", json!({"layer": square.0})).unwrap();
    app.session.execute("select.rect", json!({"x": 150, "y": 150, "width": 60, "height": 60})).unwrap();
    // Two screen points: inside the host's click slop, which a Move tool press takes all the same.
    let zoom = testing::view(&app).expect("the canvas was shown").zoom;
    let (from, to) = ([330.0, 330.0], [330.0 + 2.0 / zoom, 330.0]);
    let m = egui::Modifiers::NONE;
    testing::press(&mut app, from, m);
    testing::move_to(&mut app, to, m);
    testing::release(&mut app, to, m);
    assert_eq!(app.ui.tool, Tool::Move);
    // The piece floats until it is dropped: its offset is the move.
    let offset = photocraft_engine::float_cmds::floating(app.session.active().unwrap()).map(|f| f.offset);
    assert!(offset.is_some_and(|(dx, _)| dx > 0), "the selected pixels float moved right: {offset:?}");
}

#[test]
fn a_visible_fill_layer_is_content_across_the_board() {
    let (mut app, board) = board();
    app.session.execute("layer.newFillLayer.solidColor", json!({"color": "#2040c0"})).unwrap();
    app.session.execute("layer.select", json!({"layer": board.0})).unwrap();
    let before = rect(&app, board);
    // Off the square, where only the fill is: still the board's content.
    drag(&mut app, [330.0, 330.0], [350.0, 340.0], |_| {});
    assert_eq!(app.ui.tool, Tool::Artboard, "a press on the fill is a press on content, no hand-over");
    let after = rect(&app, board);
    assert!(after.x0 > before.x0 && after.y0 > before.y0, "the board moved: {before:?} -> {after:?}");
}

#[test]
fn a_fill_layer_a_hide_all_mask_hides_is_no_content() {
    let (mut app, board) = board();
    app.session.execute("layer.newFillLayer.solidColor", json!({"color": "#2040c0"})).unwrap();
    let fill = app.session.active().unwrap().active_layer.unwrap();
    app.session.execute("layer.layerMask.hideAll", json!({"layer": fill.0})).unwrap();
    app.session.execute("layer.select", json!({"layer": board.0})).unwrap();
    let before = rect(&app, board);
    drag(&mut app, [330.0, 330.0], [330.0, 330.0], |_| {});
    assert_eq!(app.ui.tool, Tool::Move, "a press where the hidden fill would be is a press on an empty part of the board");
    assert_eq!(rect(&app, board), before);
}

#[test]
fn a_hide_all_mask_at_density_zero_leaves_the_fill_as_content() {
    let (mut app, board) = board();
    app.session.execute("layer.newFillLayer.solidColor", json!({"color": "#2040c0"})).unwrap();
    let fill = app.session.active().unwrap().active_layer.unwrap();
    app.session.execute("layer.layerMask.hideAll", json!({"layer": fill.0})).unwrap();
    app.session.execute("layer.layerMask.edit", json!({"layer": fill.0, "density": 0})).unwrap();
    app.session.execute("layer.select", json!({"layer": board.0})).unwrap();
    let before = rect(&app, board);
    drag(&mut app, [330.0, 330.0], [350.0, 340.0], |_| {});
    assert_eq!(app.ui.tool, Tool::Artboard, "a mask at density 0 hides nothing: the fill is content");
    let after = rect(&app, board);
    assert!(after.x0 > before.x0 && after.y0 > before.y0, "the board moved: {before:?} -> {after:?}");
}
