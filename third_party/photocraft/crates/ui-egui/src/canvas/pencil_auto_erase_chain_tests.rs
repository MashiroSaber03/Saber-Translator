//! #17571: the first Pencil stroke chooses the Auto Erase color for its Shift chain.

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::Tool;
use egui::{Modifiers, vec2};
use serde_json::json;

const BLACK: [u8; 4] = [0, 0, 0, 255];
const GREEN: [u8; 4] = [0, 200, 0, 255];

fn scene(auto_erase: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 400, "height": 240, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#000000", "background": "#00c800"})).unwrap();
    app.run("select.rect", json!({"x": 130, "y": 40, "width": 120, "height": 115, "antiAlias": false})).unwrap();
    app.run("edit.fill", json!({"contents": "foreground"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    testing::window(&mut app, vec2(900.0, 650.0));
    app.ui.tool = Tool::Pencil;
    app.ui.tool_options.pencil_auto_erase = auto_erase;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.session.tools.brush.size = 1.0;
    app.session.tools.brush.smoothing.enabled = false;
    app
}

fn pixel(app: &PhotocraftApp, x: i32, y: i32) -> [u8; 4] {
    let st = app.session.active().unwrap();
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    surface.rgba(x, y).map(|v| (v * 255.0).round() as u8)
}

fn gesture(app: &mut PhotocraftApp, start: [f64; 2], end: Option<[f64; 2]>, mods: Modifiers) {
    let before = app.session.active().unwrap().history.past_len();
    let [x, y] = start;
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    let [x, y] = end.unwrap_or(start);
    if end.is_some() {
        tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, mods);
    }
    tool_event(app, ToolEvent::Up { x, y }, mods);
    let history = &app.session.active().unwrap().history;
    assert_eq!(history.past_len(), before + 1);
    assert_eq!(history.undo_label(), Some("Pencil"));
}

#[test]
fn transparent_start_keeps_every_later_segment_black() {
    let mut app = scene(true);
    gesture(&mut app, [40.0, 185.0], None, Modifiers::NONE);
    gesture(&mut app, [105.0, 185.0], None, Modifiers::SHIFT);
    assert_eq!(pixel(&app, 40, 185), BLACK);
    assert_eq!(pixel(&app, 75, 185), BLACK);

    gesture(&mut app, [60.0, 60.0], None, Modifiers::NONE);
    gesture(&mut app, [180.0, 60.0], None, Modifiers::SHIFT);
    gesture(&mut app, [180.0, 125.0], None, Modifiers::SHIFT);
    gesture(&mut app, [60.0, 125.0], None, Modifiers::SHIFT);
    for (x, y) in [(100, 60), (150, 60), (180, 90), (150, 125), (100, 125)] {
        assert_eq!(pixel(&app, x, y), BLACK, "({x}, {y})");
    }
}

#[test]
fn a_click_or_drag_starting_on_black_keeps_the_background_choice() {
    let mut app = scene(true);
    gesture(&mut app, [170.0, 65.0], None, Modifiers::NONE);
    gesture(&mut app, [85.0, 65.0], None, Modifiers::SHIFT);
    assert_eq!(pixel(&app, 105, 65), GREEN);
    assert_eq!(pixel(&app, 170, 65), GREEN);

    gesture(&mut app, [190.0, 95.0], Some([290.0, 95.0]), Modifiers::NONE);
    gesture(&mut app, [340.0, 95.0], None, Modifiers::SHIFT);
    assert_eq!(pixel(&app, 270, 95), GREEN);
    assert_eq!(pixel(&app, 315, 95), GREEN);
}

#[test]
fn shift_drag_uses_the_chain_color_on_the_connection_and_constrained_part() {
    let mut app = scene(true);
    gesture(&mut app, [65.0, 170.0], None, Modifiers::NONE);
    gesture(&mut app, [165.0, 120.0], Some([200.0, 122.0]), Modifiers::SHIFT);
    assert_eq!(pixel(&app, 105, 150), BLACK);
    assert_eq!(pixel(&app, 190, 120), BLACK);

    let mut app = scene(true);
    gesture(&mut app, [180.0, 80.0], None, Modifiers::NONE);
    gesture(&mut app, [280.0, 130.0], Some([282.0, 195.0]), Modifiers::SHIFT);
    assert_eq!(pixel(&app, 220, 100), GREEN);
    assert_eq!(pixel(&app, 280, 170), GREEN);
}

#[test]
fn selection_clips_the_paint_but_never_the_probe_and_disabled_auto_erase_looks_normal() {
    let mut app = scene(true);
    app.run("select.rect", json!({"x": 70, "y": 50, "width": 50, "height": 40, "antiAlias": false})).unwrap();
    // Begin on black outside the selection, then connect into it.
    test_click(&mut app, 150.0, 70.0, Modifiers::NONE);
    gesture(&mut app, [90.0, 70.0], None, Modifiers::SHIFT);
    assert_eq!(pixel(&app, 150, 70), BLACK);
    assert_eq!(pixel(&app, 100, 70), GREEN);
    assert_eq!(pixel(&app, 124, 70)[3], 0);

    let mut app = scene(false);
    gesture(&mut app, [175.0, 90.0], None, Modifiers::NONE);
    gesture(&mut app, [70.0, 90.0], None, Modifiers::SHIFT);
    assert_eq!(pixel(&app, 100, 90), BLACK);
}

fn test_click(app: &mut PhotocraftApp, x: f64, y: f64, mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x, y }, mods);
}
