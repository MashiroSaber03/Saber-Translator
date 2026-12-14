//! Background Eraser mouse Shift-clicks below 50% leave the first dab alone (#18100).

use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{ToolEvent, tool_event};
use crate::state::Tool;
use crate::stylus::PenSample;

const Y: f64 = 70.0;
const START: f64 = 100.0;
const END: f64 = 500.0;

fn app(size: f32, spacing: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 600, "height": 144})).unwrap();
    app.run("edit.fill", json!({"color": "#ffffff"})).unwrap();
    app.ui.tool = Tool::BackgroundEraser;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let brush = &mut app.session.tools.brush;
    brush.size = size;
    brush.hardness = 1.0;
    brush.spacing_enabled = true;
    brush.spacing = spacing;
    brush.pressure_size = false;
    brush.smoothing.amount = 0.0;
    app
}

fn tap(app: &mut PhotocraftApp, x: f64, mods: egui::Modifiers) {
    tool_event(app, ToolEvent::Down { x, y: Y, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x, y: Y }, mods);
}

fn alpha(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[3]
}

fn scanline(app: &PhotocraftApp, y: i32) -> Vec<f32> {
    (60..540).map(|x| alpha(app, x, y)).collect()
}

#[test]
fn low_spacing_mouse_shift_click_preserves_the_first_dab_and_history() {
    for (size, spacing) in [(40.0, 0.01), (40.0, 0.25), (40.0, 0.45), (20.0, 0.49)] {
        let mut app = app(size, spacing);
        tap(&mut app, START, egui::Modifiers::NONE);
        let center = scanline(&app, Y as i32);
        let edge_y = Y as i32 + (size as i32 / 2) - 2;
        let edge = scanline(&app, edge_y);
        assert!(alpha(&app, START as i32, Y as i32) < 0.1 && alpha(&app, END as i32, Y as i32) > 0.99);
        let history = app.session.active().unwrap().history.past_len();

        tap(&mut app, END, egui::Modifiers::SHIFT);

        assert_eq!(scanline(&app, Y as i32), center, "size {size} spacing {spacing}: center row");
        assert_eq!(scanline(&app, edge_y), edge, "size {size} spacing {spacing}: original dab edge");
        assert_eq!(app.session.active().unwrap().history.past_len(), history + 1);
    }
}

#[test]
fn half_spacing_mouse_shift_click_erases_the_line_and_the_endpoint() {
    for size in [20.0, 40.0] {
        let mut app = app(size, 0.5);
        tap(&mut app, START, egui::Modifiers::NONE);
        tap(&mut app, END, egui::Modifiers::SHIFT);
        for x in [100, 300, 500] {
            assert!(alpha(&app, x, Y as i32) < 0.1, "size {size}, x={x}");
        }
    }
}

#[test]
fn a_full_pressure_pen_shift_click_keeps_its_line_at_low_spacing() {
    let mut app = app(40.0, 0.25);
    tap(&mut app, START, egui::Modifiers::NONE);
    app.stylus.feed.set(Some(PenSample { pressure: 1.0, ..PenSample::default() }));
    tap(&mut app, END, egui::Modifiers::SHIFT);
    assert!(alpha(&app, 300, Y as i32) < 0.1);
    assert!(alpha(&app, END as i32, Y as i32) < 0.1);
}

#[test]
fn a_low_spacing_shift_drag_still_erases_from_its_own_press() {
    let mut app = app(40.0, 0.25);
    tap(&mut app, START, egui::Modifiers::NONE);
    let shift = egui::Modifiers::SHIFT;
    tool_event(&mut app, ToolEvent::Down { x: 300.0, y: Y, pressure: 1.0 }, shift);
    tool_event(&mut app, ToolEvent::Move { x: END, y: Y, pressure: 1.0 }, shift);
    tool_event(&mut app, ToolEvent::Up { x: END, y: Y }, shift);
    assert!(alpha(&app, 200, Y as i32) > 0.99);
    assert!(alpha(&app, 400, Y as i32) < 0.1);
}
