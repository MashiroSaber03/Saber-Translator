//! A Background Eraser Shift-click connects to the preceding stroke; a drag does not (#18055).

use egui::{Modifiers, vec2};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::Tool;

const Y: f64 = 380.0;

fn scene() -> Result<Box<PhotocraftApp>, String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"}))?;
    testing::window(&mut app, vec2(1200.0, 900.0));
    app.ui.tool = Tool::BackgroundEraser;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.session.tools.brush.size = 20.0;
    app.session.tools.brush.spacing = 0.5;
    app.session.tools.brush.smoothing.amount = 0.0;

    tool_event(&mut app, ToolEvent::Down { x: 450.0, y: Y, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Move { x: 500.0, y: Y, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 500.0, y: Y }, Modifiers::NONE);
    assert!(alpha(&app, 500)? < 0.1, "the preceding stroke reaches its endpoint");
    assert_eq!(alpha(&app, 575)?, 1.0);
    Ok(app)
}

fn alpha(app: &PhotocraftApp, x: i32) -> Result<f32, String> {
    let state = app.session.active().ok_or("missing document")?;
    let surface = state.active_layer.and_then(|layer| state.doc.layer(layer)).and_then(photocraft_doc::Layer::surface).ok_or("missing raster layer")?;
    Ok(surface.rgba(x, Y as i32)[3])
}

fn verify_one_step(app: &PhotocraftApp, before: usize) -> Result<(), String> {
    let after = app.session.active().ok_or("missing document after stroke")?;
    assert_eq!(after.history.past_len(), before + 1);
    assert_eq!(after.history.undo_label(), Some("Background Eraser"));
    Ok(())
}

#[test]
fn background_eraser_shift_drag_leaves_the_gap_intact() -> Result<(), String> {
    let mut app = scene()?;
    let before = app.session.active().ok_or("missing document before drag")?.history.past_len();
    tool_event(&mut app, ToolEvent::Down { x: 650.0, y: Y, pressure: 1.0 }, Modifiers::SHIFT);
    tool_event(&mut app, ToolEvent::Move { x: 720.0, y: Y, pressure: 1.0 }, Modifiers::SHIFT);
    let stroke = super::stroking(&app).ok_or("missing live Background Eraser drag")?;
    assert!(app.live_stroke.is_some());
    assert!(!stroke.line);
    assert!(stroke.points.iter().all(|point| point[0] > 630.0), "the preview receives no previous-stroke endpoint");
    tool_event(&mut app, ToolEvent::Up { x: 720.0, y: Y }, Modifiers::SHIFT);

    for x in [520, 575, 630] {
        assert_eq!(alpha(&app, x)?, 1.0, "the gap stays intact at x={x}");
    }
    assert!(alpha(&app, 700)? < 0.1, "the new drag still erases");
    verify_one_step(&app, before)
}

#[test]
fn background_eraser_shift_click_still_connects_to_the_previous_stroke() -> Result<(), String> {
    let mut app = scene()?;
    let before = app.session.active().ok_or("missing document before Shift-click")?.history.past_len();
    tool_event(&mut app, ToolEvent::Down { x: 650.0, y: Y, pressure: 1.0 }, Modifiers::SHIFT);
    tool_event(&mut app, ToolEvent::Up { x: 650.0, y: Y }, Modifiers::SHIFT);

    for x in [520, 575, 630, 650] {
        assert!(alpha(&app, x)? < 0.1, "the connecting line erases at x={x}");
    }
    verify_one_step(&app, before)
}

#[test]
fn background_eraser_shift_drag_returning_to_the_press_does_not_connect() -> Result<(), String> {
    let mut app = scene()?;
    let before = app.session.active().ok_or("missing document before drag")?.history.past_len();
    tool_event(&mut app, ToolEvent::Down { x: 650.0, y: Y, pressure: 1.0 }, Modifiers::SHIFT);
    tool_event(&mut app, ToolEvent::Move { x: 720.0, y: Y, pressure: 1.0 }, Modifiers::SHIFT);
    tool_event(&mut app, ToolEvent::Move { x: 650.0, y: Y, pressure: 1.0 }, Modifiers::SHIFT);
    tool_event(&mut app, ToolEvent::Up { x: 650.0, y: Y }, Modifiers::SHIFT);

    assert_eq!(alpha(&app, 575)?, 1.0, "returning to the press cannot restore the connecting line");
    assert!(alpha(&app, 700)? < 0.1, "the excursion still erases");
    verify_one_step(&app, before)
}
