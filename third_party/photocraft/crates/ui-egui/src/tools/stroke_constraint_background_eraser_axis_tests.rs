//! Background Eraser ⇧-drags along the original press's horizontal or vertical axis (#18054).

use egui::{Modifiers, vec2};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::Tool;

fn verify_drag(start: [f64; 2], start_modifiers: Modifiers, moves: &[([f64; 2], Modifiers)], erased: [i32; 2], kept: [i32; 2]) -> Result<(), String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"}))?;
    testing::window(&mut app, vec2(1200.0, 900.0));
    app.ui.tool = Tool::BackgroundEraser;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.session.tools.brush.size = 20.0;
    app.session.tools.brush.smoothing.amount = 0.0;
    let before = app.session.active().ok_or("missing initial document")?.history.past_len();

    let [x, y] = start;
    tool_event(&mut app, ToolEvent::Down { x, y, pressure: 1.0 }, start_modifiers);
    for &([x, y], modifiers) in moves {
        tool_event(&mut app, ToolEvent::Move { x, y, pressure: 1.0 }, modifiers);
    }
    let &([x, y], modifiers) = moves.last().ok_or("missing final move")?;
    tool_event(&mut app, ToolEvent::Up { x, y }, modifiers);

    let after = app.session.active().ok_or("missing document after drag")?;
    let surface = after.active_layer.and_then(|id| after.doc.layer(id)).and_then(photocraft_doc::Layer::surface).ok_or("missing erased layer")?;
    assert!(surface.rgba(erased[0], erased[1])[3] < 0.1, "expected an erased pixel at {erased:?}");
    assert_eq!(surface.rgba(kept[0], kept[1])[3], 1.0, "expected an unchanged pixel at {kept:?}");
    assert_eq!(after.history.past_len(), before + 1);
    assert_eq!(after.history.undo_label(), Some("Background Eraser"));
    Ok(())
}

#[test]
fn background_eraser_shift_drag_locks_to_the_first_axis() -> Result<(), String> {
    let shift = Modifiers::SHIFT;
    verify_drag([100.0, 380.0], shift, &[([500.0, 480.0], shift)], [350, 380], [350, 425])?;
    verify_drag([650.0, 320.0], shift, &[([700.0, 580.0], shift)], [650, 460], [685, 460])?;
    verify_drag([100.0, 380.0], shift, &[([140.0, 380.0], shift), ([145.0, 570.0], shift)], [130, 380], [145, 500])?;
    Ok(())
}

#[test]
fn background_eraser_shift_added_mid_drag_uses_the_initial_press() -> Result<(), String> {
    let shift = Modifiers::SHIFT;
    verify_drag([100.0, 380.0], Modifiers::NONE, &[([250.0, 415.0], Modifiers::NONE), ([300.0, 430.0], shift), ([500.0, 480.0], shift)], [410, 380], [410, 415])
}

#[test]
fn background_eraser_keeps_the_existing_exact_diagonal_lock() {
    let start = [100.0, 100.0];
    let at = [200.0, 200.0];
    let actual = super::constrain(Tool::BackgroundEraser, &mut None, start, start, at, true, 1.0);
    assert!((actual[0] - at[0]).abs() < 1e-9);
    assert!((actual[1] - at[1]).abs() < 1e-9);
}
