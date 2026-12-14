use egui::Modifiers;
use photocraft_geom::Rect;
use serde_json::json;

use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

use super::move_hover_auto_select_off_tests::paint;

/// Red, Blue and Green (top) overlap; at (130, 130) Green is the topmost layer.
#[test]
fn rollover_skips_the_active_layer_and_outlines_others() {
    let mut h = harness(Tool::Move);
    let app = h.state_mut();
    let red = paint(app, Rect::new(60, 60, 140, 140));
    let blue = paint(app, Rect::new(90, 90, 170, 170));
    let green_bounds = Rect::new(120, 120, 200, 200);
    let green = paint(app, green_bounds);
    app.ui.tool_options.move_auto_select = true;
    h.run_steps(2);

    // Green active, Green on top under the pointer: no outline.
    h.state_mut().run("layer.select", json!({"layer": green.0})).unwrap();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, None);
    assert_eq!(super::target(h.state_mut(), Some([130.0, 130.0]), false, false), None);

    // Blue active, Green on top: Green is outlined as usual, also from the cached hit.
    h.state_mut().run("layer.select", json!({"layer": blue.0})).unwrap();
    hover(&mut h, 130.0, 130.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, Some(green));
    assert_eq!(super::target(h.state_mut(), Some([130.0, 130.0]), false, false), Some(green_bounds));

    // Blue active and topmost where Green doesn't reach: no outline; Red elsewhere still is.
    hover(&mut h, 100.0, 100.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, None);
    hover(&mut h, 70.0, 70.0, Modifiers::NONE);
    assert_eq!(h.state().canvas_hover_layer, Some(red));
}
