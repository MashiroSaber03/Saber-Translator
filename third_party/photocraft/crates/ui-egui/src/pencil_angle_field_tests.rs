//! #11964: the Pencil's Angle field edits the Pencil's tip angle, the one the Brush Settings panel
//! shows; before, the field always read 0° and dropped what was typed.

use serde_json::json;

use super::brush_angle_field_tests::{bar, shown_angle, type_angle};
use crate::Tool;

#[test]
fn the_field_and_the_brush_settings_panel_share_the_pencil_angle() {
    let mut h = bar(Tool::Pencil);
    // The Brush Settings panel edits the active tool's brush through this command.
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": 60.0}})).unwrap();
    h.run_steps(2);
    assert_eq!(shown_angle(&h), Some(60.0), "the field shows the panel's angle");
    type_angle(&mut h, "25");
    assert_eq!(h.state().session.tools.brush.angle, 25.0, "the panel reads the field's angle");
}
