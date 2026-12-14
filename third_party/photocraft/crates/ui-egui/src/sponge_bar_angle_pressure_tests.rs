//! #13026: the Sponge's options bar edits the Sponge's own brush, like the Brush Settings panel.

use egui::accesskit::Role;
use egui_kittest::kittest::Queryable;
use photocraft_engine::actions_cmds::ActionsExt as _;
use serde_json::json;

use crate::Tool;
use crate::dodge_bar_angle_pressure_tests::{PRESSURE, affected_height, assert_controls, bar, check_angle_range, select, toggle_pressure, type_angle};

#[test]
fn sponge_bar_edits_its_own_brush_and_records_each_gesture() {
    let mut h = bar();
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": -30.0, "pressureSize": true}})).unwrap();
    select(&mut h, Tool::Sponge);
    assert_controls(&h, 0.0, false);

    // Mode, Flow, Angle, Vibrance, Pressure for Size, left to right.
    let flow = h.get_by_role_and_label(Role::SpinButton, "Flow").rect();
    let angle = h.get_by_role_and_label(Role::SpinButton, "Angle").rect();
    let vibrance = h.get_by_role_and_label(Role::CheckBox, "Vibrance").rect();
    let pressure = h.get_by_role_and_label(Role::Button, PRESSURE).rect();
    assert!(flow.right() <= angle.left() && angle.right() <= vibrance.left() && vibrance.right() <= pressure.left());

    let app = h.state_mut();
    let past_len = app.session.active().unwrap().history.past_len();
    app.run("actions.record", json!({"name": "Set sponge brush"})).unwrap();
    type_angle(&mut h, "-45");
    toggle_pressure(&mut h);
    assert_controls(&h, -45.0, true);
    let app = h.state_mut();
    app.run("actions.stop", json!({})).unwrap();
    let recorded = app.session.actions().list.actions().iter().find(|action| action.name == "Set sponge brush").expect("the recorded brush action");
    assert_eq!(recorded.steps.len(), 2, "one recorded step per edit");
    assert!(recorded.steps.iter().all(|step| step.command == "tools.setBrush"));
    assert_eq!(app.session.active().unwrap().history.past_len(), past_len, "brush controls do not change document History");

    // The other tools keep their own brushes.
    select(&mut h, Tool::Dodge);
    assert_controls(&h, 0.0, false);
    select(&mut h, Tool::Brush);
    let brush = &h.state().session.tools.brush;
    assert_eq!((brush.angle, brush.pressure_size), (-30.0, true));
    select(&mut h, Tool::Sponge);
    assert_controls(&h, -45.0, true);

    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "tool.reset", json!({})).unwrap();
    h.run_steps(3);
    assert_controls(&h, 0.0, false);
}

#[test]
fn sponge_angle_range_clamps_and_opens_one_alert() {
    check_angle_range(Tool::Sponge);
}

#[test]
fn sponge_stroke_uses_the_bar_angle_and_pressure() {
    let mut h = bar();
    select(&mut h, Tool::Sponge);
    let app = h.state_mut();
    app.run("edit.fill", json!({"color": "#c04040"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 24.0, "hardness": 1.0, "roundness": 0.5}})).unwrap();
    let default_low = affected_height(app, "paint.sponge", 18, 0.25);
    let default_full = affected_height(app, "paint.sponge", 48, 1.0);
    assert!(default_full > 0);
    assert_eq!(default_low, default_full, "with the toggle off, pressure does not change size");

    toggle_pressure(&mut h);
    let small = affected_height(h.state_mut(), "paint.sponge", 78, 0.25);
    assert!((1..default_full).contains(&small), "with the toggle on, the low-pressure dab is narrower");

    type_angle(&mut h, "90");
    let rotated = affected_height(h.state_mut(), "paint.sponge", 118, 1.0);
    assert!(rotated > default_full, "turning the elliptical tip makes its mark taller");
}
