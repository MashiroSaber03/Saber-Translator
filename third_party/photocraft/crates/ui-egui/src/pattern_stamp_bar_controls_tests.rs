//! #12878: the Pattern Stamp's options bar gets Pressure for Opacity after Opacity, Airbrush after
//! Flow, the brush Angle after Airbrush and Pressure for Size at the end. They edit the tool's own
//! brush, Reset Tool puts them back, and the pattern's own Angle is labelled so it reads apart.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

const PRESSURE_OPACITY: &str = "Always use pressure for opacity";
const AIRBRUSH: &str = "Enable airbrush-style build-up effects";
const PRESSURE_SIZE: &str = "Always use pressure for size";

fn bar(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(2200.0, 300.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

/// The centre x of the control named `label` (a caption's text node does not count).
fn x_of(h: &Harness<'static, Box<PhotocraftApp>>, label: &str) -> f32 {
    h.query_all_by_label(label).find(|n| n.accesskit_node().role() != Role::Label).unwrap_or_else(|| panic!("no {label:?} on the bar")).rect().center().x
}

#[test]
fn the_controls_sit_in_order_with_pressure_for_size_last() {
    let h = bar(Tool::PatternStamp);
    let xs = [
        x_of(&h, "Opacity"),
        x_of(&h, PRESSURE_OPACITY),
        x_of(&h, "Flow"),
        x_of(&h, AIRBRUSH),
        x_of(&h, "Angle"),
        x_of(&h, "Pattern Angle"),
        x_of(&h, PRESSURE_SIZE),
    ];
    assert!(xs.windows(2).all(|w| w[0] < w[1]), "left to right: {xs:?}");
}

#[test]
fn the_toggles_and_angle_edit_the_pattern_stamps_own_brush_and_reset_tool_clears_them() {
    let mut h = bar(Tool::PatternStamp);
    for label in [PRESSURE_OPACITY, AIRBRUSH, PRESSURE_SIZE] {
        h.get_by_label(label).click();
        h.run_steps(3);
    }
    let b = &h.state().session.tools.brush;
    assert!(b.pressure_opacity && b.build_up && b.pressure_size);
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": 40.0}})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().session.tools.brush.angle, 40.0);

    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "tool.reset", json!({})).unwrap();
    h.run_steps(3);
    let b = &h.state().session.tools.brush;
    assert!(!b.pressure_opacity && !b.build_up && !b.pressure_size);
    assert_eq!(b.angle, 0.0);
}

#[test]
fn another_tools_brush_is_left_alone() {
    let mut h = bar(Tool::PatternStamp);
    for label in [PRESSURE_OPACITY, AIRBRUSH, PRESSURE_SIZE] {
        h.get_by_label(label).click();
        h.run_steps(3);
    }
    h.state_mut().ui.tool = Tool::Brush;
    h.run_steps(4);
    let b = &h.state().session.tools.brush;
    assert!(!b.pressure_opacity && !b.build_up && !b.pressure_size, "the Brush keeps its own brush");
}
