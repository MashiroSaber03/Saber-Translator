use egui::accesskit::Role;
use egui::{Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;

#[test]
fn either_show_tooltips_preference_controls_the_toolbar() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    let mut h = Harness::builder().with_size(vec2(400.0, 1800.0)).with_step_dt(1.0 / 60.0).build_app(|ui, app| crate::panels::toolbar(app, ui), app);
    h.run_steps(4);
    let brush = h.query_all_by_label_contains("Brush Tool").next().expect("the Brush slot is visible").rect().center();

    for (interface_on, tools_on) in [(true, true), (false, true), (true, false), (true, true)] {
        h.hover_at(Pos2::new(380.0, 1780.0));
        h.state_mut().session.edit_prefs(|p| {
            p.interface.show_tooltips = interface_on;
            p.tools.show_tooltips = tools_on;
        });
        h.run_steps(45);
        h.hover_at(brush);
        h.run_steps(45);
        let shown = h.query_all_by_role(Role::Tooltip).any(|node| node.accesskit_node().label().is_some_and(|label| label.contains("Brush Tool")));
        assert_eq!(shown, interface_on && tools_on, "Interface option {interface_on}, Tools option {tools_on}");
    }
}
