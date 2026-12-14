//! The shape options bar identifies a stroke width range alert independently of the active tool.

use craft::draw::ui::shape::VectorMode;
use egui::{Event, Key, Modifiers, accesskit::Role, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, state::Tool};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn bar(tool: Tool) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    app.ui.tool_options.vector_mode = VectorMode::Shape;
    app.ui.tool_options.stroke_width = 12.0;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1600.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
            crate::dialogs::run(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

fn type_value(h: &mut AppHarness, field: &str, text: &str, commit: Key) {
    h.query_all_by_role(Role::SpinButton)
        .find(|node| node.accesskit_node().label().is_some_and(|label| label.trim_end_matches(':').eq_ignore_ascii_case(field)))
        .unwrap_or_else(|| panic!("missing {field} field"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    h.event(Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(commit);
    h.run_steps(3);
}

#[test]
fn stroke_width_alert_uses_the_application_title_and_keeps_the_clamped_width() {
    for tool in [Tool::Rectangle, Tool::EllipseShape, Tool::Triangle, Tool::Polygon, Tool::Star, Tool::Line, Tool::CustomShape, Tool::Pen] {
        let mut h = bar(tool);
        for (typed, kept) in [("300", 288.0), ("-1", 0.0), ("-1", 0.0)] {
            type_value(&mut h, "Stroke width", typed, Key::Enter);
            assert_eq!(h.state().ui.tool_options.stroke_width, kept, "{tool:?}: {typed} clamps");
            let alert = h.get_by_role(Role::AlertDialog);
            assert_eq!(alert.accesskit_node().label().as_deref(), Some("PhotoCraft"), "{tool:?}: stroke width alert title");
            let dialogs = h.state().framework.dialogs.open_dialogs();
            assert_eq!(dialogs.len(), 1, "{tool:?}: one alert");
            let message = &dialogs[0].fields.as_ref().unwrap()["message"];
            assert!(message.as_str().is_some_and(|message| message.contains("Closest value inserted")), "{tool:?}: {message}");
            alert.get_by_role_and_label(Role::Button, "OK").click();
            h.run_steps(3);
            assert!(h.query_by_role(Role::AlertDialog).is_none());
        }
    }
}

#[test]
fn geometry_alerts_still_name_the_field() {
    for (tool, field, typed) in [
        (Tool::Rectangle, "Radius", "-1"),
        (Tool::Line, "Weight", "0"),
        (Tool::Polygon, "Sides", "101"),
        (Tool::Star, "Sides", "25"),
        (Tool::Star, "Sides", "1000"),
    ] {
        let mut h = bar(tool);
        type_value(&mut h, field, typed, Key::Tab);
        h.get_by_role_and_label(Role::AlertDialog, field);
    }
}
