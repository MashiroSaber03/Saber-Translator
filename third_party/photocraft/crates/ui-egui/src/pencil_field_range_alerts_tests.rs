//! #11965: on the Pencil's bar, Opacity (1-100) and Smoothing (0-100) typed out of range keep the
//! closest value and show the "Closest value inserted" alert, once, with OK; values in range show
//! none. The Brush also alerts when clamping typed opacity (#16809).

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

fn bar(tool: Tool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(2400.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
            // The alert a field raises is a hosted dialog, drawn by the dialog host.
            crate::dialogs::run(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The messages of the open framework alerts.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_string)).collect()
}

/// Types `text` into the number field named `name` and commits it with Enter.
fn type_into(h: &mut H, name: &str, text: &str) {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().as_deref().is_some_and(|l| l.trim_end_matches(':') == name))
        .unwrap_or_else(|| panic!("the {name} field"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
}

fn ok(h: &mut H) {
    h.get_by_label("OK").click();
    h.run_steps(4);
}

/// Opacity and Smoothing in whole percents.
fn percents(h: &H) -> (f32, f32) {
    let b = &h.state().session.tools.brush;
    ((b.opacity * 100.0).round(), (b.smoothing.amount * 100.0).round())
}

#[test]
fn opacity_and_smoothing_typed_out_of_range_clamp_with_one_alert() {
    for (field, typed, kept) in [("Opacity", "0", 1.0), ("Opacity", "150", 100.0), ("Smoothing", "150", 100.0), ("Smoothing", "-5", 0.0)] {
        let what = format!("{field} {typed}");
        let read = |h: &H| if field == "Opacity" { percents(h).0 } else { percents(h).1 };
        let mut h = bar(Tool::Pencil);
        type_into(&mut h, field, typed);
        assert_eq!(read(&h), kept, "{what}: the closest value is kept");
        let shown = alerts(&h);
        assert_eq!(shown.len(), 1, "{what}: one alert, got {shown:?}");
        assert!(shown[0].contains("Closest value inserted"), "{what}: {shown:?}");
        ok(&mut h);
        assert!(alerts(&h).is_empty(), "{what}: OK closes the alert");
        assert_eq!(read(&h), kept, "{what}: the value stays after OK");
    }
}

#[test]
fn values_in_range_show_no_alert_and_the_field_still_works_after_one() {
    let mut h = bar(Tool::Pencil);
    type_into(&mut h, "Opacity", "40");
    type_into(&mut h, "Smoothing", "25");
    assert!(alerts(&h).is_empty(), "{:?}", alerts(&h));
    assert_eq!(percents(&h), (40.0, 25.0));
    type_into(&mut h, "Opacity", "150");
    ok(&mut h);
    type_into(&mut h, "Opacity", "30");
    assert_eq!(percents(&h).0, 30.0, "the keyboard still edits the field after the alert");
    assert!(alerts(&h).is_empty());
}

#[test]
fn the_brush_clamps_opacity_with_one_alert() {
    let mut h = bar(Tool::Brush);
    type_into(&mut h, "Opacity", "150");
    assert_eq!(percents(&h).0, 100.0);
    let shown = alerts(&h);
    assert_eq!(shown.len(), 1, "one alert, got {shown:?}");
    assert!(shown[0].contains("Closest value inserted"), "{shown:?}");
}
