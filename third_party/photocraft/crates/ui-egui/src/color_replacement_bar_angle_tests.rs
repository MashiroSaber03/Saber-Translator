//! #11929: the Color Replacement options bar ends with the brush Angle field and the Pressure for Size
//! toggle, after Anti-alias. Both edit the tool's own brush, the one the Brush Settings panel shows;
//! typed angles are whole degrees -180..180 with the reference application's alerts.

use egui::accesskit::{Role, Toggled};
use egui::{Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, Tool};

type H = Harness<'static, Box<PhotocraftApp>>;

const PRESSURE: &str = "Always use pressure for size";
const RANGE_ALERT: &str = "An integer between -180 ° and 180 ° is required. Closest value inserted.";
const INVALID_ALERT: &str = "Invalid numeric entry. An integer between -180 ° and 180 ° is required. Restored last valid value.";

fn bar() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1800.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
            crate::dialogs::run(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

fn select(h: &mut H, tool: Tool) {
    h.state_mut().ui.tool = tool;
    h.run_steps(3);
}

fn angle_field<'a>(h: &'a H) -> egui_kittest::Node<'a> {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Angle")).expect("the Angle field")
}

fn shown_angle(h: &H) -> Option<f64> {
    angle_field(h).accesskit_node().numeric_value()
}

fn pressure_on(h: &H) -> bool {
    h.get_by_role_and_label(Role::Button, PRESSURE).accesskit_node().toggled() == Some(Toggled::True)
}

fn type_angle(h: &mut H, text: &str) {
    angle_field(h).click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(Key::Enter);
    h.run_steps(4);
}

/// `number` with the system's decimal mark, which the field reads.
fn local(number: &str) -> String {
    let mark = craft::i18n::Region::system().decimal.filter(|c| *c == ',').unwrap_or('.');
    number.replace('.', &mark.to_string())
}

/// The messages of the open alerts.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

fn dismiss(h: &mut H) {
    h.get_by_label("OK").click();
    h.run_steps(4);
    assert!(alerts(h).is_empty(), "OK closes the alert");
}

#[test]
fn angle_and_pressure_for_size_follow_anti_alias_with_the_reference_defaults_and_tooltips() {
    let mut h = bar();
    select(&mut h, Tool::ColorReplacement);
    let anti_alias = h.get_by_label("Anti-alias").rect();
    let angle = angle_field(&h);
    let pressure = h.get_by_role_and_label(Role::Button, PRESSURE);
    assert!(anti_alias.right() <= angle.rect().left(), "Anti-alias, then Angle");
    assert!(angle.rect().right() <= pressure.rect().left(), "Angle, then Pressure for Size");
    assert_eq!(angle.accesskit_node().description().as_deref(), Some("Set the brush angle"));
    assert_eq!(pressure.accesskit_node().description().as_deref(), Some("Always use Pressure for Size. When off, Brush Preset controls pressure"));
    assert_eq!(shown_angle(&h), Some(0.0), "0° by default");
    assert!(!pressure_on(&h), "Pressure for Size is off by default");
}

#[test]
fn typed_angles_are_clamped_and_truncated_with_the_reference_alerts() {
    let mut h = bar();
    select(&mut h, Tool::ColorReplacement);
    for (typed, kept) in [("400", 180.0), ("-200", -180.0)] {
        type_angle(&mut h, typed);
        assert_eq!(h.state().session.tools.brush.angle, kept, "{typed}: the closest value is kept");
        assert_eq!(alerts(&h), [RANGE_ALERT], "{typed}");
        dismiss(&mut h);
        assert_eq!(h.state().session.tools.brush.angle, kept, "{typed}: the value stays after OK");
    }
    type_angle(&mut h, &local("45.5"));
    assert_eq!(h.state().session.tools.brush.angle, 45.0, "a fraction is truncated");
    assert!(alerts(&h).is_empty(), "45.5 is in range: no alert");

    type_angle(&mut h, "abc");
    assert_eq!(alerts(&h), [INVALID_ALERT], "a non-number");
    dismiss(&mut h);
    assert_eq!(h.state().session.tools.brush.angle, 45.0, "a non-number keeps the last value");
    assert_eq!(shown_angle(&h), Some(45.0), "the field shows the last valid value again");
}

#[test]
fn both_controls_write_the_color_replacement_brush_only_and_share_it_with_brush_settings() {
    let mut h = bar();
    // Color Replacement's brush exists from its first use on (that use takes the live tip); only
    // then does the Brush get values of its own.
    select(&mut h, Tool::ColorReplacement);
    select(&mut h, Tool::Brush);
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": -30.0, "pressureSize": true}})).unwrap();
    select(&mut h, Tool::ColorReplacement);
    assert_eq!(shown_angle(&h), Some(0.0), "Color Replacement shows its own brush, not the Brush's");
    assert!(!pressure_on(&h));

    // The Brush Settings panel edits the active tool's brush through this command.
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": 60.0}})).unwrap();
    h.run_steps(2);
    assert_eq!(shown_angle(&h), Some(60.0), "the field shows the panel's angle");
    type_angle(&mut h, "25");
    h.get_by_role_and_label(Role::Button, PRESSURE).click();
    h.run_steps(2);
    let brush = &h.state().session.tools.brush;
    assert_eq!((brush.angle, brush.pressure_size), (25.0, true), "the panel reads the same brush");

    select(&mut h, Tool::Brush);
    let brush = &h.state().session.tools.brush;
    assert_eq!((brush.angle, brush.pressure_size), (-30.0, true), "the Brush keeps its own values");
    select(&mut h, Tool::ColorReplacement);
    assert_eq!(shown_angle(&h), Some(25.0));
    assert!(pressure_on(&h), "Color Replacement keeps its own values");
}
