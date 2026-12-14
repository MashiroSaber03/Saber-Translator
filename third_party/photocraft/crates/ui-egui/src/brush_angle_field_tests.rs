//! #11811: the Brush options bar has the brush Angle field after the Smoothing gear and before
//! Pressure for Size, 0° by default with the tooltip "Set the brush angle". Typed values are whole
//! degrees -180..180, and the field edits the same tip angle as the Brush Settings panel.

use egui::accesskit::Role;
use egui::{Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, Tool};

type H = Harness<'static, Box<PhotocraftApp>>;

/// The options bar of `tool` on a new document, with the dialog host that draws its alerts.
pub(super) fn bar(tool: Tool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(2400.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
            crate::dialogs::run(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

pub(super) fn angle_field<'a>(h: &'a H) -> egui_kittest::Node<'a> {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Angle")).expect("the Angle field")
}

pub(super) fn shown_angle(h: &H) -> Option<f64> {
    angle_field(h).accesskit_node().numeric_value()
}

/// Types `text` into the Angle field and commits it with Enter.
pub(super) fn type_angle(h: &mut H, text: &str) {
    angle_field(h).click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    if text.is_empty() {
        h.key_press(Key::Backspace);
    } else {
        h.event(egui::Event::Text(text.into()));
    }
    h.run_steps(1);
    h.key_press(Key::Enter);
    h.run_steps(4);
}

/// `number` with the system's decimal mark, which the field reads.
pub(super) fn local(number: &str) -> String {
    let mark = craft::i18n::Region::system().decimal.filter(|c| *c == ',').unwrap_or('.');
    number.replace('.', &mark.to_string())
}

/// The messages of the open alerts.
pub(super) fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

pub(super) fn dismiss(h: &mut H) {
    h.get_by_label("OK").click();
    h.run_steps(4);
    assert!(alerts(h).is_empty(), "OK closes the alert");
}

fn angle(h: &H) -> f32 {
    h.state().session.tools.brush.angle
}

#[test]
fn the_angle_sits_after_the_smoothing_gear_and_before_pressure_for_size_at_zero_with_its_tooltip() {
    let h = bar(Tool::Brush);
    let gear = h.get_by_role_and_label(Role::Button, "Smoothing options").rect();
    let field = angle_field(&h);
    let pressure = h.get_by_role_and_label(Role::Button, "Pressure controls size").rect();
    assert!(gear.right() <= field.rect().left(), "the Smoothing gear, then the Angle");
    assert!(field.rect().right() <= pressure.left(), "the Angle, then Pressure for Size");
    assert_eq!(field.accesskit_node().description().as_deref(), Some("Set the brush angle"));
    assert_eq!(shown_angle(&h), Some(0.0), "0° by default");
}

#[test]
fn typed_angles_are_clamped_and_cut_to_whole_degrees() {
    let mut h = bar(Tool::Brush);
    for (typed, kept) in [("400", 180.0), ("-200", -180.0), ("-30", -30.0), (local("45.5").as_str(), 45.0)] {
        type_angle(&mut h, typed);
        assert_eq!(angle(&h), kept, "{typed}");
        if !alerts(&h).is_empty() {
            dismiss(&mut h);
        }
        assert_eq!(shown_angle(&h), Some(f64::from(kept)), "{typed}: the field shows the kept angle");
    }
}

#[test]
fn the_field_and_the_brush_settings_panel_share_the_brush_angle() {
    let mut h = bar(Tool::Brush);
    // The Brush Settings panel edits the brush through this command.
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": 60.0}})).unwrap();
    h.run_steps(2);
    assert_eq!(shown_angle(&h), Some(60.0), "the field shows the panel's angle");
    type_angle(&mut h, "25");
    assert_eq!(angle(&h), 25.0, "the panel reads the field's angle");
}
