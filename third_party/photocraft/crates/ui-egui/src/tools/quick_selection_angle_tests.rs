//! #12926: the Quick Selection options bar has the brush Angle field after the brush chip, 0° by
//! default, whole degrees -180..180 (fractions rounded, the reference's alert past the range). It is
//! the brush tip's angle, the value the Brush Settings panel shows, and each edit is one
//! `tools.setBrush`.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const RANGE_ALERT: &str = "An integer between -180 ° and 180 ° is required. Closest value inserted.";

/// The options bar with Quick Selection active (and its measured brush after Reset Tool), and the
/// dialog host its alerts open on.
fn bar() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = Tool::QuickSelection;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, crate::tools::tool_reset::RESET, json!({})).unwrap();
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1800.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
            crate::dialogs::run(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The bar's Angle field.
fn angle_field<'a>(h: &'a H) -> egui_kittest::Node<'a> {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Angle")).expect("the Angle field")
}

fn shown_angle(h: &H) -> Option<f64> {
    angle_field(h).accesskit_node().numeric_value()
}

fn type_angle(h: &mut H, text: &str) {
    angle_field(h).click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
}

/// `whole` and `fraction` written with the decimal symbol the app's number fields read ("12,5" on a comma region).
fn decimal(whole: &str, fraction: &str) -> String {
    let format = crate::i18n::framework_i18n().format();
    let symbol: String = format.number_ungrouped(0.5, 1).chars().filter(|c| !c.is_ascii_digit()).collect();
    format!("{whole}{symbol}{fraction}")
}

/// The messages of the open framework alerts.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_string)).collect()
}

#[test]
fn the_angle_field_follows_the_brush_chip_at_0_before_sample_all_layers() {
    let h = bar();
    let chip = h.get_all_by_role(Role::ComboBox).next().expect("the brush chip").rect();
    let angle = angle_field(&h).rect();
    let sample_all = h.get_by_label("Sample All Layers").rect();
    assert!(chip.right() <= angle.left() && angle.right() <= sample_all.left(), "brush chip, Angle, Sample All Layers");
    assert_eq!(shown_angle(&h), Some(0.0), "the field shows 0°");
}

#[test]
fn typed_angles_are_whole_degrees_and_out_of_range_ones_take_the_closest_with_the_alert() {
    // (typed, kept, alerts)
    for (typed, kept, alerted) in
        [("400".to_owned(), 180.0, true), ("-200".to_owned(), -180.0, true), (decimal("12", "5"), 13.0, false), ("45".to_owned(), 45.0, false)]
    {
        let mut h = bar();
        type_angle(&mut h, &typed);
        assert_eq!(h.state().session.tools.brush.angle, kept, "{typed}: the kept value");
        let shown = alerts(&h);
        if !alerted {
            assert!(shown.is_empty(), "{typed}: no alert, got {shown:?}");
            continue;
        }
        assert_eq!(shown, [RANGE_ALERT], "{typed}");
        h.get_by_label("OK").click();
        h.run_steps(4);
        assert!(alerts(&h).is_empty(), "{typed}: OK closes the alert");
        assert_eq!(h.state().session.tools.brush.angle, kept, "{typed}: the value stays after OK");
    }
}

#[test]
fn the_field_and_the_brush_settings_share_the_tip_angle_one_command_per_edit() {
    let mut h = bar();
    // The Brush Settings panel's Angle sends this command.
    h.state_mut().run("tools.setBrush", json!({"brush": {"angle": 60.0}})).unwrap();
    h.run_steps(2);
    assert_eq!(shown_angle(&h), Some(60.0), "the field shows the panel's angle");
    let journal = h.state().session.journal.len();
    type_angle(&mut h, "-30");
    assert_eq!(h.state().session.tools.brush.angle, -30.0, "the field sets the tip angle");
    let state = h.state();
    let ids: Vec<&str> = state.session.journal[journal..].iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["tools.setBrush"], "the edit is one brush command");
}
