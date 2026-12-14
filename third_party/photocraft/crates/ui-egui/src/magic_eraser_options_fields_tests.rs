//! #12019: the Magic Eraser's Tolerance (0-255) and Opacity (1-100 %) take whole numbers; a value past the range
//! keeps the closest one with the "Closest value inserted" alert, and the options bar controls carry their tooltips.
//! The Magic Wand's own Tolerance is a separate field (`panels/options_bar/selection.rs`) and is not changed.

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
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1800.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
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

/// The messages of the open alerts.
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

const TOLERANCE_ALERT: &str = "An integer between 0 and 255 is required. Closest value inserted.";
const OPACITY_ALERT: &str = "An integer between 1% and 100% is required. Closest value inserted.";

#[test]
fn tolerance_and_opacity_keep_the_closest_whole_value_with_one_alert() {
    type Read = fn(&PhotocraftApp) -> f32;
    let tolerance: Read = |a| a.ui.tool_options.tolerance;
    let opacity: Read = |a| a.ui.tool_options.magic_eraser_opacity;
    // (field, typed, kept, the alert's message or none)
    let rows: [(&str, &str, f32, Option<&str>, Read); 6] = [
        ("Tolerance", "300", 255.0, Some(TOLERANCE_ALERT), tolerance),
        ("Tolerance", "-5", 0.0, Some(TOLERANCE_ALERT), tolerance),
        ("Tolerance", "0", 0.0, None, tolerance),
        ("Opacity", "150", 100.0, Some(OPACITY_ALERT), opacity),
        ("Opacity", "0", 1.0, Some(OPACITY_ALERT), opacity),
        ("Opacity", "55", 55.0, None, opacity),
    ];
    for (field, typed, kept, message, read) in rows {
        let mut h = bar(Tool::MagicEraser);
        type_into(&mut h, field, typed);
        let what = format!("{field} {typed}");
        assert_eq!(read(h.state()), kept, "{what}: the closest value is kept");
        let shown = alerts(&h);
        match message {
            Some(message) => {
                assert_eq!(shown, [message.to_string()], "{what}: one alert");
                h.get_by_label("OK").click();
                h.run_steps(4);
                assert!(alerts(&h).is_empty(), "{what}: OK closes the alert");
                assert_eq!(read(h.state()), kept, "{what}: the value stays after OK");
            }
            None => assert!(shown.is_empty(), "{what}: no alert, got {shown:?}"),
        }
    }
}

#[test]
fn a_typed_fraction_stores_a_whole_number() {
    for (field, typed) in [("Tolerance", "12.6"), ("Opacity", "40.4")] {
        let mut h = bar(Tool::MagicEraser);
        let read = |h: &H| {
            let o = &h.state().ui.tool_options;
            if field == "Tolerance" { o.tolerance } else { o.magic_eraser_opacity }
        };
        let default = read(&h);
        type_into(&mut h, field, typed);
        let stored = read(&h);
        assert_ne!(stored, default, "{field} {typed}: the typed value was committed");
        assert_eq!(stored, stored.round(), "{field} {typed}: a whole number is stored, got {stored}");
    }
}

#[test]
fn the_options_bar_controls_carry_their_tooltips() {
    let h = bar(Tool::MagicEraser);
    let described = |label: &str| {
        h.query_all_by_label_contains(label)
            .find(|n| matches!(n.accesskit_node().role(), Role::SpinButton | Role::CheckBox))
            .unwrap_or_else(|| panic!("the {label} control"))
            .accesskit_node()
            .description()
            .map(|tip| tip.to_string())
    };
    for (label, tip) in [
        ("Tolerance", "Erase range of similar colors"),
        ("Anti-alias", "Smoothes edge transition"),
        ("Contiguous", "Erase only contiguous pixels"),
        ("Sample All Layers", "Use merged data to determine areas to erase"),
        ("Opacity", "Set opacity for fill"),
    ] {
        assert_eq!(described(label).as_deref(), Some(tip), "{label}");
    }
}
