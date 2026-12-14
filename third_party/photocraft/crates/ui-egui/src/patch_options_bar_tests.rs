//! #12128: Content-Aware Patch uses the same whole-number ranges for typing and its popup sliders.
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::i18n::Lang;
use crate::state::Tool;

type Bar = Harness<'static, Box<PhotocraftApp>>;

fn bar() -> Bar {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = Tool::Patch;
    app.ui.tool_options.patch_content_aware = true;
    let mut h =
        Harness::builder().with_size(egui::vec2(1500.0, 520.0)).with_context_setup(|ctx| PhotocraftApp::setup_context(ctx, Default::default())).build_ui_state(
            |ui, app| {
                let _language = crate::i18n::language_scope(Lang::EN);
                crate::panels::options_bar(app, ui);
                crate::dialogs::run(app, ui);
            },
            app,
        );
    h.run_steps(4);
    h
}

fn number(h: &Bar, field: &str) -> f64 {
    h.get_by_role_and_label(Role::SpinButton, field).accesskit_node().numeric_value().expect("the field has a number")
}

#[test]
fn patch_structure_and_color_sliders_change_the_whole_number_fields() {
    for (field, low, high) in [("Structure", 1.0, 7.0), ("Color", 0.0, 10.0)] {
        let mut h = bar();
        let before = number(&h, field);
        let center = h.get_by_role_and_label(Role::SpinButton, field).rect().center();
        let arrows: Vec<_> = h.query_all_by_role_and_label(Role::Button, "Slider").collect();
        assert_eq!(arrows.len(), 2, "the two Content-Aware Patch fields have slider buttons");
        arrows
            .into_iter()
            .min_by(|left, right| left.rect().center().distance(center).total_cmp(&right.rect().center().distance(center)))
            .expect("the field's slider button")
            .click();
        h.run_steps(4);
        let rect = h.get_by_role(Role::Slider).rect();
        let start = rect.center();
        let end = egui::pos2(rect.left() + rect.width() * 0.9, rect.center().y);
        h.hover_at(start);
        h.drag_at(start);
        h.run_steps(2);
        h.hover_at(end);
        h.run_steps(2);
        h.drop_at(end);
        h.run_steps(3);
        let after = number(&h, field);
        assert!(after > before && (low..=high).contains(&after), "{field}: {before} to {after}");
        assert_eq!(after.fract(), 0.0, "{field} stays a whole number");
    }
}

#[test]
fn patch_structure_and_color_clamp_typed_values_and_show_the_existing_alert() {
    for (field, typed, low, high, expected) in
        [("Structure", "99", 1, 7, 7.0), ("Structure", "0", 1, 7, 1.0), ("Color", "99", 0, 10, 10.0), ("Color", "-5", 0, 10, 0.0)]
    {
        let mut h = bar();
        h.get_by_role_and_label(Role::SpinButton, field).click();
        h.run_steps(1);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text(typed.into()));
        h.run_steps(1);
        h.key_press(egui::Key::Enter);
        h.run_steps(3);
        let alerts: Vec<_> =
            h.state().framework.dialogs.open_dialogs().into_iter().filter_map(|dialog| dialog.fields?.get("message")?.as_str().map(str::to_owned)).collect();
        let message = format!("An integer between {low} and {high} is required. Closest value inserted.");
        assert_eq!(alerts, [message], "{field} {typed}");
        h.get_by_label("OK").click();
        h.run_steps(3);
        assert_eq!(number(&h, field), expected);
    }
}
