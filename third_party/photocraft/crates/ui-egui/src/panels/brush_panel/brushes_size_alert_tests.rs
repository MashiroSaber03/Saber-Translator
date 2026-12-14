//! #17656: the Brushes panel's Size field alerts on an entry past 1..5000 px (and takes the closest value) or one
//! that is not a number (and keeps the size); valid entries and a number followed by letters change it silently.

use crate::app::framework::BuildApp;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

use super::*;

fn panel() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("tools.setBrush", json!({"brush": {"size": 37}})).unwrap();
    app.ui.tool = crate::state::Tool::Brush;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(400.0, 700.0)).with_step_dt(1.0 / 60.0).build_app(
        move |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            (crate::panels::registry::entry("brushes").expect("the Brushes panel").body)(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// Types `text` over the Size field's text and presses Enter.
fn enter(h: &mut Harness<'static, Box<PhotocraftApp>>, text: &str) {
    h.get_all_by_role(egui::accesskit::Role::SpinButton).next().expect("the Size field").click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
}

fn alerts(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().framework.dialogs.open_dialogs().len()
}

fn size(h: &Harness<'static, Box<PhotocraftApp>>) -> f32 {
    h.state().session.tools.brush.size
}

#[test]
fn a_size_past_either_end_takes_the_closest_value_with_the_range_alert() {
    for (typed, kept) in [("0", 1.0), ("-7", 1.0), ("5001", 5000.0)] {
        let mut h = panel();
        enter(&mut h, typed);
        assert_eq!(size(&h), kept, "{typed}: the closest value");
        assert_eq!(alerts(&h), 1, "{typed}: one alert");
    }
}

#[test]
fn text_that_is_not_a_number_alerts_and_keeps_the_size() {
    let mut h = panel();
    enter(&mut h, "abc");
    assert_eq!(size(&h), 37.0, "the last valid size stays");
    assert_eq!(alerts(&h), 1, "one alert");
}

#[test]
fn valid_entries_and_a_leading_number_change_the_size_without_an_alert() {
    for (typed, kept) in [("120", 120.0), ("5000", 5000.0), ("12abc", 12.0)] {
        let mut h = panel();
        enter(&mut h, typed);
        assert_eq!(size(&h), kept, "{typed}");
        assert_eq!(alerts(&h), 0, "{typed}: no alert");
    }
}
