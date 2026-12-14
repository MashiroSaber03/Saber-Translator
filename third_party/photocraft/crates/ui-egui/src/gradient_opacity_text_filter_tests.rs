//! #18642: the Classic gradient's Opacity field drops every typed character but the digits, `-` and the locale's decimal
//! separator before it reads the value: "a7" is 7, "1e2" is 12, "+20" is 20, and the other separator is dropped, so with
//! a decimal comma "33.6" reads 336 and is kept as 100. Text without a digit is ignored.

use craft::behavior::{Codec, NotAValue, NumberCodec, Reader};
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// The options bar of the Classic gradient at Opacity 50.
fn bar() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = true;
    app.ui.tool_options.fill_opacity = 50.0;
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1800.0, 300.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(move |ui, app: &mut Box<PhotocraftApp>| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

/// Types `text` into the Opacity field and commits it with Enter.
fn type_opacity(h: &mut Harness<'static, Box<PhotocraftApp>>, text: &str) {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().as_deref().is_some_and(|l| l.trim_end_matches(':') == "Opacity"))
        .expect("the Opacity field")
        .click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
}

/// The test locale reads `.` as the decimal separator, so the comma is the one dropped.
#[test]
fn typed_text_keeps_only_digits_minus_and_the_decimal_separator() {
    let rows: [(&str, f32); 10] =
        [("a7", 7.0), ("5%", 5.0), ("50abc", 50.0), ("1e2", 12.0), ("+20", 20.0), (" 7", 7.0), ("1,5", 15.0), ("12,34", 100.0), ("200%", 100.0), ("abc", 50.0)];
    for (typed, kept) in rows {
        let mut h = bar();
        type_opacity(&mut h, typed);
        assert_eq!(h.state().ui.tool_options.fill_opacity, kept, "{typed:?}");
    }
}

/// With a decimal comma the period is dropped: "33.6" reads 336, past the field's 100.
#[test]
fn a_decimal_comma_drops_the_period() {
    let codec = NumberCodec::new(Reader::new().decimal(','), 3).filtered_decimal();
    for (typed, read) in [("a7", 7.0), ("5%", 5.0), ("50abc", 50.0), ("1e2", 12.0), ("+20", 20.0), ("0.4", 4.0), (" 7", 7.0), ("50,5", 50.5)] {
        assert_eq!(codec.parse(typed, &None), Ok(Some(read)), "{typed:?}");
    }
    for (typed, read) in [("33.6", 336.0), ("99.5", 995.0), ("100.6", 1006.0), ("200%", 200.0)] {
        assert_eq!(codec.parse(typed, &None), Ok(Some(read)), "{typed:?}");
        assert!(read > 100.0, "{typed:?} is past the range, which keeps 100");
    }
    assert_eq!(codec.parse("abc", &None), Err(NotAValue), "no digit: ignored");
}
