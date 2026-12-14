//! #13811: Edit › Fade's Opacity takes whole percents from 0 to 100. Typed text is read without its decimal mark; a
//! typed value past the range becomes the closest end and, once the field is left, shows the range alert. A step is
//! not typed text.

use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::read_typed;
use crate::PhotocraftApp;

const COMMAND: &str = "edit.fade";
const ALERT: &str = "An integer between 0 and 100 is required. Closest value inserted.";

type H = Harness<'static, Box<PhotocraftApp>>;

/// Fade after an Invert, opened from the menu and shown through `dialogs::run`.
fn dialog() -> (H, DialogId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("image.adjustments.invert", json!({})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 900.0))
        .with_step_dt(1.0 / 60.0)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    let ctx = h.ctx.clone();
    let reply = crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    let want = reply["dialog"].as_str().unwrap().to_owned();
    let id = h.state().framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).unwrap();
    h.run_steps(4);
    (h, id)
}

fn opacity(h: &H, id: DialogId) -> f64 {
    let form = h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("Fade is open");
    serde_json::to_value(form.fields()).unwrap()["opacity"].as_f64().expect("an opacity")
}

/// `number` written with the decimal mark the fields read on this system.
fn local(number: &str) -> String {
    let mark = craft::i18n::Region::system().decimal.filter(|c| *c == ',').unwrap_or('.');
    number.replace('.', &mark.to_string())
}

/// Types `text` over the Opacity field's value, without leaving it.
fn type_text(h: &mut H, text: &str) {
    h.get_by_role_and_label(Role::SpinButton, "Opacity").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.run_steps(1);
    h.event(egui::Event::Text(local(text)));
    h.run_steps(1);
}

fn leave(h: &mut H) {
    h.key_press(egui::Key::Tab);
    h.run_steps(4);
}

/// The messages of the open alerts.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

#[test]
fn values_past_the_range_take_the_closest_end_and_alert_once_the_field_is_left() {
    for (typed, closest) in [("150", 100.0), ("101", 100.0), ("-5", 0.0)] {
        let (mut h, id) = dialog();
        type_text(&mut h, typed);
        assert!(alerts(&h).is_empty(), "{typed}: no alert while typing");
        leave(&mut h);
        assert_eq!(opacity(&h, id), closest, "{typed}");
        assert_eq!(alerts(&h), [ALERT], "{typed}: one alert");
    }
}

#[test]
fn whole_values_in_range_are_kept_without_an_alert() {
    for (typed, kept) in [("0", 0.0), ("37", 37.0), ("100", 100.0)] {
        let (mut h, id) = dialog();
        type_text(&mut h, typed);
        leave(&mut h);
        assert_eq!(opacity(&h, id), kept, "{typed}");
        assert!(alerts(&h).is_empty(), "{typed}: {:?}", alerts(&h));
    }
}

#[test]
fn a_typed_fraction_is_read_without_its_decimal_mark() {
    let (mut h, id) = dialog();
    type_text(&mut h, "0.4");
    leave(&mut h);
    assert_eq!(opacity(&h, id), 4.0);
    assert!(alerts(&h).is_empty(), "{:?}", alerts(&h));

    let (mut h, id) = dialog();
    type_text(&mut h, "12.3");
    leave(&mut h);
    assert_eq!(opacity(&h, id), 100.0, "12.3 reads as 123");
    assert_eq!(alerts(&h), [ALERT]);
}

#[test]
fn an_arrow_step_moves_by_a_whole_percent_without_an_alert() {
    let (mut h, id) = dialog();
    type_text(&mut h, "50");
    leave(&mut h);
    h.get_by_role_and_label(Role::SpinButton, "Opacity").click();
    h.run_steps(2);
    h.key_press(egui::Key::ArrowUp);
    h.run_steps(3);
    leave(&mut h);
    assert!(opacity(&h, id) > 50.0, "the step moved it");
    assert_eq!(opacity(&h, id).fract(), 0.0, "a whole percent");
    assert!(alerts(&h).is_empty(), "{:?}", alerts(&h));
}

#[test]
fn typed_text_drops_the_decimal_mark_and_text_that_is_not_a_number_reads_nothing() {
    assert_eq!(read_typed("0.40"), Some(40.0), "trailing zeros count");
    assert_eq!(read_typed("0,4"), Some(4.0));
    assert_eq!(read_typed("1.0"), Some(10.0));
    assert_eq!(read_typed("abc"), None);
}
