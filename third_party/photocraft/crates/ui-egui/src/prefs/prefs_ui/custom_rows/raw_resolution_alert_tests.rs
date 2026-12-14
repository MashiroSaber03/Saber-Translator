//! #18027: RAW Defaults › Resolution in the Preferences window. A value typed past 1 … 999 keeps the closest end and
//! says so once, in an alert with OK; a typed comma is dropped, so "72,5" is 725 and raises no alert. Both as measured
//! in the reference application.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::Value;

use super::super::{apply_window, open_preferences, window_open};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

const ALERT: &str = "A value between 1 and 999 is required. Closest value inserted.";

/// An app with Preferences open on RAW Defaults.
fn window() -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        open_preferences(&mut app, "rawDefaults");
        app
    });
    h.run_steps(4);
    assert!(window_open(h.state()), "Preferences did not open");
    h
}

/// The Resolution field: the page's one number field.
fn field<'a>(h: &'a H) -> egui_kittest::Node<'a> {
    let named = |n: &egui_kittest::Node<'_>| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Resolution");
    let found = h.query_all_by_role(Role::SpinButton).find(named);
    found.unwrap_or_else(|| {
        panic!("no Resolution field among {:?}", h.query_all_by_role(Role::SpinButton).map(|n| n.accesskit_node().label()).collect::<Vec<_>>())
    })
}

/// Types `text` over the field's number and presses `key`, as a person would.
fn type_and_press(h: &mut H, text: &str, key: egui::Key) {
    field(h).click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(key);
    h.run_steps(4);
}

/// Types `text` over the field's number and leaves the field with Tab.
fn type_resolution(h: &mut H, text: &str) {
    type_and_press(h, text, egui::Key::Tab);
}

/// The number the field shows.
fn shown(h: &H) -> String {
    field(h).accesskit_node().value().unwrap_or_default()
}

/// The resolution in the window's draft: what Apply or OK would write.
fn drafted(h: &H) -> Value {
    let open = h.state().framework.dialogs.open_dialogs();
    let values = open.iter().find_map(|d| d.fields.as_ref()?.get("values").cloned()).expect("the Preferences window is open");
    values["rawDefaults"]["resolution"].clone()
}

/// The messages of the alerts on screen.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

/// Clicks OK on the alert, not on the Preferences window under it.
fn ok_on_the_alert(h: &mut H) {
    h.get_by_role(Role::AlertDialog).get_by_label("OK").click();
    h.run_steps(4);
}

#[test]
fn a_value_typed_past_the_range_keeps_the_closest_end_and_alerts_once() {
    for (typed, end) in [("0", 1), ("99999", 999)] {
        let mut h = window();
        type_resolution(&mut h, typed);
        assert_eq!(alerts(&h), [ALERT], "{typed}: the alert says what was done");
        assert_eq!(drafted(&h), end, "{typed}: the closest end is kept");
        h.run_steps(4);
        assert_eq!(alerts(&h).len(), 1, "{typed}: one alert, not one per frame");
        ok_on_the_alert(&mut h);
        assert!(alerts(&h).is_empty(), "{typed}: OK closes the alert");
        assert!(window_open(h.state()), "{typed}: Preferences stays open under the alert");
        assert_eq!(shown(&h), end.to_string(), "{typed}: the field holds the closest end after OK");
        type_resolution(&mut h, "240");
        assert!(alerts(&h).is_empty(), "{typed}, then 240: a value in range raises no alert");
        assert_eq!(drafted(&h), 240);
        apply_window(h.state_mut()).unwrap();
        assert_eq!(h.state().session.prefs().raw_defaults.resolution, 240, "{typed}, then 240: Apply writes the field's value");
    }
}

/// Enter commits the field and is the window's OK in the same pass, so the window that held the alert is gone by
/// the time it would open. The value is still clamped, and the alert still says so.
#[test]
fn enter_in_the_field_still_alerts() {
    let mut h = window();
    type_and_press(&mut h, "0", egui::Key::Enter);
    assert_eq!(alerts(&h), [ALERT]);
    let kept = if window_open(h.state()) { drafted(&h) } else { h.state().session.prefs().raw_defaults.resolution.into() };
    assert_eq!(kept, 1, "the closest end is kept");
}

#[test]
fn a_typed_comma_is_dropped_without_an_alert() {
    let mut h = window();
    type_resolution(&mut h, "72,5");
    assert!(alerts(&h).is_empty(), "725 is in range: {:?}", alerts(&h));
    assert_eq!(drafted(&h), 725);
    assert_eq!(shown(&h), "725");
    apply_window(h.state_mut()).unwrap();
    assert_eq!(h.state().session.prefs().raw_defaults.resolution, 725);
}
