//! #17375: Radial... and Mandala... in the painting symmetry menu ask for a Segment Count in the Radial Symmetry and
//! Mandala Symmetry dialogs (Radial 2 to 12, default 5; Mandala 3 to 10, default 3), open at the default every time,
//! clamp a typed count with the range alert, and paint the turned (Radial) or turned and mirrored (Mandala) copies.
//! Cancel and Escape change nothing.

use craft::draw::ui::symmetry::{SymmetryCommand, SymmetryMode as FwMode};
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// An 800 x 600 white document with the Brush picked, shown through `dialogs::run`.
fn harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.ui.tool = Tool::Brush;
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 900.0))
        .with_step_dt(1.0 / 60.0)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(2);
    h
}

/// Picks `mode` in the symmetry menu, as its row does.
fn pick(h: &mut H, mode: FwMode) {
    let ctx = h.ctx.clone();
    super::pick(h.state_mut(), &ctx, SymmetryCommand::Mode(mode));
    h.run_steps(4);
}

/// The open Segment Count dialog's count, `None` when none is open.
fn count(h: &H) -> Option<f64> {
    h.state().framework.dialogs.get::<HostedParamDialog>().and_then(|d| d.fields().number("segments"))
}

/// Types `text` over the Segment Count and leaves the field with Tab.
fn type_and_tab(h: &mut H, text: &str) {
    h.get_by_role_and_label(Role::SpinButton, "Segment Count").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.run_steps(1);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(4);
}

/// The messages of the open alerts.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

fn press(h: &mut H, label: &str) {
    h.get_by_role_and_label(Role::Button, label).click();
    h.run_steps(4);
}

fn symmetry(h: &H) -> serde_json::Value {
    photocraft_engine::inspect::document(h.state().session.active().unwrap())["symmetry"].clone()
}

fn history(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

/// Whether the pixel at `degrees` clockwise from straight up, 200 px from the centre (400, 300), is painted.
fn painted_at(h: &H, degrees: f64) -> bool {
    let a = degrees.to_radians();
    let (x, y) = ((400.0 + 200.0 * a.sin()).round() as i32, (300.0 - 200.0 * a.cos()).round() as i32);
    let st = h.state().session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[0] < 0.5
}

/// One Brush dab 20 degrees clockwise from straight up.
fn dab(h: &mut H) {
    let a = 20f64.to_radians();
    let at = [400.0 + 200.0 * a.sin(), 300.0 - 200.0 * a.cos()];
    h.state_mut().run("paint.stroke", json!({"points": [at], "size": 9, "hardness": 1.0, "color": "#000000"})).unwrap();
}

#[test]
fn radial_and_mandala_open_their_dialogs_at_the_default_and_change_nothing_yet() {
    for (mode, title, default) in [(FwMode::Radial, "Radial Symmetry", 5.0), (FwMode::Mandala, "Mandala Symmetry", 3.0)] {
        let mut h = harness();
        pick(&mut h, mode);
        assert!(h.query_by_role_and_label(Role::Dialog, title).is_some(), "{title} is open");
        assert_eq!(count(&h), Some(default), "{title}");
        assert!(symmetry(&h).is_null(), "{title}: picking the row alone sets no symmetry");
    }
}

#[test]
fn a_count_past_the_range_takes_the_closest_end_with_the_range_alert() {
    for (mode, typed, closest, alert) in [
        (FwMode::Radial, "99", 12.0, "An integer between 2 and 12 is required. Closest value inserted."),
        (FwMode::Radial, "1", 2.0, "An integer between 2 and 12 is required. Closest value inserted."),
        (FwMode::Mandala, "13", 10.0, "An integer between 3 and 10 is required. Closest value inserted."),
    ] {
        let mut h = harness();
        pick(&mut h, mode);
        type_and_tab(&mut h, typed);
        assert_eq!(count(&h), Some(closest), "{mode:?} {typed}");
        assert_eq!(alerts(&h), [alert], "{mode:?} {typed}");
    }
}

#[test]
fn ok_sets_the_count_and_the_next_open_starts_at_the_default_again() {
    let mut h = harness();
    pick(&mut h, FwMode::Radial);
    type_and_tab(&mut h, "6");
    press(&mut h, "OK");
    assert_eq!((symmetry(&h)["mode"].as_str(), symmetry(&h)["axes"].as_u64()), (Some("radial"), Some(6)));
    pick(&mut h, FwMode::Radial);
    assert_eq!(count(&h), Some(5.0), "the count is not remembered");
}

#[test]
fn radial_6_paints_six_turned_copies_in_one_history_state() {
    let mut h = harness();
    pick(&mut h, FwMode::Radial);
    type_and_tab(&mut h, "6");
    press(&mut h, "OK");
    let before = history(&h);
    dab(&mut h);
    assert_eq!(history(&h), before + 1, "one history state");
    for k in 0..6 {
        let at = 20.0 + 60.0 * f64::from(k);
        assert!(painted_at(&h, at), "a copy at {at} degrees");
    }
    assert!(!painted_at(&h, 340.0), "Radial turns the stroke and does not mirror it");
}

#[test]
fn mandala_4_paints_eight_turned_and_mirrored_copies_in_one_history_state() {
    let mut h = harness();
    pick(&mut h, FwMode::Mandala);
    type_and_tab(&mut h, "4");
    press(&mut h, "OK");
    let before = history(&h);
    dab(&mut h);
    assert_eq!(history(&h), before + 1, "one history state");
    for k in 0..4 {
        for at in [20.0 + 90.0 * f64::from(k), 340.0 + 90.0 * f64::from(k)] {
            assert!(painted_at(&h, at % 360.0), "a copy at {} degrees", at % 360.0);
        }
    }
    assert!(!painted_at(&h, 45.0), "nothing between the copies");
}

#[test]
fn cancel_and_escape_leave_the_symmetry_and_the_history_as_they_were() {
    for leave in ["Cancel", "Escape"] {
        let mut h = harness();
        h.state_mut().run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
        let (kept, past) = (symmetry(&h), history(&h));
        pick(&mut h, FwMode::Mandala);
        type_and_tab(&mut h, "7");
        if leave == "Cancel" {
            press(&mut h, "Cancel");
        } else {
            h.key_press(egui::Key::Escape);
            h.run_steps(4);
        }
        assert!(h.state().framework.dialogs.get::<HostedParamDialog>().is_none(), "{leave} closes the dialog");
        assert_eq!(symmetry(&h), kept, "{leave}");
        assert_eq!(history(&h), past, "{leave}");
    }
}
