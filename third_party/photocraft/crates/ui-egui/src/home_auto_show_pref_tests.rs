//! #19554: auto-show controls entering Home, not closing the Home already on screen.

use egui::Key;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::ChromeState;
use crate::{PhotocraftApp, theme::AppTheme};

type H = Harness<'static, Box<PhotocraftApp>>;

fn app(auto_show: bool) -> H {
    let mut session = photocraft_engine::Session::new();
    session.edit_prefs(|prefs| prefs.general.auto_show_home_screen = auto_show);
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), session, Default::default());
        app.background_jobs = false;
        app
    });
    h.run_steps(6);
    h
}

fn pref(h: &mut H, value: bool) {
    h.state_mut().run("prefs.set", json!({"path":"general.autoShowHomeScreen", "value":value})).unwrap();
    h.run_steps(6);
}

fn assert_home(h: &mut H, visible: bool) {
    assert_eq!(h.state_mut().home_screen_up(), visible);
    assert_eq!(h.query_all_by_label_contains("Drop an image or PSD anywhere").next().is_some(), visible, "actual Home content matches the state");
}

fn click_home(h: &mut H) {
    h.query_all_by_label("Home").min_by(|a, b| a.rect().min.y.total_cmp(&b.rect().min.y)).expect("the Home control").click();
    h.run_steps(6);
}

#[test]
fn prefs_set_off_keeps_the_already_visible_home_until_escape() {
    let mut h = app(true);
    assert_home(&mut h, true);
    pref(&mut h, false);
    assert!(!h.state().session.prefs().general.auto_show_home_screen);
    assert_home(&mut h, true);
    h.key_press(Key::Escape);
    h.run_steps(6);
    assert_home(&mut h, false);
    assert!(h.state().session.documents().is_empty());
    assert!(!h.state().session.prefs().general.auto_show_home_screen);
}

#[test]
fn preferences_ok_keeps_the_already_visible_home() {
    use craft::ui::patterns::preferences::PrefValue;
    let mut h = app(true);
    assert_home(&mut h, true);
    crate::prefs_ui::open_preferences(h.state_mut(), "general");
    h.run_steps(4);
    assert!(crate::prefs_ui::window_open(h.state()));
    assert!(crate::prefs_ui::set_draft(h.state_mut(), "general.autoShowHomeScreen", PrefValue::Bool(false)));
    assert!(h.state().session.prefs().general.auto_show_home_screen, "the uncommitted draft does not change the preference");
    h.get_by_label("OK").click();
    h.run_steps(6);
    assert!(!crate::prefs_ui::window_open(h.state()));
    assert!(!h.state().session.prefs().general.auto_show_home_screen);
    assert_home(&mut h, true);
}

#[test]
fn closing_the_last_document_with_auto_off_does_not_restore_home_but_its_button_does() {
    let mut h = app(true);
    pref(&mut h, false);
    assert_home(&mut h, true);
    h.state_mut().run("file.new", json!({"width":8,"height":8})).unwrap();
    h.run_steps(6);
    assert_home(&mut h, false);
    h.state_mut().run("file.close", json!({"document":0})).unwrap();
    h.run_steps(6);
    assert_home(&mut h, false);
    click_home(&mut h);
    assert_home(&mut h, true);
    h.key_press(Key::Escape);
    h.run_steps(6);
    assert_home(&mut h, false);
    assert!(!h.state().session.prefs().general.auto_show_home_screen);
}

#[test]
fn startup_and_unmeasured_reenable_behavior_are_preserved() {
    let mut h = app(false);
    assert_home(&mut h, false);
    pref(&mut h, true);
    assert_home(&mut h, true);
    h.key_press(Key::Escape);
    h.run_steps(6);
    assert_home(&mut h, false);
    pref(&mut h, false);
    pref(&mut h, true);
    assert_home(&mut h, false);
}

#[test]
fn the_visible_auto_home_latch_is_not_saved_as_a_startup_override() {
    let mut chrome = ChromeState::default();
    assert!(chrome.shows_home(0, true));
    assert!(chrome.shows_home(0, false), "#19554 already-visible Home remains after preference off");
    let saved = serde_json::to_value(&chrome).unwrap();
    assert!(saved.get("emptyAutoHomeVisible").is_none());
    assert_eq!(saved["home"], serde_json::Value::Null, "automatic Home does not become an explicit saved overlay");
    let mut loaded: ChromeState = serde_json::from_value(saved).unwrap();
    assert!(!loaded.shows_home(0, false), "a fresh session with auto off still starts at the workspace");
    assert!(loaded.shows_home(0, true));
    loaded.dismiss_home(0);
    assert!(!loaded.shows_home(0, true));
    loaded.reveal_home(0);
    assert!(loaded.shows_home(0, false));
    assert!(!loaded.shows_home(1, false));
    assert!(!loaded.shows_home(0, false));
}
