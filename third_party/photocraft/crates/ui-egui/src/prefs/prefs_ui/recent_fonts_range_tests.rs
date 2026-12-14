use std::sync::Arc;

use craft::host::{AppInfo, Host};
use craft::i18n::{Format, I18n, Lang};
use craft::ui::runtime::env::{Env, RootEnv, Word, Words};
use craft::ui::runtime::frame::{FrameInput, set_input};
use craft::ui::runtime::words::CommonWords;
use craft::ui::sections::SectionWords;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use super::super::{apply_window, open_preferences, window_open};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

const RANGE_MESSAGE: Word = Word::keyed("textField.rangeInteger", "An integer between {low} and {high} is required. Closest value inserted.");

fn window(language: &'static str) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let ctx = app.ctx().clone();
    PhotocraftApp::setup_context(&ctx, Default::default());
    let (i18n, _) = I18n::new(&[], &["en"]);
    i18n.set_format(Format::from_tag(language));
    let host = Host::builder(AppInfo { id: "photocraft", name: "PhotoCraft", version: "test" }).i18n(Arc::new(i18n)).build();
    set_input(&ctx, FrameInput::new(RootEnv::default()).host(Arc::new(host)));
    app.run("prefs.set", json!({"path": "interface.language", "value": language})).unwrap();
    open_preferences(&mut app, "type");
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .with_context(ctx)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    h.run_steps(4);
    assert!(window_open(h.state()));
    h
}

fn words(language: &str) -> Words {
    let i18n = Arc::clone(crate::i18n::framework_i18n());
    let lang = i18n.from_code(language).unwrap_or(Lang::EN);
    Words::from_i18n(i18n, lang)
}

fn field<'a>(h: &'a H, language: &str) -> egui_kittest::Node<'a> {
    let label = words(language).get(Word::keyed("setting.type.recentFonts", "Recent fonts"));
    h.query_all_by_role(Role::SpinButton)
        .find(|node| node.accesskit_node().label().is_some_and(|name| name.trim_end_matches(':') == label.as_ref()))
        .expect("the Recent fonts number field")
}

fn type_and_tab(h: &mut H, language: &str, text: &str) {
    field(h, language).click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(4);
}

fn drafted(h: &H) -> Value {
    let open = h.state().framework.dialogs.open_dialogs();
    let values = open.iter().find_map(|dialog| dialog.fields.as_ref()?.get("values")).expect("the Preferences draft");
    values["type"]["recentFonts"].clone()
}

fn dismiss_alert(h: &mut H, language: &str) {
    let words = words(language);
    let title = words.get(Word::keyed("preferences.title", "Preferences"));
    let expected = words.get(RANGE_MESSAGE).replace("{low}", "0").replace("{high}", "100");
    let alert = h.get_by_role(Role::AlertDialog);
    assert_eq!(alert.accesskit_node().label().as_deref(), Some(title.as_ref()));
    assert_eq!(alert.accesskit_node().description().as_deref(), Some(expected.as_str()));
    // The hosted alert resolves its buttons in the root scope, outside Preferences' draft locale scope.
    let chrome = Env::of_root(h.state().ctx());
    let ok = chrome.view().resolve(&chrome.words::<CommonWords>().ok);
    let close = chrome.view().resolve(&chrome.words::<SectionWords>().close);
    let buttons: Vec<_> = alert.query_all_by_role(Role::Button).map(|button| button.accesskit_node().label()).collect();
    assert_eq!(buttons.iter().filter(|label| label.as_deref() == Some(ok.as_str())).count(), 1, "{buttons:?}");
    assert!(
        buttons.len() <= 2 && buttons.iter().all(|label| matches!(label.as_deref(), Some(name) if name == ok.as_str() || name == close.as_str())),
        "the only optional control is the standard title-row Close button: {buttons:?}",
    );
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert_eq!(h.query_all_by_role(Role::AlertDialog).count(), 0);
    assert!(window_open(h.state()));
}

#[test]
fn recent_fonts_tab_clamps_and_alerts_but_invalid_text_and_zero_do_not_alert() {
    let mut h = window("en");
    assert_eq!(drafted(&h), 10);
    for (text, value) in [("999", 100), ("-5", 0)] {
        type_and_tab(&mut h, "en", text);
        assert_eq!(drafted(&h), value);
        dismiss_alert(&mut h, "en");
        assert_eq!(field(&h, "en").accesskit_node().value(), Some(value.to_string()));
    }
    type_and_tab(&mut h, "en", "84");
    type_and_tab(&mut h, "en", "abc");
    assert_eq!(h.query_all_by_role(Role::AlertDialog).count(), 0);
    assert_eq!(drafted(&h), 84);
    assert_eq!(field(&h, "en").accesskit_node().value().as_deref(), Some("84"));
    type_and_tab(&mut h, "en", "2.5");
    assert_eq!(drafted(&h), 3);
    dismiss_alert(&mut h, "en");
    type_and_tab(&mut h, "en", "0");
    assert_eq!(h.query_all_by_role(Role::AlertDialog).count(), 0);
    assert_eq!(drafted(&h), 0);
    apply_window(h.state_mut()).unwrap();
    assert_eq!(h.state().session.prefs().type_.recent_fonts, 0);
}

#[test]
fn recent_fonts_tab_honors_german_decimal_and_grouping() {
    let mut h = window("de");
    type_and_tab(&mut h, "de", "2,5");
    assert_eq!(drafted(&h), 3);
    dismiss_alert(&mut h, "de");
    type_and_tab(&mut h, "de", "2.5");
    assert_eq!(h.query_all_by_role(Role::AlertDialog).count(), 0);
    assert_eq!(drafted(&h), 25);
    assert_eq!(field(&h, "de").accesskit_node().value().as_deref(), Some("25"));
}

#[test]
fn recent_fonts_pref_rejects_outside_values_and_font_picker_keeps_the_first_hundred() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    for value in [-5, 101] {
        let error = app.run("prefs.set", json!({"path": "type.recentFonts", "value": value})).unwrap_err();
        assert!(error.contains(&format!("`type.recentFonts` must be within 0..100 (got {value})")), "{error}");
        assert_eq!(app.session.prefs().type_.recent_fonts, 10);
    }
    app.run("prefs.set", json!({"path": "type.recentFonts", "value": 100})).unwrap();
    let families: Vec<_> = (0..103).map(|i| format!("Family {i}")).collect();
    app.ui.recent_fonts = families.clone();
    let state = crate::type_tool::font_state(&app);
    crate::type_tool::finish_font_state(&mut app, state);
    assert_eq!(app.ui.recent_fonts.as_slice(), &families[..100]);
}
