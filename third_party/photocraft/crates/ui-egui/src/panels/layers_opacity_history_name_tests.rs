//! #18656: the Layers panel and number keys share the master opacity History name.

use craft::behavior::IconId;
use craft::ui::canvas::OpacityDigit;
use photocraft_engine::Session;
use serde_json::json;

use crate::{PhotocraftApp, state::Tool};

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.ui.tool = Tool::Move;
    app
}

fn assert_history(app: &PhotocraftApp, before: usize, name: &str) {
    let history = &app.session.active().unwrap().history;
    assert_eq!(history.past_len(), before + 1, "one edit adds one state");
    assert_eq!(history.entries().last().map(String::as_str), Some(name));
    assert_eq!(history.undo_label(), Some(name));
    let undo = crate::menus::base_rows(app).into_iter().find(|row| row.command.id == "edit.undo").unwrap();
    let expected_undo = if name == "Master Opacity Change" { "Undo Master Opacity Change" } else { "Undo" };
    assert_eq!(undo.label, expected_undo);
    assert_eq!(super::step_icon(name), IconId::new("layers"));
}

#[test]
fn panel_opacity_and_fill_use_their_history_names() {
    for (key, name) in [("opacity", "Master Opacity Change"), ("fill", "Fill Opacity Change")] {
        let mut app = app();
        let before = app.session.active().unwrap().history.past_len();
        let (command, params) = crate::panels::options_bar::pct_action(&json!({}), key, 40.0, None);
        app.run(&command, params).unwrap();
        assert_history(&app, before, name);
    }
}

#[test]
fn a_panel_opacity_drag_keeps_one_master_opacity_state() {
    let mut app = app();
    let before = app.session.active().unwrap().history.past_len();
    for value in [80.0, 60.0, 40.0] {
        let (command, params) = crate::panels::options_bar::pct_action(&json!({}), "opacity", value, Some("layer-opacity-slider:1".into()));
        app.run(&command, params).unwrap();
    }
    assert_history(&app, before, "Master Opacity Change");
}

#[test]
fn move_tool_number_keys_use_the_same_opacity_and_fill_names() {
    for (digit, name) in [(OpacityDigit::OpacityFive, "Master Opacity Change"), (OpacityDigit::SecondThree, "Fill Opacity Change")] {
        let mut app = app();
        let before = app.session.active().unwrap().history.past_len();
        let fired = crate::input::blend_keys::test_fired(digit.into());
        assert!(crate::input::opacity_keys::fired(&mut app, &fired));
        assert_history(&app, before, name);
    }
}

fn cached_undo(app: &mut PhotocraftApp) -> String {
    let ctx = app.ctx().clone();
    crate::menus::model(app, &ctx).rows().iter().find(|row| row.command.id == "edit.undo").unwrap().label.clone()
}

#[test]
fn the_menu_cache_follows_opacity_fill_undo_and_redo() {
    let mut app = app();
    assert_eq!(cached_undo(&mut app), "Undo");
    app.run("layer.setProps", json!({"opacity": 0.4})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo Master Opacity Change");
    app.run("layer.setProps", json!({"fill": 0.3})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo");
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo Master Opacity Change");
    app.run("edit.redo", json!({})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo");
}

#[test]
fn the_undo_verb_and_step_name_translate_without_losing_the_dynamic_name() {
    let mut app = app();
    app.run("layer.setProps", json!({"opacity": 0.4})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo Master Opacity Change");
    let language = crate::i18n::fixture_lang("fr", "@id\tedit.undo\tAnnuler\n\tMaster Opacity Change\tOpacité principale\n");
    crate::i18n::with_language(language, || {
        assert_eq!(cached_undo(&mut app), "Annuler Opacité principale");
    });
}

#[test]
fn actions_library_undo_keeps_priority_over_the_opacity_step() {
    let mut app = app();
    app.run("layer.setProps", json!({"opacity": 0.4})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo Master Opacity Change");
    app.run("actions.newSet", json!({"name": "Keep"})).unwrap();
    app.run("actions.clearAll", json!({"confirm": true})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo Clear All Actions");
}

#[test]
fn an_open_transform_keeps_its_own_undo_label() {
    let mut app = app();
    app.run("edit.fill", json!({"contents": "black"})).unwrap();
    app.run("layer.setProps", json!({"opacity": 0.4})).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo Master Opacity Change");
    let ctx = app.ctx().clone();
    crate::transform_tool::begin(&mut app, &ctx).unwrap();
    assert_eq!(cached_undo(&mut app), "Undo");
}
