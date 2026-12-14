//! #18269: Find What and Change To of Find and Replace Text hold at most 255 characters. A longer paste keeps the
//! first 255, a typed character at 255 is ignored, and the control channel refuses a longer text by name.

use egui::{Event, Key, Modifiers, vec2};
use egui_kittest::Harness;
use photocraft_engine::Session;

use super::*;
use crate::Services;

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    let mut h = Harness::builder().with_size(vec2(960.0, 660.0)).build_ui_state(
        |ui, app| {
            super::show(app, ui.ctx());
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    open(h.state_mut()).unwrap();
    h.run_steps(4);
    h
}

fn field_text(h: &Harness<'static, Box<PhotocraftApp>>, key: &str) -> String {
    inspect(h.state()).unwrap()["fields"][key].as_str().unwrap().to_owned()
}

fn input(h: &mut Harness<'static, Box<PhotocraftApp>>, event: Event) {
    h.event(event);
    h.run_steps(2);
}

#[test]
fn both_fields_keep_255_characters_of_a_paste_and_ignore_typing_at_the_limit() {
    let mut h = harness();
    for (key, tabs) in [("find", 0), ("replace", 1)] {
        for _ in 0..tabs {
            h.key_press(Key::Tab);
            h.run_steps(2);
        }
        input(&mut h, Event::Paste("a".repeat(1000)));
        assert_eq!(field_text(&h, key), "a".repeat(FIND_REPLACE_MAX_CHARS), "{key}: the paste is cut to the field's length");

        input(&mut h, Event::Text("b".into()));
        assert_eq!(field_text(&h, key).chars().count(), FIND_REPLACE_MAX_CHARS, "{key}: a character typed at the limit is ignored");
        assert!(!field_text(&h, key).contains('b'));

        h.key_press_modifiers(Modifiers::NONE, Key::Backspace);
        h.run_steps(2);
        input(&mut h, Event::Text("c".into()));
        let text = field_text(&h, key);
        assert!(text.chars().count() == FIND_REPLACE_MAX_CHARS && text.ends_with('c'), "{key}: after a deletion the next one is taken");
    }
}

#[test]
fn the_control_channel_refuses_a_text_longer_than_the_field_by_name() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 100, "height": 100})).unwrap();
    open(&mut app).unwrap();
    for key in ["find", "replace"] {
        let err = set_field(&mut app, key, json!("x".repeat(FIND_REPLACE_MAX_CHARS + 1))).unwrap_err();
        assert!(err.contains(key), "{err}");
        assert_eq!(inspect(&app).unwrap()["fields"][key], "", "{key}: nothing is cut in silently");
        set_field(&mut app, key, json!("x".repeat(FIND_REPLACE_MAX_CHARS))).unwrap();
    }
}

#[test]
fn texts_of_255_characters_are_kept_for_the_next_opening() {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 100, "height": 100})).unwrap();
    open(&mut app).unwrap();
    let (find, replace) = ("f".repeat(FIND_REPLACE_MAX_CHARS), "r".repeat(FIND_REPLACE_MAX_CHARS));
    set_field(&mut app, "find", json!(find)).unwrap();
    set_field(&mut app, "replace", json!(replace)).unwrap();
    command(&mut app, "done").unwrap();
    open(&mut app).unwrap();
    let fields = inspect(&app).unwrap()["fields"].clone();
    assert_eq!((fields["find"].as_str(), fields["replace"].as_str()), (Some(find.as_str()), Some(replace.as_str())));
}
