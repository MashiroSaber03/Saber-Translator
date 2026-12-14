//! Ctrl+Right in the active Type editor moves to the next word's start.
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;

#[test]
fn control_right_and_shift_right_reach_the_next_word_start() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 640, "height": 360})).unwrap();
    app.sync_views();
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_context(ctx.clone()).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    h.state_mut().run("type.create", json!({"text": "ONE TWO THREE\nFOUR FIVE SIX", "x": 50, "y": 100, "size": 48})).unwrap();
    crate::type_tool::edit_active(h.state_mut(), &ctx).unwrap();
    h.run_steps(2);
    let control = Modifiers::CTRL | Modifiers::COMMAND;
    for (start, key, extend, expected) in [
        (5, Key::ArrowRight, false, (8, 8)),
        (8, Key::ArrowRight, false, (13, 13)),
        (5, Key::ArrowRight, true, (5, 8)),
        (5, Key::ArrowLeft, false, (4, 4)),
        (4, Key::ArrowLeft, false, (0, 0)),
        (5, Key::ArrowLeft, true, (5, 4)),
    ] {
        let edit = h.state_mut().ui.text_edit.as_mut().expect("the Type editor is active");
        (edit.anchor, edit.caret) = (start, start);
        let modifiers = if extend { control | Modifiers::SHIFT } else { control };
        h.key_press_modifiers(modifiers, key);
        h.run_steps(2);
        let edit = h.state().ui.text_edit.as_ref().expect("navigation keeps the Type editor active");
        assert_eq!((edit.anchor, edit.caret), expected, "{key:?} at {start}, extend {extend}");
    }
}

#[test]
fn word_start_prefers_only_single_spaces_between_plain_words() {
    use super::next_word_start;

    assert_eq!(next_word_start("CAFÉ ÉTÉ", 2), Some(5));
    assert_eq!(next_word_start("ONE TWO  THREE", 5), None);
    assert_eq!(next_word_start("ONE T-WO THREE", 6), None);
    assert_eq!(next_word_start("ONE TWO\nTHREE", 5), None);
}
