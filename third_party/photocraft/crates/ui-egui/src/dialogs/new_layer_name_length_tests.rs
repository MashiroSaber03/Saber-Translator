//! #19636: authored long names pass through the actual Name editor without truncation.
use super::{COMMAND, testing};
use crate::PhotocraftApp;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

type H = Harness<'static, Box<PhotocraftApp>>;

fn dialog() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width":16,"height":16})).unwrap();
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, COMMAND, json!({})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .with_max_steps(64)
        .with_context(ctx)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(4);
    h
}

fn replace_name(h: &mut H, text: &str, paste: bool) {
    h.get_by_role_and_label(Role::TextInput, "Name").click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    if text.is_empty() {
        h.key_press(egui::Key::Backspace);
    } else if paste {
        h.event(egui::Event::Paste(text.to_owned()));
    } else {
        h.event(egui::Event::Text(text.to_owned()));
    }
    h.run_steps(3);
}

fn confirm_name(h: &mut H, expected: &str) {
    let steps = h.state().session.active().unwrap().history.past_len();
    let layers = h.state().session.active().unwrap().doc.layers.len();
    let id = testing::top(h.state());
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(3);
    let state = h.state().session.active().unwrap();
    assert_eq!(state.doc.layers.len(), layers + 1);
    assert_eq!(state.doc.layers.last().unwrap().name, expected);
    assert_eq!(state.history.past_len(), steps + 1);
    assert_eq!(state.history.undo_label(), Some("New Layer"));
    assert!(h.state().framework.dialogs.open_dialogs().is_empty(), "OK closes the dialog without an alert");
}

#[test]
fn typed_and_pasted_long_names_reach_the_layer_whole_in_one_history_step() {
    for paste in [false, true] {
        for length in [5_000, 30_000] {
            // Original text exercises the limit using only glyphs in the installed test font.
            let name: String = ['a', 'b', '7', 'X', '_'].into_iter().cycle().take(length).collect();
            let mut h = dialog();
            replace_name(&mut h, &name, paste);
            assert_eq!(h.get_by_role_and_label(Role::TextInput, "Name").value().as_deref(), Some(name.as_str()));
            assert_eq!(testing::fields(h.state(), testing::top(h.state())).text("name"), Some(name.as_str()));
            confirm_name(&mut h, &name);
        }
    }
}

#[test]
fn short_names_keep_trimming_and_empty_names_keep_the_suggested_default() {
    for length in [1_000, 1_024] {
        let name = "x".repeat(length);
        let mut h = dialog();
        replace_name(&mut h, &format!("  {name}  "), false);
        confirm_name(&mut h, &name);
    }
    for empty in ["", "   "] {
        let mut h = dialog();
        let expected = testing::fields(h.state(), testing::top(h.state())).text("name").unwrap().to_owned();
        replace_name(&mut h, empty, true);
        assert_eq!(h.get_by_role_and_label(Role::TextInput, "Name").value().as_deref(), Some(empty));
        confirm_name(&mut h, &expected);
    }
}
