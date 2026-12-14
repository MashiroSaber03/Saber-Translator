//! #17904: one type editing session ends in one history state, its typing and its size, tracking,
//! kerning, leading and baseline keys alike, and one Undo takes the whole session back. The ⇧⌘
//! character toggles are not measured for this and keep a state per press.

use egui::{Key, Modifiers, vec2};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.sync_views();
    // The whole app: its frame hook hands the keys to the framework's runtime.
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_context(ctx).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    h
}

/// Start editing `layer` with the characters `anchor`..`caret` selected.
fn edit_type(h: &mut Harness<'static, Box<PhotocraftApp>>, layer: u64, anchor: usize, caret: usize) {
    h.state_mut().run("layer.select", json!({"layer": layer, "mode": "replace"})).unwrap();
    let app = h.state_mut();
    let ctx = crate::canvas::testing::ctx(app);
    crate::type_tool::edit_active(app, &ctx).unwrap();
    let ed = app.ui.text_edit.as_mut().expect("the session starts");
    (ed.anchor, ed.caret) = (anchor, caret);
    h.run_steps(2);
}

fn press(h: &mut Harness<'static, Box<PhotocraftApp>>, modifiers: Modifiers, key: Key) {
    h.key_press_modifiers(modifiers, key);
    h.run_steps(2);
}

/// The characters `anchor`..`caret` selected again.
fn select(h: &mut Harness<'static, Box<PhotocraftApp>>, anchor: usize, caret: usize) {
    let ed = h.state_mut().ui.text_edit.as_mut().expect("the session is open");
    (ed.anchor, ed.caret) = (anchor, caret);
}

fn history(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.entries().len()
}

/// The type layer's text, character runs and paragraph runs as one value, compared whole.
fn layer(h: &Harness<'static, Box<PhotocraftApp>>, id: u64) -> String {
    match &h.state().session.active().unwrap().doc.layer(photocraft_doc::LayerId(id)).unwrap().content {
        photocraft_doc::LayerContent::Text(t) => format!("{:?}", (t.text.clone(), t.runs.clone(), t.paragraphs.clone())),
        _ => panic!("not text"),
    }
}

/// The session's formatting keys on "Hello world": a size step, a tracking step, a kerning step at a
/// collapsed caret inside "He", a leading step and a baseline step.
fn format_keys(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    select(h, 0, 2);
    press(h, Modifiers::COMMAND | Modifiers::SHIFT, Key::Period);
    press(h, Modifiers::ALT, Key::ArrowRight);
    select(h, 1, 1);
    press(h, Modifiers::ALT, Key::ArrowRight);
    select(h, 0, 2);
    press(h, Modifiers::ALT, Key::ArrowDown);
    press(h, Modifiers::ALT | Modifiers::SHIFT, Key::ArrowUp);
}

#[test]
fn typing_and_formatting_keys_end_in_one_history_state() {
    let mut h = harness();
    let id = h.state_mut().run("type.create", json!({"x": 20, "y": 80, "text": "Hello world", "size": 20})).unwrap()["layer"].as_u64().unwrap();
    let before = layer(&h, id);
    let base = history(&h);
    edit_type(&mut h, id, 0, 5);
    format_keys(&mut h);
    select(&mut h, 0, 5);
    crate::tools::type_tool::host::type_text(h.state_mut(), "X");
    h.run_steps(2);
    assert_eq!(history(&h), base + 1, "one state while editing");

    super::commit(h.state_mut());

    assert_eq!(history(&h), base + 1, "the commit adds nothing");
    assert_ne!(layer(&h, id), before, "the session changed the layer");
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(layer(&h, id), before, "one Undo takes the whole session back");
}

#[test]
fn a_session_of_only_formatting_keys_adds_one_state() {
    let mut h = harness();
    let id = h.state_mut().run("type.create", json!({"x": 20, "y": 80, "text": "Hello world", "size": 20})).unwrap()["layer"].as_u64().unwrap();
    let before = layer(&h, id);
    let base = history(&h);
    edit_type(&mut h, id, 0, 5);
    format_keys(&mut h);

    super::commit(h.state_mut());

    assert_ne!(layer(&h, id), before, "the keys changed the layer");
    assert_eq!(history(&h), base + 1);
}
