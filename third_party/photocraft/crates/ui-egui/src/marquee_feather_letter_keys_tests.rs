//! #18133: a letter no unit holds, typed into the marquee Feather field, is the tool key it stands for; unit letters
//! stay text. Driven through the whole app: its options bar, the frame hooks and the shortcut runtime.
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use serde_json::json;

use crate::PhotocraftApp;
use crate::shortcut_dispatch::tests::app_harness;
use crate::state::Tool;

fn harness(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.ui.tool = tool;
    app.ui.tool_options.feather = 7.0;
    app_harness(app)
}

/// Clicks a spin button whose name starts with `label` in the options bar, and selects its text.
fn focus_field(h: &mut Harness<'_, Box<PhotocraftApp>>, label: &str) {
    let at = h
        .query_all_by_role(egui::accesskit::Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|name| name.starts_with(label)))
        .unwrap_or_else(|| panic!("the {label} field"))
        .rect()
        .center();
    h.event(Event::PointerMoved(at));
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    key(h, Key::A, Modifiers::COMMAND);
}

fn key(h: &mut Harness<'_, Box<PhotocraftApp>>, key: Key, modifiers: Modifiers) {
    h.event(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.event(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(3);
}

/// Types `text` one character a frame, each with its key's press and release as a keyboard sends them.
fn type_text(h: &mut Harness<'_, Box<PhotocraftApp>>, text: &str) {
    for c in text.chars() {
        let key = Key::from_name(&c.to_ascii_uppercase().to_string());
        if let Some(key) = key {
            h.event(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
        }
        h.event(Event::Text(c.to_string()));
        if let Some(key) = key {
            h.event(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
        }
        h.run_steps(3);
    }
}

#[test]
fn a_letter_no_unit_holds_picks_its_tool_and_keeps_feather() {
    for (tool, typed) in [(Tool::EllipseMarquee, "12a"), (Tool::RectMarquee, "a"), (Tool::Lasso, "a"), (Tool::PolygonLasso, "a")] {
        let mut h = harness(tool);
        h.state_mut().run("select.all", json!({})).unwrap();
        focus_field(&mut h, "Feather");
        type_text(&mut h, typed);
        h.run_steps(4);
        assert_eq!(h.state().ui.tool, Tool::PathSelection, "{tool:?}, typed {typed}");
        assert_eq!(h.state().ui.tool_options.feather, 7.0, "{tool:?}, typed {typed}: Feather unchanged");
        assert!(h.state().session.active().unwrap().doc.selection.is_some(), "the abandoned draft's Escape deselects nothing");
    }
}

#[test]
fn unit_letters_stay_text_and_commit() {
    let mut h = harness(Tool::RectMarquee);
    focus_field(&mut h, "Feather");
    type_text(&mut h, "12px");
    key(&mut h, Key::Enter, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::RectMarquee);
    assert_eq!(h.state().ui.tool_options.feather, 12.0);
}

#[test]
fn other_options_bar_fields_keep_their_letters() {
    // The Magic Wand's Tolerance field: the letter stays the field's, and no tool key fires.
    let mut h = harness(Tool::MagicWand);
    focus_field(&mut h, "Tolerance");
    type_text(&mut h, "a");
    h.run_steps(4);
    assert_eq!(h.state().ui.tool, Tool::MagicWand);
}
