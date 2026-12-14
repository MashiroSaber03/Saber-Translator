//! #17724: a double click on a gradient in the Gradients panel does what a single click does, then opens the rename
//! for that gradient. It adds no fill layer.

use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton, Pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::presets::PresetsExt;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;

const GRADIENT: &str = "Black, White";

type H = Harness<'static, Box<PhotocraftApp>>;

/// A new document (its Background active) and the Gradients panel open.
fn panel() -> Result<H, String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 48}))?;
    let mut h = app_harness(app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.gradients", json!({"show": true}))?;
    h.run_steps(6);
    Ok(h)
}

fn press(h: &mut H, at: Pos2, pressed: bool) {
    h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.run_steps(1);
}

fn click(h: &mut H, label: &str, times: usize) {
    let at = h.get_by_label(label).rect().center();
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    for _ in 0..times {
        press(h, at, true);
        press(h, at, false);
    }
    h.run_steps(3);
}

fn layers(h: &H) -> usize {
    h.state().session.active().unwrap().doc.layers.len()
}

fn tool_gradient(h: &H) -> String {
    h.state().session.presets().gradient.name.clone()
}

/// The text of the focused text field: the rename, once one is open.
fn rename_field(h: &H) -> Option<String> {
    h.query_all_by_role(Role::TextInput).find(|node| node.accesskit_node().is_focused()).and_then(|node| node.accesskit_node().value())
}

#[test]
fn a_double_click_selects_the_gradient_and_opens_its_rename_without_adding_a_layer() -> Result<(), String> {
    let mut h = panel()?;
    let before = layers(&h);
    assert_ne!(tool_gradient(&h), GRADIENT);
    assert_eq!(rename_field(&h), None, "no rename is open at first");

    click(&mut h, GRADIENT, 2);
    assert_eq!(layers(&h), before, "no fill layer is added");
    assert_eq!(tool_gradient(&h), GRADIENT, "the double click did what a single click does");
    assert_eq!(rename_field(&h).as_deref(), Some(GRADIENT), "the rename of that gradient is open");

    // The rename is the panel's own: typing a name and Enter renames the preset.
    h.event(Event::Key { key: Key::A, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::COMMAND });
    h.event(Event::Text("Night".into()));
    h.key_press(Key::Enter);
    h.run_steps(4);
    assert!(h.query_by_label("Night").is_some(), "the gradient is renamed");
    assert!(h.query_by_label(GRADIENT).is_none(), "its old name is gone");
    assert_eq!(layers(&h), before, "still no fill layer");
    Ok(())
}

#[test]
fn a_single_click_opens_no_rename() -> Result<(), String> {
    let mut h = panel()?;
    let before = layers(&h);
    click(&mut h, GRADIENT, 1);
    assert_eq!(tool_gradient(&h), GRADIENT);
    assert_eq!(rename_field(&h), None);
    assert_eq!(layers(&h), before);
    Ok(())
}
