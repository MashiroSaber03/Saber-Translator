//! #19889: Tab and Shift+Tab in the Layers panel's Opacity or Fill field commit the typed value and move to the
//! other of the two fields with its whole value selected, as in the reference application; the panels stay. The
//! real window, the real keys.

use egui::accesskit::Role;
use egui::{Key, Modifiers};
use egui_kittest::kittest::Queryable;

use crate::layers_panel_nodes::{H, opacity_fill_harness};

/// The focused one of the two fields.
fn focused_field(h: &H) -> Option<&'static str> {
    ["Opacity", "Fill"].into_iter().find(|name| h.get_by_role_and_label(Role::SpinButton, name).is_focused())
}

/// Whether the dock (the Layers panel's footer) still shows.
fn panels_shown(h: &H) -> bool {
    h.query_all_by_label_contains("Create a new layer").next().is_some()
}

/// The active layer's (opacity, fill) and the History's state count.
fn layer_and_history(h: &H) -> (f32, f32, usize) {
    let st = h.state().session.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    (layer.opacity, layer.fill_opacity, st.history.past_len())
}

fn press(h: &mut H, mods: Modifiers, key: Key) {
    h.key_press_modifiers(mods, key);
    h.run_steps(4);
}

fn type_text(h: &mut H, text: &str) {
    h.event(egui::Event::Text(text.into()));
    h.run_steps(3);
}

fn click_field(h: &mut H, name: &str) {
    let at = h.get_by_role_and_label(Role::SpinButton, name).rect().center();
    crate::layers_panel_nodes::click(h, at, Modifiers::NONE);
}

#[test]
fn tab_and_shift_tab_move_between_opacity_and_fill() {
    let mut h = opacity_fill_harness();
    click_field(&mut h, "Opacity");
    press(&mut h, Modifiers::COMMAND, Key::A);
    type_text(&mut h, "50");
    press(&mut h, Modifiers::NONE, Key::Tab);
    assert!((layer_and_history(&h).0 - 0.5).abs() < 1e-3, "Tab commits Opacity");
    assert_eq!(focused_field(&h), Some("Fill"), "Tab from Opacity goes to Fill");
    assert!(panels_shown(&h), "the panels stay");

    // Fill arrived with its whole value selected: what is typed replaces it.
    type_text(&mut h, "40");
    press(&mut h, Modifiers::NONE, Key::Tab);
    assert!((layer_and_history(&h).1 - 0.4).abs() < 1e-3, "the typed value replaced Fill's whole value: {:?}", layer_and_history(&h));
    assert_eq!(focused_field(&h), Some("Opacity"), "Tab from Fill wraps to Opacity");

    type_text(&mut h, "70");
    press(&mut h, Modifiers::SHIFT, Key::Tab);
    assert!((layer_and_history(&h).0 - 0.7).abs() < 1e-3, "Shift+Tab commits Opacity");
    assert_eq!(focused_field(&h), Some("Fill"), "Shift+Tab from Opacity goes to Fill");
    press(&mut h, Modifiers::SHIFT, Key::Tab);
    assert_eq!(focused_field(&h), Some("Opacity"), "Shift+Tab from Fill goes to Opacity");
    assert!(panels_shown(&h), "the panels stay");
}

#[test]
fn tab_with_an_unchanged_value_adds_no_state() {
    let mut h = opacity_fill_harness();
    click_field(&mut h, "Fill");
    let before = layer_and_history(&h);
    press(&mut h, Modifiers::NONE, Key::Tab);
    assert_eq!(focused_field(&h), Some("Opacity"));
    press(&mut h, Modifiers::NONE, Key::Tab);
    assert_eq!(focused_field(&h), Some("Fill"));
    assert_eq!(layer_and_history(&h), before, "no value changed, no state added");
}
