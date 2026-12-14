//! #19890: a value typed into the Layers panel's Opacity or Fill field changes nothing until Tab or Enter, and
//! Escape leaves the layer and the History as they were, as in the reference application. The real window, the
//! real keys.

use egui::Key;
use egui::accesskit::Role;
use egui_kittest::kittest::Queryable;

use crate::layers_panel_nodes::{H, opacity_fill_harness};

/// The active layer's (opacity, fill) and the History's state count.
fn layer_and_history(h: &H) -> (f32, f32, usize) {
    let st = h.state().session.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    (layer.opacity, layer.fill_opacity, st.history.past_len())
}

fn last_state(h: &H) -> Option<String> {
    h.state().session.active().unwrap().history.entries().last().cloned()
}

/// Clicks into the field `name`, selects its whole value and types `text`.
fn type_into(h: &mut H, name: &str, text: &str) {
    let at = h.get_by_role_and_label(Role::SpinButton, name).rect().center();
    crate::layers_panel_nodes::click(h, at, egui::Modifiers::NONE);
    h.key_press_modifiers(egui::Modifiers::COMMAND, Key::A);
    h.run_steps(2);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(3);
}

#[test]
fn typing_changes_nothing_and_escape_leaves_no_state() {
    for name in ["Opacity", "Fill"] {
        let mut h = opacity_fill_harness();
        let before = layer_and_history(&h);
        type_into(&mut h, name, "30");
        assert_eq!(layer_and_history(&h), before, "typing in {name} changes neither the layer nor the History");
        h.key_press(Key::Escape);
        h.run_steps(4);
        assert_eq!(layer_and_history(&h), before, "Escape in {name} leaves the value and the History as they were");
    }
}

#[test]
fn tab_and_enter_commit_one_named_state() {
    for (name, finish, state) in [("Opacity", Key::Enter, "Master Opacity Change"), ("Fill", Key::Tab, "Fill Opacity Change")] {
        let mut h = opacity_fill_harness();
        let (opacity, fill, steps) = layer_and_history(&h);
        type_into(&mut h, name, "30");
        h.key_press(finish);
        h.run_steps(4);
        let (opacity_after, fill_after, steps_after) = layer_and_history(&h);
        let changed = if name == "Opacity" { (opacity_after, fill_after) } else { (fill_after, opacity_after) };
        let kept = if name == "Opacity" { fill } else { opacity };
        assert!((changed.0 - 0.3).abs() < 1e-3 && changed.1 == kept, "{finish:?} applies the typed {name} only");
        assert_eq!(steps_after, steps + 1, "{finish:?} in {name} adds one state");
        assert_eq!(last_state(&h).as_deref(), Some(state));
    }
}
