//! #19893: a single click into the Layers panel's Opacity or Fill value puts a caret there and selects nothing; a
//! double-click still selects the whole value, as in the reference application. The real window, the real pointer.

use egui::Modifiers;
use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};

use crate::layers_panel_nodes::{H, opacity_fill_harness};

/// The text the focused field reports selected to assistive technology: empty for a caret.
fn selected_text(h: &H, name: &str) -> Option<String> {
    let node = h.get_by_role_and_label(Role::SpinButton, name);
    assert!(node.is_focused(), "{name} has the focus");
    node.accesskit_node().text_selection().map(|range| if range.is_degenerate() { String::new() } else { range.text() })
}

fn click_field(h: &mut H, name: &str, times: usize) {
    let at = h.get_by_role_and_label(Role::SpinButton, name).rect().center();
    for _ in 0..times {
        crate::layers_panel_nodes::click(h, at, Modifiers::NONE);
    }
}

#[test]
fn a_single_click_places_a_caret() {
    for name in ["Opacity", "Fill"] {
        let mut h = opacity_fill_harness();
        click_field(&mut h, name, 1);
        let selected = selected_text(&h, name).expect("the focused field reports its caret");
        assert_eq!(selected, "", "a single click in {name} selects nothing");
    }
}

#[test]
fn a_double_click_selects_the_whole_value() {
    for name in ["Opacity", "Fill"] {
        let mut h = opacity_fill_harness();
        click_field(&mut h, name, 2);
        let selected = selected_text(&h, name).expect("the focused field reports its selection");
        assert!(selected.starts_with("70"), "a double-click in {name} selects the value: {selected:?}");
    }
}
