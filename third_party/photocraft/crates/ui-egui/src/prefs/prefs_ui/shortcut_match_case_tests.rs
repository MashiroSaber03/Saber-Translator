//! #14317: Edit › Keyboard Shortcuts has a Match Case box beside Search, off when the dialog opens.
//! The box and its matching are craft-menu's (`Options::match_case`, with its own trials); this
//! checks that PhotoCraft's dialog turns it on and that ticking it changes what the search finds.

use egui::accesskit::{Role, Toggled};
use egui_kittest::kittest::{NodeT, Queryable};
use egui_kittest::{Harness, Node};

use super::shortcut_capture_tests::harness;
use crate::PhotocraftApp;

const NO_MATCHES: &str = "No matching commands";

fn match_case(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<Toggled> {
    h.get_by_role_and_label(Role::CheckBox, "Match Case").accesskit_node().toggled()
}

/// The dialog's Search text field (its `Field` wrapper carries the same label).
fn search_field<'h>(h: &'h Harness<'_, Box<PhotocraftApp>>) -> Node<'h> {
    h.query_all_by_label("Search:").find(|n| matches!(n.accesskit_node().role(), Role::TextInput | Role::SearchInput)).expect("the Search field")
}

/// Types `text` into the dialog's Search field.
fn search(h: &mut Harness<'_, Box<PhotocraftApp>>, text: &str) {
    search_field(h).click();
    h.run_steps(1);
    search_field(h).type_text(text);
    h.run_steps(3);
}

#[test]
fn match_case_starts_off_and_ticking_it_needs_the_exact_case() {
    let mut h = harness();
    crate::prefs_ui::open_shortcuts(h.state_mut(), 0);
    h.run_steps(2);
    assert_eq!(match_case(&h), Some(Toggled::False), "Match Case is off when the dialog opens");

    search(&mut h, "COPY");
    assert!(h.query_all_by_label_contains("Copy Merged").next().is_some(), "off, \"COPY\" finds Copy Merged");
    assert!(h.query_all_by_label(NO_MATCHES).next().is_none());

    h.get_by_role_and_label(Role::CheckBox, "Match Case").click();
    h.run_steps(3);
    assert_eq!(match_case(&h), Some(Toggled::True));
    assert!(h.query_all_by_label_contains("Copy Merged").next().is_none(), "ticked, no command name is written \"COPY\"");
    assert!(h.query_all_by_label(NO_MATCHES).next().is_some());
}
