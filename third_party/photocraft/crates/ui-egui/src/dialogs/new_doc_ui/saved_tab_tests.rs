//! #14037: File › New lists Saved second, right after Recent, and greys Create (and its Enter shortcut) while the
//! Saved tab holds no presets.

use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::presets::PresetsExt;

use crate::new_doc_remember_tests::{AppHarness, app, fields, harness, open, press_create};

/// The left edge of the tab titled `title`.
fn tab_left(h: &AppHarness, title: &str) -> f32 {
    h.query_all_by_label(title).next().unwrap_or_else(|| panic!("the {title} tab is shown")).rect().left()
}

/// Clicks the tab titled `title`.
fn pick_tab(h: &mut AppHarness, title: &str) {
    h.query_all_by_label(title).next().unwrap_or_else(|| panic!("the {title} tab is shown")).click();
    h.run_steps(3);
}

/// Whether the Create button reads as disabled.
fn create_disabled(h: &AppHarness) -> bool {
    h.get_by_role_and_label(Role::Button, "Create").accesskit_node().is_disabled()
}

/// Whether dialog `id` is still open.
fn is_open(h: &AppHarness, id: craft::ui::dialog::DialogId) -> bool {
    h.state().framework.dialogs.open_dialogs().into_iter().any(|d| d.id == id)
}

#[test]
fn saved_is_the_second_tab() {
    let mut h = harness(app());
    open(&mut h);
    let (recent, saved, photo) = (tab_left(&h, "Recent"), tab_left(&h, "Saved"), tab_left(&h, "Photo"));
    assert!(recent < saved && saved < photo, "Recent, Saved, Photo from the left: {recent}, {saved}, {photo}");
}

#[test]
fn an_empty_saved_tab_greys_create_until_a_preset_is_saved() {
    let mut h = harness(app());
    let id = open(&mut h);
    assert!(h.state().session.presets().documents.is_empty(), "a fresh session has no saved presets");
    pick_tab(&mut h, "Saved");
    assert_eq!(fields(h.state(), id)["tab"], "saved");

    assert!(create_disabled(&h), "Create is greyed on the empty Saved tab");
    h.get_by_role_and_label(Role::Button, "Create").click();
    h.run_steps(3);
    assert!(is_open(&h, id) && h.state().session.active().is_none(), "a click on the greyed Create makes no document");

    // Enter as the dialog's shortcut, not on a focused tab or field.
    h.ctx.memory_mut(|m| {
        if let Some(focus) = m.focused() {
            m.surrender_focus(focus);
        }
    });
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert!(is_open(&h, id), "Enter leaves the dialog open");
    assert!(h.state().session.active().is_none(), "Enter makes no document either");

    // A saved preset gives the Saved tab something to create from.
    h.get_by_label("Save Document Preset").click();
    h.run_steps(3);
    h.event(egui::Event::Text("Wide".into()));
    h.run_steps(1);
    h.get_by_label("Save Preset").click();
    h.run_steps(3);
    assert_eq!(fields(h.state(), id)["tab"], "saved");
    assert!(!create_disabled(&h), "a saved preset turns Create back on");
    assert!(press_create(&mut h, id), "Create works once Saved holds a preset");
    assert!(h.state().session.active().is_some());
}

#[test]
fn leaving_the_empty_saved_tab_turns_create_back_on() {
    let mut h = harness(app());
    let id = open(&mut h);
    pick_tab(&mut h, "Saved");
    pick_tab(&mut h, "Recent");
    assert!(!create_disabled(&h), "Recent keeps Create on");
    assert!(press_create(&mut h, id), "Create works on Recent");
    assert!(h.state().session.active().is_some());
}
