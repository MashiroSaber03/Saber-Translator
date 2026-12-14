//! #17492: leaving Quick Mask with a mask that selects nothing, after entering with a selection, warns
//! "No pixels are selected." with OK and "Don't show again", from the Q key and the toolbar button. After
//! OK the document is out of Quick Mask with no selection and one "Exit Quick Mask" state. Entering
//! without a selection warns nothing, and the command channel stays non-modal.

use egui::{Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::shortcut_dispatch::tests::{app_harness, tap};

/// The whole app around a 200 x 100 white document, with 50,25-150,75 selected when `selected`.
fn harness(selected: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    if selected {
        s.execute("select.rect", json!({"x": 50, "y": 25, "width": 100, "height": 50})).unwrap();
    }
    app_harness(PhotocraftApp::new(s, crate::Services::default()))
}

/// The open "Don't show again" alerts.
fn alerts(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<craft::ui::dialog::DialogId> {
    crate::dialogs::alerts::alerts(h.state())
}

fn in_quick_mask(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.state().session.active().unwrap().doc.quick_mask.is_some()
}

fn selected(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.state().session.active().unwrap().doc.selection.is_some()
}

/// The History state count and the last state's name.
fn history(h: &Harness<'static, Box<PhotocraftApp>>) -> (usize, Option<String>) {
    let history = &h.state().session.active().unwrap().history;
    (history.past_len(), history.undo_label().map(str::to_owned))
}

/// Enters Quick Mask with Q and fills the mask with `color`.
fn enter_and_fill(h: &mut Harness<'static, Box<PhotocraftApp>>, color: &str) {
    tap(h, Key::Q, Modifiers::NONE);
    assert!(in_quick_mask(h), "Q enters Quick Mask");
    h.state_mut().run("edit.fill", json!({"color": color})).unwrap();
    h.run_steps(2);
}

/// Clicks the toolbar's Quick Mask button.
fn click_quick_mask_button(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.get_by_label_contains("Edit in Quick Mask Mode").click();
    h.run_steps(3);
}

/// The alert is up with "Don't show again"; OK closes it and leaves the exit as it was.
fn ok_leaves_no_selection(h: &mut Harness<'static, Box<PhotocraftApp>>, before: usize) {
    assert_eq!(alerts(h).len(), 1, "the alert");
    assert!(crate::dialogs::alerts::prompt_tagged::<crate::dialogs::alerts::AlertOnce>(h.state()).is_some(), "with Don't show again");
    assert!(h.query_by_label_contains("No pixels are selected.").is_some(), "the alert says no pixels are selected");
    let ctx = h.state().ctx().clone();
    let id = alerts(h)[0];
    assert!(h.state_mut().framework.dialogs.confirm_by_id(&ctx, id));
    h.run_steps(3);
    assert!(alerts(h).is_empty(), "OK closes it");
    assert!(!in_quick_mask(h), "out of Quick Mask");
    assert!(!selected(h), "no selection");
    assert_eq!(history(h), (before + 1, Some("Exit Quick Mask".into())), "one Exit Quick Mask state");
}

#[test]
fn q_with_an_all_black_mask_warns() {
    let mut h = harness(true);
    enter_and_fill(&mut h, "#000000");
    let (before, _) = history(&h);
    tap(&mut h, Key::Q, Modifiers::NONE);
    ok_leaves_no_selection(&mut h, before);
}

#[test]
fn the_toolbar_button_with_an_all_black_mask_warns() {
    let mut h = harness(true);
    enter_and_fill(&mut h, "#000000");
    let (before, _) = history(&h);
    click_quick_mask_button(&mut h);
    ok_leaves_no_selection(&mut h, before);
}

#[test]
fn no_alert_without_a_selection_on_entering_or_with_pixels_left() {
    // (selection on entering, fill, selection after leaving)
    for (entered_selected, contents, keeps) in [(false, "#000000", false), (true, "#808080", true)] {
        let mut h = harness(entered_selected);
        enter_and_fill(&mut h, contents);
        tap(&mut h, Key::Q, Modifiers::NONE);
        assert!(alerts(&h).is_empty(), "{entered_selected} {contents}: no alert");
        assert!(!in_quick_mask(&h), "{entered_selected} {contents}: left Quick Mask");
        assert_eq!(selected(&h), keeps, "{entered_selected} {contents}: selection");
    }
}

#[test]
fn dont_show_again_leaves_quietly() {
    let mut h = harness(true);
    crate::dialogs::alerts::remember_skip(h.state_mut(), crate::panels::toolbar::QUICK_MASK_NO_PIXELS_PREF);
    enter_and_fill(&mut h, "#000000");
    tap(&mut h, Key::Q, Modifiers::NONE);
    assert!(alerts(&h).is_empty(), "the box was ticked: no alert");
    assert!(!in_quick_mask(&h) && !selected(&h), "still out of Quick Mask with no selection");
}

#[test]
fn the_command_channel_stays_non_modal() {
    let mut h = harness(true);
    enter_and_fill(&mut h, "#000000");
    let reply = h.state_mut().run(crate::panels::QUICK_MASK, json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(reply["noPixels"], true, "the reply says no pixels are selected");
    assert!(alerts(&h).is_empty(), "no dialog");
    assert!(!in_quick_mask(&h) && !selected(&h));
}
