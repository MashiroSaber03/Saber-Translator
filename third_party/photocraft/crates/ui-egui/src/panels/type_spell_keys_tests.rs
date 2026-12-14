//! #14179: Enter and Escape close the Check Spelling dialog like Done, keeping the changes made so
//! far; Enter in Change To does not change the word, and neither key reaches the canvas or the
//! window's keys (Escape there would deselect) while the dialog is open.

use craft::text::ui::spelling::CheckSpellingDialog;
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::*;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The whole app with a type layer holding `text` and everything selected, the dialog opened
/// through the menu.
fn harness(text: &str) -> (H, u64) {
    let mut h = Harness::builder().with_size(vec2(1600.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.background_jobs = false;
        app.run("file.new", json!({"width": 300, "height": 120, "background": "white"})).unwrap();
        app
    });
    let layer = h.state_mut().run("type.create", json!({"x": 10, "y": 60, "text": text})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().run("select.all", json!({})).unwrap();
    h.run_steps(3);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "edit.checkSpelling", json!({})).unwrap();
    h.run_steps(4);
    assert!(open(&h), "Check Spelling is open");
    (h, layer)
}

fn open(h: &H) -> bool {
    h.state().framework.dialogs.is_open::<CheckSpellingDialog>() || h.state().ui.type_panels.spell.is_some()
}

fn selected(h: &H) -> bool {
    h.state().session.active().unwrap().doc.selection.is_some()
}

#[test]
fn escape_runs_done_and_keeps_the_changes_made() {
    let (mut h, layer) = harness("Teh cat. Wrold");
    // Change the first word the way the Change button does, and refresh the list.
    let item = h.state().framework.dialogs.get::<CheckSpellingDialog>().unwrap().items()[0].clone();
    change(h.state_mut(), &item, "The");
    let items = relist(h.state_mut());
    h.state_mut().framework.dialogs.get_mut::<CheckSpellingDialog>().unwrap().set_items(items);
    h.run_steps(2);
    assert!(text_of(h.state(), layer).starts_with("The cat"), "the change was made");
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(!open(&h), "Escape closed Check Spelling");
    assert!(text_of(h.state(), layer).starts_with("The cat"), "and the change stays: {}", text_of(h.state(), layer));
    assert!(selected(&h), "Escape went to the dialog, not to the window (which deselects)");
}

#[test]
fn enter_in_change_to_runs_done_and_does_not_change_the_word() {
    let (mut h, layer) = harness("Teh cat");
    let before = text_of(h.state(), layer);
    h.get_by_role_and_label(Role::TextInput, "Change To:").click();
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert!(!open(&h), "Enter closed Check Spelling");
    assert_eq!(text_of(h.state(), layer), before, "the current word was not changed");
    assert!(selected(&h), "the selection under the dialog stays");
}

#[test]
fn enter_with_nothing_focused_runs_done() {
    let (mut h, layer) = harness("Teh cat");
    let before = text_of(h.state(), layer);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert!(!open(&h), "Enter closed Check Spelling");
    assert_eq!(text_of(h.state(), layer), before, "Enter is Done, not Change");
}
