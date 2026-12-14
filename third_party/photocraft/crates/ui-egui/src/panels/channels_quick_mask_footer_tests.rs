//! #19852: in Quick Mask the Channels footer greys Save Selection as Channel and enables Delete Channel, whose click
//! leaves Quick Mask like the Quick Mask button; out of Quick Mask the footer keeps its states.

use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::QUICK_MASK;

type H = Harness<'static, Box<PhotocraftApp>>;

const LOAD: &str = "Load channel as selection";
const SAVE: &str = "Save selection as channel";
const NEW: &str = "Create new channel";
const DELETE: &str = "Delete current channel";

/// The issue's document: 200 x 100 px with a selection 50,25-150,75, its Channels panel shown.
fn harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("select.rect", json!({"x": 50, "y": 25, "width": 100, "height": 50})).unwrap();
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(320.0, 480.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| super::show(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

fn enabled(h: &H, name: &str) -> bool {
    !h.get_by_label(name).accesskit_node().is_disabled()
}

fn quick_mask_on(h: &H) -> bool {
    h.state().session.active().is_some_and(|st| st.doc.quick_mask.is_some())
}

#[test]
fn out_of_quick_mask_the_footer_keeps_its_states() {
    let h = harness();
    assert!(enabled(&h, LOAD) && enabled(&h, NEW), "Load and New stay enabled");
    assert!(enabled(&h, SAVE), "Save Selection as Channel is enabled");
    assert!(!enabled(&h, DELETE), "Delete Channel is greyed with the composite targeted");
}

#[test]
fn in_quick_mask_save_is_greyed_and_delete_is_enabled() {
    let mut h = harness();
    h.state_mut().run(QUICK_MASK, json!({})).unwrap();
    h.run_steps(4);
    assert!(quick_mask_on(&h));
    assert!(enabled(&h, LOAD) && enabled(&h, NEW), "Load and New stay enabled");
    assert!(!enabled(&h, SAVE), "Save Selection as Channel is greyed");
    assert!(enabled(&h, DELETE), "Delete Channel is enabled on the Quick Mask row");
}

#[test]
fn delete_on_the_quick_mask_row_leaves_quick_mask_like_its_button() {
    let mut h = harness();
    let before = h.state_mut().run("document.inspect", json!({})).unwrap()["selectionBounds"].clone();
    h.state_mut().run(QUICK_MASK, json!({})).unwrap();
    h.run_steps(4);
    h.get_by_label(DELETE).click();
    h.run_steps(4);
    assert!(!quick_mask_on(&h), "Delete left Quick Mask");
    assert_eq!(h.state_mut().run("document.inspect", json!({})).unwrap()["selectionBounds"], before, "the selection is back, as with the button");
    assert!(enabled(&h, SAVE) && !enabled(&h, DELETE), "the footer is back to its states out of Quick Mask");
}

#[test]
fn delete_with_an_all_black_mask_warns_that_no_pixels_are_selected() {
    let mut h = harness();
    h.state_mut().run(QUICK_MASK, json!({})).unwrap();
    h.state_mut().run("edit.fill", json!({"color": "#000000"})).unwrap();
    h.run_steps(4);
    h.get_by_label(DELETE).click();
    h.run_steps(4);
    assert!(!quick_mask_on(&h), "Delete left Quick Mask");
    assert_eq!(crate::dialogs::alerts::alerts(h.state()).len(), 1, "the alert, as with the Quick Mask button");
}

#[test]
fn exit_quick_mask_in_the_row_menu_warns_that_no_pixels_are_selected() {
    let mut h = harness();
    h.state_mut().run(QUICK_MASK, json!({})).unwrap();
    h.state_mut().run("edit.fill", json!({"color": "#000000"})).unwrap();
    h.run_steps(4);
    let ctx = h.ctx.clone();
    super::run_command(h.state_mut(), &ctx, super::ChannelsCommands::ExitQuickMask, Some(super::Row::QuickMask));
    h.run_steps(4);
    assert!(!quick_mask_on(&h), "Exit Quick Mask left Quick Mask");
    assert_eq!(crate::dialogs::alerts::alerts(h.state()).len(), 1, "the alert, as with the Quick Mask button");
}
