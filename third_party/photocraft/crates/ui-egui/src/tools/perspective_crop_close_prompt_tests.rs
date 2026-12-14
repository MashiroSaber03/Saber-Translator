//! #18074: closing the document (File > Close, Ctrl+W) while a Perspective Crop quad is pending asks "Crop the image
//! before closing?" with Crop (the default), Cancel and Don't Crop. Crop commits one "Perspective Crop" step and goes on
//! to the unsaved-changes question, Don't Crop drops the quad and goes on, Cancel keeps the document and the quad.
//! Without a quad the close is as before.

use craft::ui::dialog::{DialogId, StandardPrompt};
use egui_kittest::Harness;
use serde_json::json;

use super::*;
use crate::control::{ControlRequest, Reply, handle};

type App = Harness<'static, Box<PhotocraftApp>>;

/// The quad's corners (TL, TR, BR, BL; document px), inside the 160 x 120 document.
const QUAD: [[f64; 2]; 4] = [[20.0, 15.0], [150.0, 20.0], [140.0, 110.0], [25.0, 100.0]];

/// The whole app over a 160 x 120 document with the Perspective Crop tool and, with `quad`, a quad pending.
fn harness(quad: bool) -> App {
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.session.edit_prefs(|prefs| prefs.general.auto_show_home_screen = false);
        app.run("file.new", json!({"width": 160, "height": 120})).unwrap();
        app.ui.tool = Tool::PerspectiveCrop;
        app
    });
    h.run_steps(4);
    if quad {
        h.state_mut().canvas_tools.perspective.tool.set(Some(QUAD.map(|[x, y]| craft::behavior::kurbo::Point::new(x, y))));
        h.run_steps(2);
    }
    h
}

fn steps(h: &App) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

fn size(h: &App) -> (u32, u32) {
    let d = &h.state().session.active().unwrap().doc;
    (d.size.width, d.size.height)
}

fn prompt(h: &App) -> Option<DialogId> {
    crate::dialogs::alerts::prompt_tagged::<CloseDocument>(h.state())
}

fn close(h: &mut App) -> Result<Value, String> {
    let ctx = h.ctx.clone();
    let result = crate::menus::invoke(h.state_mut(), &ctx, "file.close", json!({}));
    h.run_steps(2);
    result
}

/// Answers the open prompt as its buttons do: the choice field, then confirm.
fn answer_with(h: &mut App, choice: &str) {
    let ctx = h.ctx.clone();
    let id = prompt(h).expect("the prompt is open");
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "choice", json!(choice)).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(2);
}

fn quad_pending(h: &App) -> bool {
    pending(h.state())
}

fn documents(h: &App) -> usize {
    h.state().session.documents().len()
}

/// The labels of the open prompt's buttons, in the order it was given.
fn buttons(h: &App) -> Vec<String> {
    let prompt = h.state().framework.dialogs.get::<StandardPrompt>().expect("a prompt is open");
    prompt.shown_buttons(h.state().framework.host()).into_iter().map(|(_, label)| label).collect()
}

#[test]
fn a_close_with_a_quad_asks_first_and_changes_nothing() {
    let mut h = harness(true);
    let before = (steps(&h), size(&h));
    close(&mut h).unwrap();
    assert!(prompt(&h).is_some(), "the prompt opens");
    assert!(h.state().discard.is_none(), "the unsaved-changes question waits for the answer");
    assert_eq!((steps(&h), size(&h), documents(&h), quad_pending(&h)), (before.0, before.1, 1, true));
    let mut labels = buttons(&h);
    labels.sort();
    assert_eq!(labels, ["Cancel", "Crop", "Don't Crop"]);
    // A second close while it is up leaves the one prompt.
    close(&mut h).unwrap();
    assert!(prompt(&h).is_some());
}

#[test]
fn without_a_quad_the_close_is_as_before() {
    let mut h = harness(false);
    close(&mut h).unwrap();
    assert!(prompt(&h).is_none(), "no crop question");
    assert!(h.state().discard.is_some() || documents(&h) == 0, "the usual close path ran");
    // Clicked corners without a quad don't ask either.
    let mut h = harness(false);
    h.state_mut().canvas_tools.perspective.tool.set(None);
    close(&mut h).unwrap();
    assert!(prompt(&h).is_none());
}

#[test]
fn another_tool_does_not_ask() {
    let mut h = harness(true);
    h.state_mut().ui.tool = Tool::Brush;
    close(&mut h).unwrap();
    assert!(prompt(&h).is_none());
}

#[test]
fn crop_commits_one_step_then_asks_about_unsaved_changes() {
    let mut h = harness(true);
    let before = steps(&h);
    close(&mut h).unwrap();
    answer_with(&mut h, "proceed");
    assert_eq!(steps(&h), before + 1, "one history state");
    assert_ne!(size(&h), (160, 120), "the image was cropped");
    assert!(!quad_pending(&h));
    assert!(prompt(&h).is_none());
    assert!(h.state().discard.is_some(), "the unsaved-changes question follows");
    assert_eq!(documents(&h), 1, "nothing closed yet");
    // Cancel in that question keeps the cropped document.
    let (ctx, id) = (h.ctx.clone(), h.state().framework.dialogs.open_dialogs().last().expect("the question is open").id);
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "choice", json!("cancel")).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(2);
    assert!(h.state().discard.is_none(), "the question is over");
    assert_eq!(documents(&h), 1);
    assert_ne!(size(&h), (160, 120));
}

#[test]
fn dont_crop_drops_the_quad_and_closes() {
    let mut h = harness(true);
    let before = (steps(&h), size(&h));
    close(&mut h).unwrap();
    answer_with(&mut h, "alternate");
    assert!(!quad_pending(&h), "the session is over");
    assert!(prompt(&h).is_none());
    assert!(documents(&h) == 0 || h.state().discard.is_some(), "closed, or asking about unsaved changes");
    if documents(&h) == 1 {
        assert_eq!((steps(&h), size(&h)), before, "the document is unchanged");
    }
}

#[test]
fn cancel_keeps_the_document_and_the_quad() {
    let mut h = harness(true);
    let before = (steps(&h), size(&h));
    close(&mut h).unwrap();
    answer_with(&mut h, "cancel");
    assert!(prompt(&h).is_none());
    assert!(h.state().discard.is_none());
    assert_eq!((steps(&h), size(&h), documents(&h), quad_pending(&h)), (before.0, before.1, 1, true));
}

#[test]
fn the_prompt_is_listed_and_answered_over_the_control_channel() {
    let mut h = harness(true);
    let ctx = h.ctx.clone();
    close(&mut h).unwrap();
    let (inspect, _rx) = ControlRequest::new("ui.inspect", json!({}));
    let Reply::Done(inspect) = handle(h.state_mut(), &ctx, &inspect) else { panic!("ui.inspect replies at once") };
    let dialog = inspect["result"]["dialogs"].as_array().unwrap().last().cloned().expect("listed");
    let (set, _rx) = ControlRequest::new("ui.dialog.set", json!({"dialog": dialog["id"], "field": "choice", "value": "proceed"}));
    assert!(matches!(handle(h.state_mut(), &ctx, &set), Reply::Done(v) if v["ok"] == true));
    let (confirm, _rx) = ControlRequest::new("ui.dialog.confirm", json!({"dialog": dialog["id"]}));
    assert!(matches!(handle(h.state_mut(), &ctx, &confirm), Reply::Done(v) if v["ok"] == true));
    h.run_steps(2);
    assert_ne!(size(&h), (160, 120), "Crop cropped");
    // ui.dialog.cancel keeps the document and the quad.
    let mut h = harness(true);
    // The new harness has its own egui context: the control request goes through that one.
    let ctx = h.ctx.clone();
    close(&mut h).unwrap();
    let id = prompt(&h).expect("open");
    let (cancel, _rx) = ControlRequest::new("ui.dialog.cancel", json!({"dialog": id.value()}));
    assert!(matches!(handle(h.state_mut(), &ctx, &cancel), Reply::Done(v) if v["ok"] == true));
    h.run_steps(2);
    assert_eq!((documents(&h), quad_pending(&h), size(&h)), (1, true, (160, 120)));
}

/// The prompt asks about one document's quad: when another is active by the answer, nothing is cropped or closed.
#[test]
fn an_answer_for_another_document_changes_nothing() {
    let mut h = harness(true);
    close(&mut h).unwrap();
    h.state_mut().run("file.new", json!({"width": 90, "height": 70})).unwrap();
    h.run_steps(2);
    let before = steps(&h);
    answer_with(&mut h, "proceed");
    assert_eq!((steps(&h), size(&h), documents(&h)), (before, (90, 70), 2));
    assert!(h.state().ui.status_error, "the refusal is reported");
}

/// The close waits for the answer by the document, not by the tab index it had: a tab before it closing meanwhile
/// must not make the answer close nothing, or the wrong document.
#[test]
fn the_answer_closes_the_asked_document_after_the_tabs_shifted() {
    let mut h = harness(false);
    h.state_mut().run("file.new", json!({"width": 90, "height": 70})).unwrap();
    h.run_steps(2);
    h.state_mut().canvas_tools.perspective.tool.set(Some(QUAD.map(|[x, y]| craft::behavior::kurbo::Point::new(x, y))));
    h.run_steps(2);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "file.close", json!({"document": 1})).unwrap();
    h.run_steps(2);
    assert!(prompt(&h).is_some(), "the prompt opens for the active tab");
    // The first tab closes while the prompt is up: the asked document is now tab 0.
    h.state_mut().run("file.close", json!({"document": 0})).unwrap();
    h.run_steps(2);
    assert_eq!(documents(&h), 1);
    answer_with(&mut h, "alternate");
    assert!(documents(&h) == 0 || h.state().discard.is_some(), "the asked document is the one that closes");
    assert!(!h.state().ui.status_error, "no refusal for a stale index");
}
