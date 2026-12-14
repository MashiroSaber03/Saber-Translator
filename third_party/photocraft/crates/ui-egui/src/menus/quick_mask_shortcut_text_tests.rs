use egui::{Key, Modifiers};
use serde_json::{Value, json};

use crate::control::{ControlRequest, Reply};
use crate::input::shortcut_dispatch::tests::{app_harness, tap};
use crate::panels::QUICK_MASK;
use crate::{PhotocraftApp, Services};

fn quick_mask_menu_row(app: &mut PhotocraftApp) -> Option<Value> {
    let ctx = app.ctx().clone();
    let (request, _reply) = ControlRequest::new("ui.menu.list", json!({}));
    let Reply::Done(reply) = crate::control::handle(app, &ctx, &request) else { return None };
    reply["result"].as_array()?.iter().find(|row| row["id"] == QUICK_MASK && row["path"] == json!(["Select"])).cloned()
}

fn quick_mask(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|state| state.doc.quick_mask.is_some())
}

#[test]
fn quick_mask_menu_omits_the_hint_while_q_still_toggles_after_a_shortcut_reset() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    let mut h = app_harness(app);
    let row = quick_mask_menu_row(h.state_mut()).expect("Quick Mask stays in the Select menu");
    assert!(row["shortcut"].is_null(), "the Select menu does not show a Quick Mask shortcut: {row}");

    tap(&mut h, Key::Q, Modifiers::NONE);
    assert!(quick_mask(h.state()), "Q is bound by default");
    tap(&mut h, Key::Q, Modifiers::NONE);
    assert!(!quick_mask(h.state()));

    h.state_mut().run("edit.keyboardShortcuts", json!({"set": {(QUICK_MASK): ""}})).unwrap();
    h.run_steps(2);
    tap(&mut h, Key::Q, Modifiers::NONE);
    assert!(!quick_mask(h.state()), "the user can remove Q");

    h.state_mut().run("edit.keyboardShortcuts", json!({"reset": true})).unwrap();
    h.run_steps(2);
    tap(&mut h, Key::Q, Modifiers::NONE);
    assert!(quick_mask(h.state()), "reset restores Q");
    let row = quick_mask_menu_row(h.state_mut()).expect("Quick Mask stays in the Select menu");
    assert!(row["shortcut"].is_null(), "the Select menu does not show a Quick Mask shortcut: {row}");
}
