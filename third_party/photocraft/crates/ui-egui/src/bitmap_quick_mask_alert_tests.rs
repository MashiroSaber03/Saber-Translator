use egui::accesskit::Role;
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::shortcut_dispatch::tests::{app_harness, tap};

const MESSAGE: &str = "Could not complete the command because there are no channels available.";
type H = Harness<'static, Box<PhotocraftApp>>;

fn bitmap_harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64, "mode": "bitmap", "depth": 1})).unwrap();
    app_harness(app)
}

fn check_alert_and_dismiss(h: &mut H) {
    assert_eq!(h.query_all_by_role(Role::AlertDialog).count(), 1);
    assert_eq!(h.get_by_role(Role::AlertDialog).get_by_label("OK").accesskit_node().role(), Role::Button);
    let dialogs = h.state().framework.dialogs.open_dialogs();
    assert_eq!(dialogs.len(), 1);
    assert_eq!(dialogs[0].fields.as_ref().unwrap()["message"], MESSAGE);
    tap(h, Key::Enter, Modifiers::NONE);
    assert!(!h.state().dialog_open());
    assert!(h.state().session.active().unwrap().doc.quick_mask.is_none());
}

#[test]
fn bitmap_menu_command_and_q_show_the_same_dismissible_alert() {
    let mut h = bitmap_harness();
    let command = "select.editInQuickMaskMode";
    assert!(crate::menus::is_enabled(h.state(), command));
    let steps = h.state().session.active().unwrap().history.past_len();
    let ctx = h.ctx.clone();

    assert_eq!(crate::menus::invoke(h.state_mut(), &ctx, command, json!({})).unwrap_err(), MESSAGE);
    h.run_steps(4);
    check_alert_and_dismiss(&mut h);

    tap(&mut h, Key::Q, Modifiers::NONE);
    check_alert_and_dismiss(&mut h);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), steps);

    h.state_mut().run("file.new", json!({"width": 64, "height": 64, "mode": "rgb"})).unwrap();
    h.run_steps(4);
    tap(&mut h, Key::Q, Modifiers::NONE);
    assert!(!h.state().dialog_open());
    assert!(h.state().session.active().unwrap().doc.quick_mask.is_some());
}
