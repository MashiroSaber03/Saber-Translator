use craft::host::target::Os;
use craft::ui::shell::chrome_state;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, ViewportId};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::{app_harness, tap};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn harness() -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1600, "height": 1000, "resolution": 72})).unwrap();
    app_harness(app)
}

fn open_dialog(h: &mut AppHarness, command: &str) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, command, json!({})).unwrap();
    h.run_steps(6);
    assert!(h.state().dialog_open(), "{command} opens its dialog");
}

fn tab(h: &mut AppHarness, modifiers: Modifiers) {
    let before = chrome_state(&h.ctx, ViewportId::ROOT);
    tap(h, Key::Tab, modifiers);
    assert!(h.state().dialog_open(), "Tab leaves the dialog open");
    assert_eq!(chrome_state(&h.ctx, ViewportId::ROOT), before, "Tab leaves the editor chrome unchanged");
}

fn assert_focus(h: &AppHarness, role: Role, label: &str) {
    assert!(h.get_by_role_and_label(role, label).is_focused(), "{label} has keyboard focus");
}

#[test]
fn image_size_tabs_from_width_through_its_unit_to_height_and_back() {
    let mut h = harness();
    open_dialog(&mut h, "image.imageSize");
    assert_focus(&h, Role::SpinButton, "Width");

    // Typing with the opening focus replaces the selected Width value.
    h.event(Event::Text("800".into()));
    h.run_steps(2);
    tab(&mut h, Modifiers::NONE);
    assert_focus(&h, Role::ComboBox, "Width unit");
    assert_eq!(h.get_by_role_and_label(Role::SpinButton, "Width").accesskit_node().value().as_deref(), Some("800"));

    tab(&mut h, Modifiers::NONE);
    assert_focus(&h, Role::SpinButton, "Height");
    tab(&mut h, Modifiers::SHIFT);
    assert_focus(&h, Role::ComboBox, "Width unit");
    tab(&mut h, Modifiers::SHIFT);
    assert_focus(&h, Role::SpinButton, "Width");
}

fn focused_alert_button(h: &AppHarness) -> String {
    h.get_by_role(Role::AlertDialog)
        .query_all_by_role(Role::Button)
        .find(|node| node.is_focused())
        .and_then(|node| node.accesskit_node().label())
        .expect("keyboard focus is on an alert button")
}

#[test]
fn unsaved_changes_alert_tabs_through_its_buttons_and_wraps_both_ways() {
    let mut h = harness();
    craft::ui::testing::windows::set_os(&h.ctx, Os::Windows);
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    open_dialog(&mut h, "file.close");
    assert_eq!(focused_alert_button(&h), "Save", "the default action has initial focus");

    // The title bar's Close button can also be part of this cycle.
    let mut order = vec![focused_alert_button(&h)];
    for _ in 0..4 {
        tab(&mut h, Modifiers::NONE);
        let button = focused_alert_button(&h);
        if button == order[0] {
            break;
        }
        assert!(!order.contains(&button), "a button repeats before the cycle wraps: {button}");
        order.push(button);
    }
    assert_eq!(focused_alert_button(&h), "Save", "forward Tab wraps to the default action");
    assert!(order.iter().any(|button| button == "Don't Save"), "Tab reaches Don't Save: {order:?}");
    assert!(order.iter().any(|button| button == "Cancel"), "Tab reaches Cancel: {order:?}");

    for button in order.iter().rev() {
        tab(&mut h, Modifiers::SHIFT);
        assert_eq!(focused_alert_button(&h), *button, "Shift+Tab follows the same cycle in reverse");
    }
    assert_eq!(h.state().session.documents().len(), 1, "moving focus does not choose an answer");
}

#[test]
fn levels_tabs_from_input_black_to_gamma_and_back() {
    let mut h = harness();
    open_dialog(&mut h, "image.adjustments.levels");
    assert_focus(&h, Role::SpinButton, "Input black");
    tab(&mut h, Modifiers::NONE);
    assert_focus(&h, Role::SpinButton, "Gamma");
    tab(&mut h, Modifiers::SHIFT);
    assert_focus(&h, Role::SpinButton, "Input black");
}
