use egui::accesskit::{HasPopup, Role};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::state::Tool;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn harness() -> (AppHarness, u64, u64) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    let content = app.run("layer.new.layer", json!({"name": "Photo"})).unwrap()["layer"].as_u64().unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#803010"})).unwrap();
    let frame = app.run("layer.new.frame", json!({"x": 80, "y": 60, "width": 100, "height": 80})).unwrap()["layer"].as_u64().unwrap();
    app.ui.tool = Tool::Frame;
    app.ui.panels.context_task_bar = true;
    (app_harness(app), frame, content)
}

fn control(h: &mut AppHarness, method: &str, params: Value) -> Value {
    let ctx = h.ctx.clone();
    let (request, _reply) = ControlRequest::new(method, params);
    let Reply::Done(reply) = handle(h.state_mut(), &ctx, &request) else { panic!("{method} should reply immediately") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

fn task_bar(h: &mut AppHarness) -> Value {
    control(h, "ui.inspect", json!({}))["taskBar"].clone()
}

fn assert_frame_bar(h: &mut AppHarness, variant: &str, buttons: &[&str]) -> [f32; 4] {
    let bar = task_bar(h);
    assert_eq!(bar["enabled"], true);
    assert_eq!(bar["visible"], true);
    assert_eq!(bar["kind"], "frame");
    assert_eq!(bar["variant"], variant);
    assert_eq!(bar["buttons"], json!(buttons));

    let (more, actions) = buttons.split_last().expect("the Frame bar has a More menu");
    let menus: Vec<_> = h
        .query_all_by_role_and_label(Role::Button, more)
        .filter(|button| button.accesskit_node().has_popup() == Some(HasPopup::Menu))
        .map(|button| button.rect())
        .collect();
    let groups: Vec<_> = h
        .query_all_by_role_and_label(Role::Group, "Frame")
        .filter(|group| actions.iter().all(|&button| group.query_by_role_and_label(Role::Button, button).is_some()))
        .map(|group| group.rect())
        .collect();
    // Properties also has a Frame group with the image action. Only the contextual bar
    // surrounds the More options button, which can be outside its accessibility subtree.
    let rect = groups
        .iter()
        .copied()
        .find(|group| group.is_finite() && group.is_positive() && menus.iter().any(|menu| group.contains(menu.center())))
        .unwrap_or_else(|| panic!("no rendered Frame group surrounds its More menu: groups={groups:?}, menus={menus:?}"));
    let inspected: [f32; 4] = serde_json::from_value(bar["rect"].clone()).unwrap();
    assert_eq!(inspected, [rect.min.x, rect.min.y, rect.max.x, rect.max.y]);
    inspected
}

fn assert_hidden(h: &mut AppHarness) {
    let bar = task_bar(h);
    assert_eq!(bar["visible"], false);
    assert!(bar["rect"].is_null());
    assert!(bar.get("kind").is_none() && bar.get("variant").is_none() && bar.get("buttons").is_none());
}

#[test]
fn inspect_reports_the_rendered_empty_and_filled_frame_task_bar() {
    let (mut h, frame, content) = harness();
    assert_frame_bar(&mut h, "empty", &["Import Image…", "More options"]);
    h.state_mut().run("layer.frame.setContent", json!({"layer": frame, "content": content})).unwrap();
    assert_hidden(&mut h);
    h.run_steps(6);
    assert_frame_bar(&mut h, "filled", &["Replace Image…", "Fit Content to Frame", "More options"]);
}

#[test]
fn inspect_tracks_frame_task_bar_moves_and_drops_hidden_bounds() {
    let (mut h, frame, _) = harness();
    let buttons = ["Import Image…", "More options"];
    let before = assert_frame_bar(&mut h, "empty", &buttons);
    h.state_mut().run("layer.frame.set", json!({"layer": frame, "transform": [100, 0, 0, 80, 180, 100]})).unwrap();
    h.run_steps(6);
    let moved = assert_frame_bar(&mut h, "empty", &buttons);
    assert_ne!(moved, before, "inspection follows the new rendered position");

    let toggle = json!({"id": "window.panel.contextualTaskBar"});
    control(&mut h, "ui.menu.invoke", toggle.clone());
    assert_hidden(&mut h);
    h.run_steps(6);
    assert_hidden(&mut h);
    control(&mut h, "ui.menu.invoke", toggle);
    assert_hidden(&mut h);
    h.run_steps(6);
    assert_frame_bar(&mut h, "empty", &buttons);
}
