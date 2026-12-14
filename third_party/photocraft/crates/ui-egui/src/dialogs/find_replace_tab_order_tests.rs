//! #18267: Tab and Shift+Tab visit every field, checkbox and enabled button of Find and Replace Text in order.

use egui::{Event, Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;

use super::*;
use crate::Services;

const IDLE_STOPS: [&str; 10] =
    ["Find What:", "Change To:", "Search All Layers", "Forward", "Case Sensitive", "Whole Word Only", "Ignore Accents", "Done", "Find Next", "Change All"];

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("type.create", json!({"text": "cat cat", "x": 10, "y": 30})).unwrap();
    let mut h = Harness::builder().with_size(vec2(960.0, 660.0)).build_ui_state(
        |ui, app| {
            super::show(app, ui.ctx());
            escape(app, ui.ctx());
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    open(h.state_mut()).unwrap();
    set_field(h.state_mut(), "find", json!("cat")).unwrap();
    set_field(h.state_mut(), "replace", json!("dog")).unwrap();
    h.run_steps(4);
    h
}

fn focused(h: &Harness<'static, Box<PhotocraftApp>>) -> String {
    h.query_by(|node| node.is_focused()).and_then(|node| node.accesskit_node().label()).unwrap_or_default()
}

fn walk(h: &mut Harness<'static, Box<PhotocraftApp>>, modifiers: Modifiers, steps: usize) -> Vec<String> {
    (0..steps)
        .map(|_| {
            h.key_press_modifiers(modifiers, Key::Tab);
            h.run_steps(2);
            focused(h)
        })
        .collect()
}

#[test]
fn tab_visits_every_enabled_stop_and_wraps() {
    let mut h = harness();
    assert_eq!(focused(&h), "Find What:");
    let mut expected: Vec<_> = IDLE_STOPS[1..].iter().map(ToString::to_string).collect();
    expected.push("Find What:".into());
    assert_eq!(walk(&mut h, Modifiers::NONE, IDLE_STOPS.len()), expected, "greyed Change and Change/Find are no stops");

    let backwards: Vec<_> = IDLE_STOPS.iter().rev().map(ToString::to_string).collect();
    assert_eq!(walk(&mut h, Modifiers::SHIFT, IDLE_STOPS.len()), backwards, "Shift+Tab walks them backwards");
}

#[test]
fn with_a_match_change_and_change_find_are_stops() {
    let mut h = harness();
    command(h.state_mut(), "find").unwrap();
    h.run_steps(3);
    assert_eq!(focused(&h), "Change To:");
    let stops = walk(&mut h, Modifiers::NONE, 11);
    assert_eq!(&stops[6..], ["Find Next", "Change", "Change All", "Change/Find", "Find What:"]);
}

#[test]
fn a_field_reached_by_tab_has_all_its_text_selected() {
    let mut h = harness();
    walk(&mut h, Modifiers::NONE, 1);
    h.event(Event::Text("bird".into()));
    h.run_steps(2);
    assert_eq!(inspect(h.state()).unwrap()["fields"]["replace"], "bird", "typing replaced the whole text");
    walk(&mut h, Modifiers::SHIFT, 1);
    h.event(Event::Text("owl".into()));
    h.run_steps(2);
    assert_eq!(inspect(h.state()).unwrap()["fields"]["find"], "owl");
}

#[test]
fn space_leaves_a_focused_checkbox_and_presses_a_focused_button() {
    let mut h = harness();
    let stops = walk(&mut h, Modifiers::NONE, 2);
    assert_eq!(stops[1], "Search All Layers");
    h.key_press(Key::Space);
    h.run_steps(2);
    assert_eq!(inspect(h.state()).unwrap()["fields"]["allLayers"], true, "Space does not toggle a checkbox");
    h.get_by_label("Search All Layers").click();
    h.run_steps(2);
    assert_eq!(inspect(h.state()).unwrap()["fields"]["allLayers"], false, "a click does");

    // Enter on a focused Find Next acts as Find Next; Space on a focused Done closes the window.
    h.state_mut().ui.find_replace.open.as_mut().unwrap().focus = Some(FocusField::Find);
    h.run_steps(2);
    walk(&mut h, Modifiers::NONE, 8);
    assert_eq!(focused(&h), "Find Next");
    h.key_press(Key::Enter);
    h.run_steps(3);
    assert_eq!(inspect(h.state()).unwrap()["hasMatch"], true);
    assert_eq!(h.state().ui.text_edit.as_ref().map(|edit| edit.anchor), Some(0), "the first match, not the next layer");
    h.state_mut().ui.find_replace.open.as_mut().unwrap().focus = Some(FocusField::Find);
    h.run_steps(2);
    let stops = walk(&mut h, Modifiers::SHIFT, 1);
    assert_eq!(stops[0], "Change/Find");
    walk(&mut h, Modifiers::SHIFT, 4);
    assert_eq!(focused(&h), "Done");
    h.key_press(Key::Space);
    h.run_steps(3);
    assert!(inspect(h.state()).is_none());
}
