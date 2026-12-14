//! #18261: Enter in Find What or Change To steps to the first match of the next type layer and never replaces.

use egui::{Key, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::LayerContent;
use photocraft_engine::Session;

use super::*;
use crate::Services;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app
}

fn type_layer(app: &mut PhotocraftApp, text: &str) -> LayerId {
    LayerId(app.run("type.create", json!({"text": text, "x": 10, "y": 30})).unwrap()["layer"].as_u64().unwrap())
}

fn text(app: &PhotocraftApp, layer: LayerId) -> &str {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(layer).unwrap().content else { panic!("expected a type layer") };
    &text.text
}

fn harness(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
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

fn enter(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.key_press(Key::Enter);
    h.run_steps(4);
}

fn focused(h: &Harness<'static, Box<PhotocraftApp>>) -> String {
    h.query_by(|node| node.is_focused()).and_then(|node| node.accesskit_node().label()).unwrap_or_default()
}

fn selected(h: &Harness<'static, Box<PhotocraftApp>>) -> (LayerId, usize) {
    let edit = h.state().ui.text_edit.as_ref().expect("a match is selected");
    assert_eq!(inspect(h.state()).unwrap()["hasMatch"], true);
    (LayerId(edit.layer), edit.anchor.min(edit.caret))
}

#[test]
fn enter_selects_the_first_match_of_the_next_layer_wraps_and_never_replaces() {
    let mut app = app();
    let first = type_layer(&mut app, "cat Cat CAT cats");
    let second = type_layer(&mut app, "the cat sat");
    let no_match = type_layer(&mut app, "dog");
    let last = type_layer(&mut app, "concatenate cat");
    app.run("layer.select", json!({"layer": first.0})).unwrap();
    let history = app.session.active().unwrap().history.past_len();
    let mut h = harness(app);

    // Before any search the active layer counts as done.
    enter(&mut h);
    assert_eq!(selected(&h), (second, 4));
    enter(&mut h);
    assert_eq!(selected(&h), (last, 3), "a layer without a match is passed over");
    enter(&mut h);
    assert_eq!(selected(&h), (first, 0), "after the last layer the search wraps");

    // From a match Find Next selected, Enter leaves the rest of that layer.
    command(h.state_mut(), "done").unwrap();
    h.state_mut().run("layer.select", json!({"layer": first.0})).unwrap();
    open(h.state_mut()).unwrap();
    h.run_steps(3);
    command(h.state_mut(), "find").unwrap();
    assert_eq!(selected(&h), (first, 0));
    h.state_mut().ui.find_replace.open.as_mut().unwrap().focus = Some(FocusField::Find);
    h.run_steps(3);
    enter(&mut h);
    assert_eq!(selected(&h), (second, 4), "not the next match in the same layer");

    assert!(inspect(h.state()).is_some(), "the window stays open");
    let entries = h.state().session.active().unwrap().history.entries();
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history, "no history state: {entries:?}");
    for (layer, original) in [(first, "cat Cat CAT cats"), (second, "the cat sat"), (no_match, "dog"), (last, "concatenate cat")] {
        assert_eq!(text(h.state(), layer), original);
    }
}

#[test]
fn enter_keeps_the_focus_in_the_field_it_was_pressed_in() {
    let mut app = app();
    let first = type_layer(&mut app, "cat one");
    let second = type_layer(&mut app, "cat two");
    let third = type_layer(&mut app, "cat three");
    app.run("layer.select", json!({"layer": first.0})).unwrap();
    let mut h = harness(app);

    enter(&mut h);
    assert_eq!(selected(&h).0, second);
    assert_eq!(focused(&h), "Find What:");

    command(h.state_mut(), "find").unwrap();
    h.run_steps(3);
    assert_eq!(selected(&h).0, third, "Find Next goes on from the match Enter selected");
    // Find Next moves the focus to Change To; Enter there steps on and keeps it there.
    assert_eq!(focused(&h), "Change To:");
    enter(&mut h);
    assert_eq!(selected(&h).0, first, "the search wraps");
    assert_eq!(focused(&h), "Change To:");
    assert_eq!((text(h.state(), first), text(h.state(), third)), ("cat one", "cat three"), "Enter in Change To does not replace either");
}

#[test]
fn enter_with_search_all_layers_off_closes_without_changes() {
    let mut app = app();
    let layer = type_layer(&mut app, "cat cat");
    let history = app.session.active().unwrap().history.past_len();
    let mut h = harness(app);
    set_field(h.state_mut(), "allLayers", json!(false)).unwrap();
    h.run_steps(2);
    enter(&mut h);
    assert!(inspect(h.state()).is_none(), "the window closed");
    assert_eq!(text(h.state(), layer), "cat cat");
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
    open(h.state_mut()).unwrap();
    assert_eq!(inspect(h.state()).unwrap()["fields"]["allLayers"], false, "the next opening keeps Search All Layers off");
}

#[test]
fn next_layer_through_automation_matches_the_key() {
    let mut app = app();
    let first = type_layer(&mut app, "cat cat");
    let second = type_layer(&mut app, "a cat");
    app.run("layer.select", json!({"layer": first.0})).unwrap();
    let reply = app.run(COMMAND, json!({"find": "cat", "replace": "dog", "action": "nextLayer"})).unwrap();
    assert_eq!(reply["found"]["layer"], second.0);
    assert_eq!(text(&app, first), "cat cat");
    open(&mut app).unwrap();
    set_field(&mut app, "find", json!("cat")).unwrap();
    app.run("layer.select", json!({"layer": first.0})).unwrap();
    assert_eq!(command(&mut app, "nextLayer").unwrap()["found"]["layer"], second.0);
}
