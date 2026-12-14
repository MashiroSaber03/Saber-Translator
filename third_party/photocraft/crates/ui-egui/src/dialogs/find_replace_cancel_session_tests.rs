//! #14667 and #18263: the replacements of one window session are one history state "Find Replace", and Cancel on a
//! hidden or locked layer question takes that whole session back.

use super::*;
use crate::Services;
use photocraft_doc::LayerContent;
use photocraft_engine::Session;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app
}

fn type_layer(app: &mut PhotocraftApp, name: &str, text: &str) -> u64 {
    let layer = app.run("type.create", json!({"text": text, "x": 10, "y": 30})).unwrap()["layer"].as_u64().unwrap();
    app.run("layer.setProps", json!({"layer": layer, "name": name})).unwrap();
    layer
}

fn text(app: &PhotocraftApp, layer: u64) -> &str {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(LayerId(layer)).unwrap().content else { panic!("expected a type layer") };
    &text.text
}

fn history(app: &PhotocraftApp) -> Vec<String> {
    app.session.active().unwrap().history.entries()
}

struct Doc {
    t1: u64,
    h1: u64,
    l1: u64,
    l2: u64,
    t2: u64,
}

/// The issue's test document, bottom to top: T1, H1 (hidden), L1 (locked), H2 (hidden), L2 (locked), T2; T1 active,
/// the window open with Find What "cat" and Change To "dog".
fn document() -> (Box<PhotocraftApp>, Doc) {
    let mut app = app();
    let t1 = type_layer(&mut app, "T1", "cat one");
    let mut blocked = |name: &str, text: &str, hidden: bool| {
        let layer = type_layer(&mut app, name, text);
        app.run("layer.setProps", json!({"layer": layer, "visible": !hidden, "locked": !hidden})).unwrap();
        layer
    };
    let (h1, l1, _h2, l2) = (blocked("H1", "cat h1", true), blocked("L1", "cat l1", false), blocked("H2", "cat h2", true), blocked("L2", "cat l2", false));
    let t2 = type_layer(&mut app, "T2", "cat two");
    app.run("layer.select", json!({"layer": t1})).unwrap();
    open(&mut app).unwrap();
    set_field(&mut app, "find", json!("cat")).unwrap();
    set_field(&mut app, "replace", json!("dog")).unwrap();
    (app, Doc { t1, h1, l1, l2, t2 })
}

#[test]
fn every_replacement_of_a_session_is_one_find_replace_state_that_one_undo_takes_back() {
    let mut app = app();
    let first = type_layer(&mut app, "First", "cat Cat CAT cats");
    let second = type_layer(&mut app, "Second", "a cat");
    app.run("layer.select", json!({"layer": first})).unwrap();
    let before = history(&app);
    open(&mut app).unwrap();
    set_field(&mut app, "find", json!("cat")).unwrap();
    set_field(&mut app, "replace", json!("dog")).unwrap();
    command(&mut app, "find").unwrap();
    command(&mut app, "change").unwrap();
    command(&mut app, "find").unwrap();
    for _ in 0..3 {
        command(&mut app, "changeFind").unwrap();
    }
    command(&mut app, "changeAll").unwrap();
    command(&mut app, "done").unwrap();
    assert_eq!(text(&app, first), "dog dog dog dogs");
    assert_eq!(text(&app, second), "a dog");
    assert_eq!(history(&app)[before.len()..], ["Find Replace"]);

    app.run("edit.undo", json!({})).unwrap();
    assert_eq!((text(&app, first), text(&app, second)), ("cat Cat CAT cats", "a cat"));
}

#[test]
fn each_opening_is_its_own_state_and_an_opening_without_a_replacement_adds_none() {
    let mut app = app();
    let layer = type_layer(&mut app, "Layer", "cat cat");
    let before = history(&app).len();
    for _ in 0..2 {
        open(&mut app).unwrap();
        set_field(&mut app, "find", json!("cat")).unwrap();
        set_field(&mut app, "replace", json!("dog")).unwrap();
        command(&mut app, "find").unwrap();
        command(&mut app, "change").unwrap();
        command(&mut app, "done").unwrap();
    }
    open(&mut app).unwrap();
    command(&mut app, "find").unwrap();
    command(&mut app, "done").unwrap();
    assert_eq!(text(&app, layer), "dog dog");
    assert_eq!(history(&app)[before..], ["Find Replace", "Find Replace"]);
}

#[test]
fn cancel_after_a_change_takes_the_change_back_and_closes_the_window() {
    let (mut app, doc) = document();
    let before = history(&app);
    assert_eq!(command(&mut app, "find").unwrap()["found"]["layer"], doc.t1);
    command(&mut app, "change").unwrap();
    assert_eq!(text(&app, doc.t1), "dog one");
    command(&mut app, "find").unwrap();
    assert_eq!(inspect(&app).unwrap()["warning"]["layer"], doc.h1);

    assert_eq!(command(&mut app, "cancelSearch").unwrap()["cancelled"], true);
    assert!(inspect(&app).is_none(), "Cancel closes the window");
    assert_eq!(text(&app, doc.t1), "cat one");
    assert_eq!(history(&app), before);
    assert!(!app.session.active().unwrap().history.can_redo(), "nothing is left to redo");
    assert_eq!(app.session.active().unwrap().active_layer, Some(LayerId(doc.t1)));

    open(&mut app).unwrap();
    let fields = inspect(&app).unwrap()["fields"].clone();
    assert_eq!((&fields["find"], &fields["replace"]), (&json!("cat"), &json!("dog")));
}

#[test]
fn cancel_during_a_change_all_changes_nothing() {
    let (mut app, doc) = document();
    let before = history(&app);
    command(&mut app, "changeAll").unwrap();
    assert_eq!(inspect(&app).unwrap()["warning"]["layer"], doc.h1);
    command(&mut app, "skipAll").unwrap();
    assert_eq!(inspect(&app).unwrap()["warning"]["layer"], doc.l1);
    command(&mut app, "skip").unwrap();
    assert_eq!(inspect(&app).unwrap()["warning"]["layer"], doc.l2);
    command(&mut app, "cancelSearch").unwrap();
    assert!(inspect(&app).is_none());
    assert_eq!((text(&app, doc.t1), text(&app, doc.t2)), ("cat one", "cat two"));
    assert_eq!(history(&app), before);
    assert_eq!(app.session.active().unwrap().active_layer, Some(LayerId(doc.t1)));
}

#[test]
fn done_keeps_the_changes_of_the_session() {
    let (mut app, doc) = document();
    command(&mut app, "find").unwrap();
    command(&mut app, "change").unwrap();
    command(&mut app, "done").unwrap();
    assert_eq!(text(&app, doc.t1), "dog one");
    assert_eq!(history(&app).last().map(String::as_str), Some("Find Replace"));
}

#[test]
fn cancel_leaves_an_edit_made_after_the_session_state_alone() {
    let (mut app, doc) = document();
    command(&mut app, "find").unwrap();
    command(&mut app, "change").unwrap();
    // An edit outside the window comes after the session's state: Cancel must not take that edit back instead.
    app.run("layer.setProps", json!({"layer": doc.t2, "name": "Renamed"})).unwrap();
    let before = history(&app);
    command(&mut app, "find").unwrap();
    // The replacement cannot be taken back without the rename: Cancel says so instead of reporting it gone.
    assert_eq!(command(&mut app, "cancelSearch").unwrap()["rolledBack"], false);
    assert!(app.ui.status.contains("could not take back"), "{}", app.ui.status);
    assert_eq!(history(&app), before);
    assert_eq!(app.session.active().unwrap().doc.layer(LayerId(doc.t2)).unwrap().name, "Renamed");
}

#[test]
fn the_command_without_the_window_records_one_state_per_call() {
    let (mut app, doc) = document();
    command(&mut app, "done").unwrap();
    let before = history(&app).len();
    for _ in 0..2 {
        app.run(COMMAND, json!({"find": "cat", "replace": "dog", "action": "changeAll"})).unwrap();
        app.run(COMMAND, json!({"find": "dog", "replace": "cat", "action": "changeAll"})).unwrap();
    }
    assert_eq!(history(&app)[before..], ["Find Replace"; 4]);
    assert_eq!(text(&app, doc.t1), "cat one");
}

#[test]
fn cancel_takes_nothing_back_when_an_edit_came_between_two_replacements() {
    let mut app = app();
    let t1 = type_layer(&mut app, "T1", "cat one");
    let t2 = type_layer(&mut app, "T2", "cat two");
    let hidden = type_layer(&mut app, "H", "cat hidden");
    app.run("layer.setProps", json!({"layer": hidden, "visible": false})).unwrap();
    app.run("layer.select", json!({"layer": t1})).unwrap();
    open(&mut app).unwrap();
    set_field(&mut app, "find", json!("cat")).unwrap();
    set_field(&mut app, "replace", json!("dog")).unwrap();
    assert_eq!(command(&mut app, "find").unwrap()["found"]["layer"], t1);
    command(&mut app, "change").unwrap();
    // A rename between the two replacements splits them into two history states.
    app.run("layer.setProps", json!({"layer": hidden, "name": "Renamed"})).unwrap();
    assert_eq!(command(&mut app, "find").unwrap()["found"]["layer"], t2);
    command(&mut app, "change").unwrap();
    command(&mut app, "find").unwrap();
    assert_eq!(inspect(&app).unwrap()["warning"]["layer"], hidden);
    let before = history(&app);
    assert_eq!(command(&mut app, "cancelSearch").unwrap()["rolledBack"], false);
    assert_eq!((text(&app, t1), text(&app, t2)), ("dog one", "dog two"), "no replacement is half taken back");
    assert_eq!(history(&app), before);
}
