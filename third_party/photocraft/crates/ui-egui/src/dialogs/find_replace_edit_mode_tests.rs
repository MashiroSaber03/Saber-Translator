//! #14670: the Find And Replace Text window opened while a type layer is in text-edit mode searches that layer from
//! the caret, keeps the edit open and adds its replacements to the edit's one "Edit Type Layer" state.

use super::*;
use crate::state::TextEdit;
use crate::{Services, state::Tool};
use photocraft_engine::Session;

const T1: &str = "cat Cat CAT cats";

/// T1 in text-edit mode with the caret after the "C" of "Cat", and a type layer above it the search must not reach.
fn editing() -> (Box<PhotocraftApp>, u64, u64) {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    let t1 = app.run("type.create", json!({"text": T1, "x": 10, "y": 30})).unwrap()["layer"].as_u64().unwrap();
    let above = app.run("type.create", json!({"text": "cat", "x": 10, "y": 90})).unwrap()["layer"].as_u64().unwrap();
    app.run("layer.select", json!({"layer": t1})).unwrap();
    let document = Some(app.session.active().unwrap().doc.id.0);
    app.ui.tool = Tool::Type;
    app.ui.text_edit = Some(TextEdit { layer: t1, document, caret: 5, anchor: 5, session: "type-edit:1".into(), created: false, mask: false });
    (app, t1, above)
}

fn text(app: &PhotocraftApp, layer: u64) -> String {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(LayerId(layer)).unwrap().content else { panic!("expected a type layer") };
    text.text.clone()
}

fn selection(app: &PhotocraftApp) -> (usize, usize) {
    let edit = app.ui.text_edit.as_ref().expect("the layer stays in text-edit mode");
    (edit.anchor, edit.caret)
}

#[test]
fn find_next_goes_from_the_caret_in_the_edited_layer_and_keeps_the_edit() {
    let (mut app, t1, _) = editing();
    open(&mut app).unwrap();
    assert_eq!(inspect(&app).unwrap()["typeEditMode"], true);
    assert!(set_field(&mut app, "allLayers", json!(true)).is_err(), "Search All Layers is greyed");
    set_field(&mut app, "find", json!("cat")).unwrap();

    assert_eq!(command(&mut app, "find").unwrap()["found"]["text"], "CAT");
    assert_eq!(selection(&app), (8, 11));
    assert_eq!(inspect(&app).unwrap()["hasMatch"], true);
    assert_eq!(command(&mut app, "find").unwrap()["found"]["start"], 12, "the \"cat\" of \"cats\"");
    assert!(command(&mut app, "find").unwrap()["found"].is_null());
    // The last match stays selected in the same edit session.
    assert_eq!(selection(&app), (12, 15));
    assert_eq!(app.ui.text_edit.as_ref().unwrap().session, "type-edit:1");
    assert_eq!(app.session.active().unwrap().active_layer, Some(LayerId(t1)));

    command(&mut app, "done").unwrap();
    assert!(app.ui.text_edit.is_some(), "closing the window leaves the edit open");
}

#[test]
fn change_all_ignores_the_selection_and_the_commit_is_one_edit_type_layer_state() {
    let (mut app, t1, above) = editing();
    let before = app.session.active().unwrap().history.entries().len();
    app.ui.text_edit.as_mut().unwrap().anchor = 0;
    app.ui.text_edit.as_mut().unwrap().caret = 7;
    open(&mut app).unwrap();
    set_field(&mut app, "find", json!("cat")).unwrap();
    set_field(&mut app, "replace", json!("dog")).unwrap();
    assert_eq!(command(&mut app, "changeAll").unwrap()["count"], 4);
    assert_eq!(text(&app, t1), "dog dog dog dogs");
    assert_eq!(text(&app, above), "cat");
    assert!(app.ui.text_edit.is_some());

    command(&mut app, "done").unwrap();
    crate::type_tool::commit(&mut app);
    assert_eq!(app.session.active().unwrap().history.entries()[before..], ["Edit Type Layer"]);
}

#[test]
fn outside_text_edit_mode_the_search_still_covers_every_layer() {
    let (mut app, _, above) = editing();
    app.ui.text_edit = None;
    open(&mut app).unwrap();
    assert_eq!(inspect(&app).unwrap()["typeEditMode"], false);
    set_field(&mut app, "find", json!("cat")).unwrap();
    set_field(&mut app, "replace", json!("dog")).unwrap();
    assert_eq!(command(&mut app, "changeAll").unwrap()["count"], 5);
    assert_eq!(text(&app, above), "dog");
}
