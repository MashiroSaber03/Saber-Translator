//! Layer selection actions routed through the panel while a text edit is open.

use super::{app, click_into, ended, history, select_rows, text_of};
use crate::PhotocraftApp;
use photocraft_doc::{LayerContent, LayerId, TextLayer};
use serde_json::json;

fn text_layer(app: &PhotocraftApp, id: LayerId) -> &TextLayer {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(id).unwrap().content else { panic!("expected a type layer") };
    text
}

fn prepared_edit() -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let (mut app, text) = app();
    let other = LayerId(app.run("layer.new.layer", json!({"name": "Pixels"})).unwrap()["layer"].as_u64().unwrap());
    app.run("layer.select", json!({"layer": text.0})).unwrap();
    let state = app.session.active_mut().unwrap();
    state.saved_revision = state.revision;
    click_into(&mut app, text);
    (app, text, other)
}

#[test]
fn selecting_one_other_row_commits_unchanged_text_and_marks_the_document_dirty() {
    let (mut app, text, other) = prepared_edit();
    let original = text_layer(&app, text).clone();
    let before = history(&app);
    let undo_before = app.session.active().unwrap().history.undo_label().map(str::to_owned);
    assert!(!app.session.active().unwrap().is_dirty());

    select_rows(&mut app, &[other]);
    ended(&app, text, &before, "single Layers row");
    let state = app.session.active().unwrap();
    assert_eq!(state.active_layer, Some(other));
    assert!(state.is_dirty());
    assert_eq!(text_layer(&app, text), &original);

    assert!(app.session.undo());
    let state = app.session.active().unwrap();
    assert_eq!(state.history.undo_label(), undo_before.as_deref());
    assert_eq!(text_layer(&app, text), &original);
}

#[test]
fn selecting_one_other_row_after_typing_leaves_only_the_typing_state() {
    let (mut app, text, other) = prepared_edit();
    let before = history(&app);
    super::super::host::type_text(&mut app, "New text");
    let typing = history(&app);
    assert_eq!(typing.len(), before.len() + 1);
    assert_eq!(text_of(&app, text), "New text");

    select_rows(&mut app, &[other]);
    assert!(app.ui.text_edit.is_none());
    assert_eq!(app.session.active().unwrap().active_layer, Some(other));
    assert_eq!(history(&app), typing);
    assert_eq!(text_of(&app, text), "New text");
}
