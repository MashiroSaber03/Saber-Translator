use serde_json::json;

use super::LOREM_IPSUM;

#[test]
fn paste_lorem_replaces_a_character_range_and_undo_restores_text() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 300, "height": 120})).unwrap();
    let layer = session.execute("type.create", json!({"x": 20, "y": 70, "text": "é猫Ω"})).unwrap()["layer"].clone();
    let before = session.active().unwrap().history.past_len();

    // A reversed selection of one multi-byte character, as seen by the browser or desktop editor.
    let result = session.execute("type.pasteLoremIpsum", json!({"layer": layer, "at": 2, "end": 1, "coalesce": "existing-type-edit"})).unwrap();
    assert_eq!(result["caret"], 1 + LOREM_IPSUM.chars().count());
    assert_eq!(session.execute("type.info", json!({"layer": layer})).unwrap()["text"], format!("é{LOREM_IPSUM}Ω"));
    let history = &session.active().unwrap().history;
    assert_eq!(history.past_len(), before + 1);
    assert_eq!(history.undo_label(), Some("Edit Type Layer"));
    assert!(session.undo());
    assert_eq!(session.execute("type.info", json!({"layer": layer})).unwrap()["text"], "é猫Ω");

    session.execute("type.pasteLoremIpsum", json!({"layer": layer, "at": 1, "end": 1})).unwrap();
    assert_eq!(session.execute("type.info", json!({"layer": layer})).unwrap()["text"], format!("é{LOREM_IPSUM}猫Ω"));
}

#[test]
fn paste_lorem_replaces_a_new_layers_placeholder_in_its_creation_step() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 300, "height": 120})).unwrap();
    let before = session.active().unwrap().history.past_len();
    let layer =
        session.execute("type.create", json!({"x": 20, "y": 70, "text": "Lorem Ipsum", "coalesce": "new-type-layer"})).unwrap()["layer"].as_u64().unwrap();
    let result = session.execute("type.pasteLoremIpsum", json!({"layer": layer, "at": 0, "end": 11, "coalesce": "new-type-layer"})).unwrap();
    assert_eq!(result["caret"], LOREM_IPSUM.chars().count());
    assert_eq!(session.execute("type.info", json!({"layer": layer})).unwrap()["text"], LOREM_IPSUM);

    let state = session.active().unwrap();
    let id = photocraft_doc::LayerId(layer);
    assert_eq!(state.doc.layer(id).unwrap().name, crate::type_cmds::layer_name(LOREM_IPSUM));
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("New Type Layer"));
    assert!(session.undo());
    assert!(session.active().unwrap().doc.layer(id).is_none());
}

#[test]
fn paste_lorem_clamps_both_oversized_character_offsets() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 300, "height": 120})).unwrap();
    let layer = session.execute("type.create", json!({"x": 20, "y": 70, "text": "é猫Ω"})).unwrap()["layer"].as_u64().unwrap();
    let beyond_wasm32 = u64::from(u32::MAX) + 1;

    let result = session.execute("type.pasteLoremIpsum", json!({"layer": layer, "at": beyond_wasm32, "end": beyond_wasm32})).unwrap();

    assert_eq!(result["caret"], 3 + LOREM_IPSUM.chars().count());
    assert_eq!(session.execute("type.info", json!({"layer": layer})).unwrap()["text"], format!("é猫Ω{LOREM_IPSUM}"));
}
