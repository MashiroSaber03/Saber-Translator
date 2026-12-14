use serde_json::json;

#[test]
fn a_layer_mask_cannot_move_or_copy_to_the_background() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 32, "height": 32, "background": "white"})).unwrap();
    let background = session.active().unwrap().doc.background().expect("an opaque Background").id;
    let source = session.execute("layer.new.layer", json!({"name": "Masked"})).unwrap()["layer"].as_u64().unwrap();
    session.execute("select.rect", json!({"x": 4, "y": 4, "width": 10, "height": 10})).unwrap();
    session.execute("layer.layerMask.revealSelection", json!({"layer": source})).unwrap();
    let state = session.active().unwrap();
    let doc = state.doc.clone();
    let history = state.history.entries();
    assert!(doc.is_background(background));
    assert!(doc.layer(photocraft_doc::LayerId(source)).unwrap().mask.is_some());

    for (copy, replace) in [(false, false), (true, false), (false, true), (true, true)] {
        let error =
            session.execute("layer.layerMask.moveTo", json!({"layer": source, "to": background.0, "copy": copy, "replace": replace})).unwrap_err().to_string();
        assert!(error.contains("Background"), "copy {copy}, replace {replace}: {error}");
        let state = session.active().unwrap();
        assert!(state.doc == doc, "the Background and the source mask are unchanged");
        assert_eq!(state.history.entries(), history, "a refused drop adds no history");
    }
}
