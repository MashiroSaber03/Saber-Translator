use photocraft_doc::{LayerContent, LayerId, VectorMask};
use serde_json::json;

use crate::Session;
use crate::actions_cmds::ActionsExt;

const MOVE: &str = "layer.vectorMask.moveTo";

fn setup() -> (Session, LayerId, LayerId) {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 64, "height": 48, "background": "white"})).unwrap();
    let source = session.execute("layer.new.layer", json!({"name": "Source"})).unwrap();
    let source = LayerId(source["layer"].as_u64().unwrap());
    session
        .execute("layer.vectorMask.add", json!({"layer": source.0, "path": {"subpaths": [{"closed": true, "knots": [[1, 1], [23, 1], [23, 17], [1, 17]]}]}}))
        .unwrap();
    session.execute("layer.vectorMask.edit", json!({"layer": source.0, "linked": false, "density": 80, "feather": 2})).unwrap();
    let destination = session.execute("layer.new.layer", json!({"name": "Target"})).unwrap();
    let destination = LayerId(destination["layer"].as_u64().unwrap());
    (session, source, destination)
}

fn mask(session: &Session, layer: LayerId) -> Option<VectorMask> {
    session.active().unwrap().doc.layer(layer).unwrap().vector_mask.clone()
}

#[test]
fn vector_mask_move_and_copy_preserve_the_mask_active_layer_and_undo() {
    for copy in [false, true] {
        let (mut session, source, target) = setup();
        let before = session.active().unwrap();
        let (active, steps, mask_before) = (before.active_layer, before.history.past_len(), mask(&session, source));
        session.execute(MOVE, json!({"layer": source.0, "to": "Target", "copy": copy})).unwrap();
        let after = session.active().unwrap();
        assert_eq!(after.active_layer, active);
        assert_eq!(after.history.past_len(), steps + 1);
        assert_eq!(after.history.undo_label(), Some("Add Vector Mask"));
        assert_eq!(mask(&session, target), mask_before);
        assert_eq!(mask(&session, source), if copy { mask_before.clone() } else { None });
        assert!(session.undo());
        assert_eq!(mask(&session, source), mask_before);
        assert_eq!(mask(&session, target), None);
        assert_eq!(session.active().unwrap().active_layer, active);
    }
}

#[test]
fn an_unconfirmed_or_invalid_vector_mask_drop_refuses_without_history() {
    let (mut session, source, target) = setup();
    session.execute("layer.vectorMask.hideAll", json!({"layer": target.0})).unwrap();
    let group = session.execute("layer.new.group", json!({"name": "Group"})).unwrap()["layer"].as_u64().unwrap();
    let before = session.active().unwrap();
    let steps = before.history.past_len();
    let background = before.doc.layers.iter().find(|layer| before.doc.is_background(layer.id)).unwrap().id;
    for (layer, to, replace) in [(source.0, target.0, false), (source.0, group, true), (source.0, background.0, true), (source.0, source.0, true)] {
        assert!(session.execute(MOVE, json!({"layer": layer, "to": to, "replace": replace})).is_err());
    }
    assert!(session.execute(MOVE, json!({"layer": target.0, "to": source.0, "replace": "yes"})).is_err());
    assert_eq!(session.active().unwrap().history.past_len(), steps);
    let (source_before, target_before) = (mask(&session, source), mask(&session, target));
    assert_ne!(source_before, target_before);
    session.execute(MOVE, json!({"layer": source.0, "to": target.0, "replace": true})).unwrap();
    assert_eq!(mask(&session, target), source_before);
    assert!(session.undo());
    assert_eq!((mask(&session, source), mask(&session, target)), (source_before, target_before));
}

#[test]
fn replacing_a_shape_path_refreshes_its_cache_and_one_undo_restores_both_layers() {
    let (mut session, source, _) = setup();
    let target = session.execute("shape.create", json!({"kind": "rect", "rect": [31, 20, 20, 15], "fill": "#db0000"})).unwrap();
    let target = LayerId(target["layer"].as_u64().unwrap());
    let original = mask(&session, source).unwrap();
    let content = |s: &Session| s.active().unwrap().doc.layer(target).unwrap().content.clone();
    let LayerContent::Shape(before) = content(&session) else { panic!("target must be a shape") };
    assert!(session.execute(MOVE, json!({"layer": source.0, "to": target.0})).is_err());
    session.execute(MOVE, json!({"layer": source.0, "to": target.0, "replace": true})).unwrap();
    let LayerContent::Shape(after) = content(&session) else { panic!("drop must preserve the shape") };
    assert_eq!(after.path, original.path);
    assert_eq!(after.fill, before.fill);
    assert_eq!(after.stroke, before.stroke);
    assert!(after.live.is_none(), "old live geometry cannot regenerate the replaced path");
    assert_ne!(after.cache, before.cache);
    assert_eq!(mask(&session, source), None);
    assert!(session.undo());
    assert_eq!(content(&session), LayerContent::Shape(before));
    assert_eq!(mask(&session, source), Some(original));
}

#[test]
fn vector_mask_drop_on_type_keeps_the_text_and_records_both_layer_names() {
    let (mut session, source, _) = setup();
    let target = session.execute("type.create", json!({"name": "Letter", "x": 6, "y": 20, "text": "T", "size": 12})).unwrap();
    let target = LayerId(target["layer"].as_u64().unwrap());
    let before = session.active().unwrap().doc.layer(target).unwrap().content.clone();
    assert!(matches!(before, LayerContent::Text(_)));
    session.execute("layer.select", json!({"layer": source.0})).unwrap();
    session.execute("actions.record", json!({"name": "Vector mask to Letter"})).unwrap();
    session.execute(MOVE, json!({"layer": source.0, "to": target.0})).unwrap();
    session.execute("actions.stop", json!({})).unwrap();
    assert_eq!(session.actions().list.actions()[0].steps[0].params, json!({"layer": "Source", "to": "Letter"}));
    let active = session.active().unwrap();
    assert_eq!(active.active_layer, Some(source));
    assert_eq!(active.doc.layer(target).unwrap().content, before);
    assert!(mask(&session, target).is_some());
    assert_eq!(mask(&session, source), None);
}
