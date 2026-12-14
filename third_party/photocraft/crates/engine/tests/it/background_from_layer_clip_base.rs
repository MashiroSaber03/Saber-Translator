//! Background from Layer keeps a single clipped layer on its original base (#17307).

use photocraft_doc::LayerId;
use photocraft_engine::Session;
use serde_json::json;

const CONVERT: &str = "layer.new.backgroundFromLayer";

fn active(session: &Session) -> LayerId {
    session.active().unwrap().active_layer.unwrap()
}

fn order(session: &Session) -> Vec<LayerId> {
    session.active().unwrap().doc.layers.iter().map(|layer| layer.id).collect()
}

fn stack() -> (Session, [LayerId; 7]) {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 200, "height": 150, "background": "transparent"})).unwrap();
    let base = active(&session);
    session.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 150})).unwrap();
    session.execute("edit.fill", json!({"color": "#808080"})).unwrap();
    session.execute("select.deselect", json!({})).unwrap();
    session.execute("layer.new.layer", json!({"name": "SO"})).unwrap();
    session.execute("select.rect", json!({"x": 20, "y": 20, "width": 40, "height": 40})).unwrap();
    session.execute("edit.fill", json!({"color": "#c81e1e"})).unwrap();
    session.execute("select.deselect", json!({})).unwrap();
    session.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let smart = active(&session);
    session.execute("layer.new.layer", json!({"name": "Clipped"})).unwrap();
    let clipped = active(&session);
    session.execute("edit.fill", json!({"color": "#1e1ec8"})).unwrap();
    session.execute("layer.setProps", json!({"layer": clipped.0, "clipped": true})).unwrap();
    session.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    let adjustment = active(&session);
    session.execute("layer.newFillLayer.solidColor", json!({"color": "#4080c0"})).unwrap();
    let fill = active(&session);
    session.execute("layer.setProps", json!({"layer": fill.0, "opacity": 0.5})).unwrap();
    let shape = session.execute("shape.create", json!({"kind": "rect", "rect": [80, 60, 100, 80], "fill": "#308020"})).unwrap();
    let shape = LayerId(shape["layer"].as_u64().unwrap());
    session.execute("layer.select", json!({"layer": shape.0})).unwrap();
    session.execute("layer.new.layer", json!({"name": "Off"})).unwrap();
    let off = active(&session);
    let ids = [base, smart, clipped, adjustment, fill, shape, off];
    assert_eq!(order(&session), ids);
    (session, ids)
}

#[test]
fn converting_a_clipping_base_moves_its_clip_and_one_undo_restores_the_tree() {
    let (mut session, [base, smart, clip, adjustment, fill, shape, off]) = stack();
    session.execute("layer.select", json!({"layer": smart.0})).unwrap();
    let before = session.active().unwrap().history.past_len();
    session.execute(CONVERT, json!({})).unwrap();
    assert_eq!(order(&session), [smart, clip, base, adjustment, fill, shape, off]);
    let doc = &session.active().unwrap().doc;
    assert!(doc.is_background(smart));
    assert!(doc.layer(clip).unwrap().clipped);
    assert_eq!(active(&session), smart);
    assert_eq!(session.active().unwrap().history.past_len(), before + 1);
    session.execute("history.undo", json!({})).unwrap();
    assert_eq!(order(&session), [base, smart, clip, adjustment, fill, shape, off]);
    let doc = &session.active().unwrap().doc;
    assert!(doc.background().is_none());
    assert!(doc.layer(clip).unwrap().clipped);
}

#[test]
fn converting_an_unclipped_layer_or_the_clip_itself_keeps_other_layers_in_order() {
    for convert_clip in [false, true] {
        let (mut session, [base, smart, clip, adjustment, fill, shape, off]) = stack();
        let target = if convert_clip { clip } else { fill };
        session.execute(CONVERT, json!({"layer": target.0})).unwrap();
        let expected = if convert_clip { [clip, base, smart, adjustment, fill, shape, off] } else { [fill, base, smart, clip, adjustment, shape, off] };
        assert_eq!(order(&session), expected);
        let doc = &session.active().unwrap().doc;
        assert!(doc.is_background(target));
        assert_eq!(doc.layer(clip).unwrap().clipped, !convert_clip);
    }
}
