use photocraft_doc::LayerId;
use photocraft_engine::Session;
use photocraft_geom::Rect;
use serde_json::json;

fn skewed_document(layer_count: usize) -> (Session, Vec<LayerId>) {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 1000, "height": 700})).unwrap();
    let mut layers = Vec::new();
    for (name, rect, color) in
        [("A", Rect::new(100, 100, 300, 300), [1.0, 0.0, 0.0, 1.0]), ("B", Rect::new(500, 300, 800, 500), [0.0, 0.0, 1.0, 1.0])].into_iter().take(layer_count)
    {
        let made = s.execute("layer.new.layer", json!({"name": name})).unwrap();
        let id = LayerId(made["layer"].as_u64().unwrap());
        s.edit("Paint rectangle", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(rect, &color);
            Ok(())
        })
        .unwrap();
        layers.push(id);
    }
    s.execute("layer.select", json!({"layer": layers[0].0})).unwrap();
    for id in &layers[1..] {
        s.execute("layer.select", json!({"layer": id.0, "mode": "add"})).unwrap();
    }
    s.execute("edit.transform", json!({"rect": [100, 100, 800, 500], "quad": [[200, 100], [900, 100], [800, 500], [100, 500]], "interpolation": "nearest"}))
        .unwrap();
    (s, layers)
}

fn bounds(s: &Session, layers: &[LayerId]) -> Vec<Rect> {
    let doc = &s.active().unwrap().doc;
    layers.iter().map(|id| doc.layer(*id).unwrap().surface().unwrap().content_bounds()).collect()
}

#[test]
fn transform_again_adds_one_named_undo_step_for_single_and_multiple_layers() {
    for layer_count in [1, 2] {
        let (mut s, layers) = skewed_document(layer_count);
        let state = s.active().unwrap();
        let before = state.doc.clone();
        let previous_steps = state.history.past_len();
        assert_eq!(state.history.undo_label(), Some("Free Transform"));

        s.execute("edit.transform.again", json!({})).unwrap();
        let state = s.active().unwrap();
        assert_eq!(state.history.past_len(), previous_steps + 1);
        assert_eq!(state.history.undo_label(), Some("Transform Again"));
        assert_eq!(bounds(&s, &layers), [Rect::new(200, 100, 500, 300), Rect::new(500, 300, 900, 500)][..layer_count]);

        assert_eq!(s.execute("history.undo", json!({})).unwrap(), json!(true));
        let state = s.active().unwrap();
        assert_eq!(state.doc, before);
        assert_eq!(state.history.past_len(), previous_steps);
        assert_eq!(state.history.redo_label(), Some("Transform Again"));
    }
}

#[test]
fn recorded_transform_again_plays_the_concrete_transform_once() {
    let (mut s, layers) = skewed_document(2);
    s.execute("prefs.set", json!({"path": "actions.createSingleHistoryState", "value": false})).unwrap();
    s.execute("actions.record", json!({"name": "Repeat skew"})).unwrap();
    s.execute("edit.transform.again", json!({})).unwrap();
    s.execute("actions.stop", json!({})).unwrap();
    let repeated_bounds = bounds(&s, &layers);
    let recorded = s.execute("actions.get", json!({"action": "Repeat skew"})).unwrap();
    let [step] = recorded["steps"].as_array().unwrap().as_slice() else { panic!("expected a single recorded step: {recorded}") };
    assert_eq!(step[0], "edit.transform");

    assert_eq!(s.execute("history.undo", json!({})).unwrap(), json!(true));
    let before = s.active().unwrap().history.past_len();
    let played = s.execute("actions.play", json!({"action": "Repeat skew"})).unwrap();
    assert_eq!(played["ran"], 1, "{played}");
    assert!(played.get("failed").is_none(), "{played}");
    assert_eq!(bounds(&s, &layers), repeated_bounds);
    let state = s.active().unwrap();
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("Transform Again"));
}
