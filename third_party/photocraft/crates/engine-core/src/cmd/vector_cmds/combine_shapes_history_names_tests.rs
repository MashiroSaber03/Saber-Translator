//! #18451: with two or more shape layers selected, each Layer › Combine Shapes entry adds one History state named as
//! the entry. Unite Shapes at Overlap and Subtract Shapes at Overlap used the names these entries had before #11455.
//! With one shape layer the entries set the operation of its components, a step that keeps the name "Edit Shape".

use serde_json::{Value, json};

use crate::Session;

/// The four entries: the command id and the History name measured in the reference application.
const ENTRIES: [(&str, &str); 4] = [
    ("layer.combineShapes.unite", "Unite Shapes"),
    ("layer.combineShapes.subtractFrontShape", "Subtract Front Shape"),
    ("layer.combineShapes.intersectShapeAreas", "Unite Shapes at Overlap"),
    ("layer.combineShapes.excludeOverlappingShapes", "Subtract Shapes at Overlap"),
];

/// Two overlapping rectangle shape layers, both selected. Returns the upper one.
fn two_selected_shapes() -> (Session, u64) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
    let a = s.execute("shape.create", json!({"rect": [10, 10, 40, 40]})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("shape.create", json!({"rect": [30, 30, 40, 40]})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": a})).unwrap();
    s.execute("layer.select", json!({"layer": b, "mode": "add"})).unwrap();
    (s, b)
}

/// Runs `cmd` and returns how many History states it added and the name of the last one.
fn run(s: &mut Session, cmd: &str, params: Value) -> (usize, Option<String>) {
    let before = s.active().unwrap().history.past_len();
    s.execute(cmd, params).unwrap();
    let history = &s.active().unwrap().history;
    (history.past_len() - before, history.undo_label().map(str::to_string))
}

#[test]
fn merging_shape_layers_adds_one_state_named_as_the_entry() {
    for (cmd, name) in ENTRIES {
        let (mut s, _) = two_selected_shapes();
        assert_eq!(run(&mut s, cmd, json!({})), (1, Some(name.to_string())), "{cmd}");
        assert_eq!(crate::commands::find(cmd).unwrap().label, name, "{cmd}: the entry's own label");
    }
}

/// Outside the measurement: on one shape layer the entries set the operation of its components.
#[test]
fn one_shape_layer_keeps_edit_shape() {
    let edit = (1, Some("Edit Shape".to_string()));
    for (cmd, _) in ENTRIES {
        // Two selected shape layers, narrowed to one by `layer`.
        let (mut s, b) = two_selected_shapes();
        s.execute("shape.create", json!({"addTo": b, "rect": [50, 50, 10, 10]})).unwrap();
        assert_eq!(run(&mut s, cmd, json!({"layer": b})), edit, "{cmd} with a layer");
        // One selected shape layer.
        s.execute("layer.select", json!({"layer": b})).unwrap();
        assert_eq!(run(&mut s, cmd, json!({})), edit, "{cmd} with one layer selected");
    }
}
