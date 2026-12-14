//! Group Layers (Ctrl+G) opens the group it makes when it holds exactly one layer or group, as the
//! reference application does, and keeps a multi-selection's group closed (#18492).

use photocraft_doc::LayerId;
use serde_json::{Value, json};

use crate::Session;

const GROUP_LAYERS: &str = "layer.groupLayers";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s
}

fn create(s: &mut Session, command: &str, name: &str) -> LayerId {
    let reply = s.execute(command, json!({"name": name})).unwrap();
    LayerId(reply["layer"].as_u64().unwrap())
}

fn inspect_layer(layers: &Value, id: LayerId) -> Option<&Value> {
    layers.as_array()?.iter().find_map(|layer| if layer["id"] == id.0 { Some(layer) } else { inspect_layer(&layer["children"], id) })
}

fn expanded(s: &mut Session, id: LayerId) -> bool {
    let state = s.execute("document.inspect", json!({})).unwrap();
    inspect_layer(&state["layers"], id).expect("layer is in the tree")["expanded"].as_bool().unwrap_or(false)
}

fn assert_group(s: &mut Session, group: LayerId, open: bool, children: &[LayerId]) {
    let state = s.execute("document.inspect", json!({})).unwrap();
    let inspected = inspect_layer(&state["layers"], group).expect("new group is in the layer tree");
    assert_eq!(inspected["expanded"], open);
    let ids: Vec<_> = inspected["children"].as_array().unwrap().iter().rev().map(|layer| LayerId(layer["id"].as_u64().unwrap())).collect();
    assert_eq!(ids, children);
}

#[test]
fn grouping_one_layer_starts_open_in_a_single_history_step() {
    let mut s = session();
    let child = create(&mut s, "layer.new.layer", "Child");
    let before = s.active().unwrap().history.past_len();
    let group = create(&mut s, GROUP_LAYERS, "Group 1");
    assert_group(&mut s, group, true, &[child]);
    assert_eq!(s.active().unwrap().history.past_len(), before + 1);

    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active().unwrap().doc.layer(group).is_none());
    s.execute("edit.redo", json!({})).unwrap();
    assert_group(&mut s, group, true, &[child]);
}

#[test]
fn grouping_one_closed_group_starts_open_and_keeps_it_closed() {
    let mut s = session();
    let child = create(&mut s, "layer.new.layer", "Child");
    let inner = create(&mut s, "layer.new.group", "Inner");
    s.execute("layer.moveTo", json!({"layer": child.0, "target": inner.0, "position": "into"})).unwrap();
    s.execute("layer.setExpanded", json!({"layer": inner.0, "expanded": false})).unwrap();
    s.execute("layer.select", json!({"layer": inner.0})).unwrap();

    let outer = create(&mut s, GROUP_LAYERS, "Outer");
    assert_group(&mut s, outer, true, &[inner]);
    assert!(!expanded(&mut s, inner));
}

#[test]
fn grouping_one_layer_inside_an_open_group_starts_open() {
    let mut s = session();
    let child = create(&mut s, "layer.new.layer", "Child");
    let parent = create(&mut s, "layer.new.group", "Parent");
    s.execute("layer.moveTo", json!({"layer": child.0, "target": parent.0, "position": "into"})).unwrap();
    s.execute("layer.setExpanded", json!({"layer": parent.0, "expanded": true})).unwrap();
    s.execute("layer.select", json!({"layer": child.0})).unwrap();

    let group = create(&mut s, GROUP_LAYERS, "Inner");
    assert_group(&mut s, group, true, &[child]);
    assert_eq!(s.active().unwrap().doc.layers.index().parent(group), Some(parent));
}

#[test]
fn a_multi_selection_still_starts_collapsed() {
    let mut s = session();
    let a = create(&mut s, "layer.new.layer", "A");
    let b = create(&mut s, "layer.new.layer", "B");
    s.execute("layer.select", json!({"layers": [a.0, b.0]})).unwrap();

    let group = create(&mut s, GROUP_LAYERS, "Group 2");
    assert_group(&mut s, group, false, &[a, b]);
}
