use super::*;

const GROUP_FROM_LAYERS: &str = "layer.new.groupFromLayers";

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

fn assert_group(s: &mut Session, group: LayerId, expanded: bool, children: &[LayerId]) {
    let state = s.execute("document.inspect", json!({})).unwrap();
    let inspected = inspect_layer(&state["layers"], group).expect("new group is in the layer tree");
    assert_eq!(inspected["expanded"], expanded);
    let ids: Vec<_> = inspected["children"].as_array().unwrap().iter().rev().map(|layer| LayerId(layer["id"].as_u64().unwrap())).collect();
    assert_eq!(ids, children);
}

#[test]
fn grouping_one_layer_or_group_starts_expanded_in_a_single_history_step() {
    for command in ["layer.new.layer", "layer.new.group"] {
        let mut s = session();
        let child = create(&mut s, command, "Child");
        let before = s.active().unwrap().history.past_len();
        let group = create(&mut s, GROUP_FROM_LAYERS, "Wrapper");
        assert_group(&mut s, group, true, &[child]);
        assert_eq!(s.active().unwrap().history.past_len(), before + 1);
        s.execute("edit.undo", json!({})).unwrap();
        let doc = &s.active().unwrap().doc;
        assert!(doc.layer(group).is_none());
        assert!(doc.layers.iter().any(|layer| layer.id == child));
    }
}

#[test]
fn grouping_one_nested_layer_starts_expanded_with_either_parent_lock_state() {
    for locked in [false, true] {
        let mut s = session();
        let child = create(&mut s, "layer.new.layer", "Child");
        let parent = create(&mut s, "layer.new.group", "Parent");
        s.execute("layer.moveTo", json!({"layer": child.0, "target": parent.0, "position": "into"})).unwrap();
        s.execute("layer.select", json!({"layer": parent.0})).unwrap();
        s.execute("layer.lockLayers", json!({"all": locked})).unwrap();
        s.execute("layer.select", json!({"layer": child.0})).unwrap();

        let group = create(&mut s, GROUP_FROM_LAYERS, "Inner");
        assert_group(&mut s, group, true, &[child]);
        let doc = &s.active().unwrap().doc;
        assert_eq!(doc.layers.index().parent(group), Some(parent));
        assert_eq!(doc.layer(parent).unwrap().locks.all, locked);
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(s.active().unwrap().doc.layers.index().parent(child), Some(parent));
    }
}

#[test]
fn a_multi_selection_starts_collapsed_and_an_explicit_target_starts_expanded() {
    let mut s = session();
    let a = create(&mut s, "layer.new.layer", "A");
    let b = create(&mut s, "layer.new.layer", "B");
    s.execute("layer.select", json!({"layers": [a.0, b.0]})).unwrap();
    let group = create(&mut s, GROUP_FROM_LAYERS, "Pair");
    assert_group(&mut s, group, false, &[a, b]);
    s.execute("edit.undo", json!({})).unwrap();

    s.execute("layer.select", json!({"layers": [a.0, b.0]})).unwrap();
    let reply = s.execute(GROUP_FROM_LAYERS, json!({"layer": a.0})).unwrap();
    let explicit = LayerId(reply["layer"].as_u64().unwrap());
    assert_group(&mut s, explicit, true, &[a]);

    s.execute("layer.select", json!({"layers": [explicit.0, a.0]})).unwrap();
    let wrapper = create(&mut s, GROUP_FROM_LAYERS, "Ancestor and Child");
    assert_group(&mut s, wrapper, false, &[explicit]);
}

#[test]
fn ordinary_group_layers_starts_open_for_one_layer() {
    let mut s = session();
    let child = create(&mut s, "layer.new.layer", "Child");
    let group = create(&mut s, "layer.groupLayers", "Wrapper");
    assert_group(&mut s, group, true, &[child]);
}

#[test]
fn one_selected_base_starts_expanded_with_its_clipped_layer() {
    let mut s = session();
    let base = create(&mut s, "layer.new.layer", "Base");
    let clipped = create(&mut s, "layer.new.layer", "Clipped");
    s.execute("layer.setProps", json!({"layer": clipped.0, "clipped": true})).unwrap();
    s.execute("layer.select", json!({"layer": base.0})).unwrap();

    let group = create(&mut s, GROUP_FROM_LAYERS, "Wrapper");
    assert_group(&mut s, group, true, &[base, clipped]);
    assert!(s.active().unwrap().doc.layer(clipped).unwrap().clipped);
}
