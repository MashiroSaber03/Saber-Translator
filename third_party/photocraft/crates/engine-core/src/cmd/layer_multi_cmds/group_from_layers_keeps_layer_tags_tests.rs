//! Group from Layers with a colour tags the new group only; the layers moved into it keep their
//! own colour tags, also inside nested groups (#18279).

use super::*;

const GROUP_FROM_LAYERS: &str = "layer.new.groupFromLayers";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s
}

fn create(s: &mut Session, command: &str, name: &str) -> LayerId {
    LayerId(s.execute(command, json!({"name": name})).unwrap()["layer"].as_u64().unwrap())
}

fn create_with(s: &mut Session, p: Value) -> LayerId {
    LayerId(s.execute(GROUP_FROM_LAYERS, p).unwrap()["layer"].as_u64().unwrap())
}

fn tag(s: &mut Session, id: LayerId, color: &str) {
    s.execute("layer.setLabelColor", json!({"layer": id.0, "color": color})).unwrap();
}

/// The tag `document.inspect` reports for `id`, wherever it sits in the tree.
fn tag_of(s: &mut Session, id: LayerId) -> String {
    fn find(layers: &Value, id: LayerId) -> Option<&Value> {
        layers.as_array()?.iter().find_map(|l| if l["id"] == id.0 { Some(l) } else { find(&l["children"], id) })
    }
    let state = s.execute("document.inspect", json!({})).unwrap();
    find(&state["layers"], id).expect("layer is in the tree")["labelColor"].as_str().unwrap().to_string()
}

#[test]
fn the_colour_tags_the_new_group_and_the_moved_layers_keep_their_tags() {
    let mut s = session();
    let blue = create(&mut s, "layer.new.layer", "Blue");
    let red = create(&mut s, "layer.new.layer", "Red");
    tag(&mut s, blue, "green");
    s.execute("layer.select", json!({"layers": [blue.0, red.0]})).unwrap();
    let before = s.active().unwrap().history.past_len();
    let group = create_with(&mut s, json!({"color": "red"}));
    assert_eq!(tag_of(&mut s, group), "red");
    assert_eq!(tag_of(&mut s, blue), "green", "a tagged layer keeps its tag");
    assert_eq!(tag_of(&mut s, red), "none", "an untagged layer stays untagged");
    assert_eq!(s.active().unwrap().history.past_len(), before + 1, "one history step");

    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active().unwrap().doc.layer(group).is_none());
    assert_eq!((tag_of(&mut s, blue), tag_of(&mut s, red)), ("green".into(), "none".into()));
}

#[test]
fn layers_inside_a_moved_group_keep_their_tags() {
    let mut s = session();
    let inner = create(&mut s, "layer.new.layer", "In");
    let group3 = create(&mut s, "layer.new.group", "Group 3");
    s.execute("layer.moveTo", json!({"layer": inner.0, "target": group3.0, "position": "into"})).unwrap();
    let green = create(&mut s, "layer.new.layer", "Green");
    tag(&mut s, inner, "blue");
    s.execute("layer.select", json!({"layers": [group3.0, green.0]})).unwrap();
    let group = create_with(&mut s, json!({"color": "violet"}));
    assert_eq!(tag_of(&mut s, group), "violet");
    assert_eq!(tag_of(&mut s, inner), "blue");
    assert_eq!((tag_of(&mut s, group3), tag_of(&mut s, green)), ("none".into(), "none".into()));
    assert_eq!(s.active().unwrap().doc.layers.index().parent(inner), Some(group3), "the tree is as grouped");

    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.index().parent(group3), None);
    assert_eq!((tag_of(&mut s, inner), tag_of(&mut s, group3), tag_of(&mut s, green)), ("blue".into(), "none".into(), "none".into()));
}
