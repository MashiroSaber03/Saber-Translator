//! #17366: the default "Layer N" for `layer.new.layer` without a name counts up from the highest
//! layer named exactly "Layer <number>", instead of taking the first free number. The New Layer
//! dialog proposes the same name from the same helper; its test in
//! `crates/ui-egui/src/dialogs/new_layer_ui.rs` pins that the prefilled name equals the name the
//! command gives, by behaviour rather than by naming one function twice.
//!
//! Not measured in the issue: whether numbered layers inside groups count. They keep today's
//! suggestion: the counter reads top-level names only, the reading the merged Layer from
//! Background rule chose for its own search (#14821), pinned by
//! `a_numbered_layer_inside_a_group_does_not_count`.
//! Layer from Background keeps its own measured lowest-free rule (#14821), pinned below.

use photocraft_doc::LayerId;
use serde_json::json;

use crate::Session;

fn doc(s: &Session) -> &photocraft_doc::Document {
    &s.active().unwrap().doc
}

/// A document with the white Background `file.new` makes and top-level layers named `others` above
/// it, then `layer.new.layer` without a name: the name the made layer ends with.
fn default_name(others: &[&str]) -> String {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    for n in others {
        s.execute("layer.new.layer", json!({ "name": n })).unwrap();
    }
    s.execute("layer.new.layer", json!({})).unwrap();
    doc(&s).layers.last().unwrap().name.clone()
}

#[test]
fn the_default_counts_up_from_the_highest_layer_n() {
    // The issue's measured cases plus a gap: the highest name decides, not the first free number.
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["Red"], "Layer 1"),
        (vec!["Layer 1", "Layer 2"], "Layer 3"),
        (vec!["Layer 7"], "Layer 8"),
        (vec!["Layer 1", "Layer 7"], "Layer 8"),
        (vec!["Layer 2", "Layer 5"], "Layer 6"),
    ];
    for (others, want) in cases {
        assert_eq!(default_name(&others), want, "other layers: {others:?}");
    }
}

/// Measured in the issue: after deleting Layer 2 and renaming Layer 1 to Layer 7, the next layer
/// takes Layer 8, not Layer 1 or Layer 2.
#[test]
fn deleting_and_renaming_moves_the_counter_up() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    s.execute("layer.new.layer", json!({ "name": "Layer 1" })).unwrap();
    let second = LayerId(s.execute("layer.new.layer", json!({ "name": "Layer 2" })).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.delete", json!({ "layer": second.0 })).unwrap();
    let first = doc(&s).layers.iter().find(|l| l.name == "Layer 1").unwrap().id;
    s.execute("layer.setProps", json!({ "layer": first.0, "name": "Layer 7" })).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    assert_eq!(doc(&s).layers.last().unwrap().name, "Layer 8");
}

#[test]
fn names_that_are_not_exactly_layer_number_do_not_count() {
    // "Layer 3 copy", "layer 4" and "Layer x" hold no number the counter may follow, so the
    // document has no numbered layer and the default starts at Layer 1.
    let others = vec!["Layer 3 copy", "layer 4", "Layer x", "Red"];
    assert_eq!(default_name(&others), "Layer 1", "only exact \"Layer <number>\" names count");
}

/// Not measured in #17366: numbered layers inside groups. They keep today's suggestion, taking the
/// top-level reading the sibling Layer from Background rule chose (#14821): a group holding
/// "Layer 7" leaves the default at "Layer 1", where today's first-free rule lands as well.
#[test]
fn a_numbered_layer_inside_a_group_does_not_count() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    s.execute("layer.new.group", json!({ "name": "G" })).unwrap();
    // A fresh group is open, so this layer lands inside it (see layer_place_tests).
    let nested = LayerId(s.execute("layer.new.layer", json!({ "name": "Layer 7" })).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).path_of(nested).map(|p| p.len()), Some(2), "Layer 7 sits inside the group");
    let made = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).layer(made).unwrap().name, "Layer 1", "the nested Layer 7 does not lift the suggestion");
}

/// #14821 measured Layer from Background as its own lowest-free rule, counting from 0. The shared
/// counter must not change what that command names the converted Background.
#[test]
fn layer_from_background_keeps_the_lowest_free_name() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    let bg = doc(&s).layers[0].id;
    s.execute("layer.new.layer", json!({ "name": "Layer 7" })).unwrap();
    s.execute("layer.new.layerFromBackground", json!({})).unwrap();
    assert_eq!(doc(&s).layer(bg).unwrap().name, "Layer 0", "the highest Layer N does not move this command's counter");
}
