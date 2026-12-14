//! Collapse All Groups as one history step. The Layers panel's Collapse All Groups
//! (`layer.setExpanded` with `all: true, expanded: false` and no layer) closes every group and
//! must leave exactly one undoable step named `Collapse All Groups`; one undo reopens the groups
//! that were open. Opening or closing one group, and the layer-addressed `all` form a modifier
//! click on a triangle sends, stay view changes with no step, as does an all-collapse over a
//! tree that is already closed.

use photocraft_doc::{LayerContent, LayerId};
use photocraft_engine::Session;
use serde_json::json;

fn expanded(s: &Session, id: LayerId) -> bool {
    matches!(&s.active().unwrap().doc.layer(id).unwrap().content, LayerContent::Group(g) if g.expanded)
}

/// Three groups nested three deep, every one open.
fn three_nested_open() -> (Session, LayerId, LayerId, LayerId) {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s.execute("layer.new.layer", json!({"name": "deep"})).unwrap();
    let inner = LayerId(s.execute("layer.groupLayers", json!({"name": "inner"})).unwrap()["layer"].as_u64().unwrap());
    let middle = LayerId(s.execute("layer.groupLayers", json!({"layer": inner.0, "name": "middle"})).unwrap()["layer"].as_u64().unwrap());
    let outer = LayerId(s.execute("layer.groupLayers", json!({"layer": middle.0, "name": "outer"})).unwrap()["layer"].as_u64().unwrap());
    // Group Layers creates collapsed groups; the tests start with every group open.
    s.execute("layer.setExpanded", json!({"all": true, "expanded": true})).unwrap();
    assert!(expanded(&s, inner) && expanded(&s, middle) && expanded(&s, outer), "setup: all three groups open");
    (s, inner, middle, outer)
}

fn collapse_all(s: &mut Session) {
    s.execute("layer.setExpanded", json!({"all": true, "expanded": false})).unwrap();
}

fn history_len(s: &Session) -> usize {
    s.active().unwrap().history.entries().len()
}

#[test]
fn collapse_all_groups_adds_exactly_one_named_history_step() {
    let (mut s, inner, middle, outer) = three_nested_open();
    let before = history_len(&s);
    collapse_all(&mut s);
    assert_eq!(history_len(&s), before + 1, "Collapse All Groups gains exactly one step");
    assert_eq!(s.active().unwrap().history.undo_label().unwrap(), "Collapse All Groups", "the step is named like the menu entry");
    assert!(!expanded(&s, inner) && !expanded(&s, middle) && !expanded(&s, outer), "every group, nested included, is closed");
}

#[test]
fn one_undo_reopens_every_group_that_was_open() {
    let (mut s, inner, middle, outer) = three_nested_open();
    let before = history_len(&s);
    collapse_all(&mut s);
    assert!(s.undo(), "the step is undoable");
    assert_eq!(history_len(&s), before, "undo leaves one step, the state before Collapse All Groups");
    assert!(expanded(&s, inner) && expanded(&s, middle) && expanded(&s, outer), "one undo restores all three expanded states");
}

#[test]
fn collapsing_one_group_by_id_still_adds_no_step() {
    let (mut s, inner, middle, outer) = three_nested_open();
    let before = history_len(&s);
    s.execute("layer.setExpanded", json!({"layer": inner.0, "expanded": false})).unwrap();
    assert_eq!(history_len(&s), before, "a single group's arrow toggle stays no step");
    assert!(!expanded(&s, inner) && expanded(&s, middle) && expanded(&s, outer), "only that group closed");
}

#[test]
fn a_modifier_click_collapse_all_on_one_row_adds_no_step() {
    // The panel's modifier-click on a disclosure triangle addresses that row with `all`.
    let (mut s, inner, middle, outer) = three_nested_open();
    let before = history_len(&s);
    s.execute("layer.setExpanded", json!({"layer": outer.0, "expanded": false, "all": true})).unwrap();
    assert_eq!(history_len(&s), before, "the row-addressed all form stays a view change");
    assert!(!expanded(&s, inner) && !expanded(&s, middle) && !expanded(&s, outer), "it still closes every group");
}

#[test]
fn expanding_all_groups_adds_no_step() {
    let (mut s, _, _, _) = three_nested_open();
    collapse_all(&mut s);
    let before = history_len(&s);
    s.execute("layer.setExpanded", json!({"all": true, "expanded": true})).unwrap();
    assert_eq!(history_len(&s), before, "Expand All keeps today's no-step view change (not measured)");
}

#[test]
fn collapse_all_on_an_already_collapsed_tree_adds_no_step() {
    let (mut s, inner, middle, outer) = three_nested_open();
    collapse_all(&mut s);
    let before = history_len(&s);
    let back = s.execute("layer.setExpanded", json!({"all": true, "expanded": false})).unwrap();
    assert_eq!(history_len(&s), before, "nothing to close: no empty journal entry, as today");
    assert_eq!(back["groups"], 3, "the reply keeps today's count of the groups it touched");
    assert!(!expanded(&s, inner) && !expanded(&s, middle) && !expanded(&s, outer), "the tree stays closed");
}
