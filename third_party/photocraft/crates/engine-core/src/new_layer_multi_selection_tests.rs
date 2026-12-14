//! #19635: New Layer chooses the topmost selected row before ordinary placement.

use super::{CMD, FOOTER_ORIGIN};
use crate::Session;
use photocraft_doc::{Artboard, Layer, LayerContent, LayerId, PixelFormat, Rect};
use serde_json::{Value, json};

fn pixels(name: &str) -> Layer {
    Layer::raster(name, PixelFormat::RGBA8)
}

fn group(name: &str, children: Vec<Layer>, expanded: bool) -> Layer {
    let mut layer = Layer::group(name, children);
    let LayerContent::Group(g) = &mut layer.content else { panic!("the group fixture must hold a group") };
    g.expanded = expanded;
    layer
}

fn board(name: &str, children: Vec<Layer>, x: i32) -> Layer {
    let mut layer = group(name, children, true);
    let LayerContent::Group(g) = &mut layer.content else { panic!("the artboard fixture must hold a group") };
    g.artboard = Some(Artboard::new(Rect::new(x, 0, x + 16, 16)));
    layer
}

fn setup(layers: Vec<Layer>) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 16})).unwrap();
    s.edit("Fixture layers", |doc, active| {
        *active = layers.last().map(|l| l.id);
        doc.layers = layers.into();
        Ok(())
    })
    .unwrap();
    s
}

fn select(s: &mut Session, ids: &[LayerId]) {
    let layers: Vec<_> = ids.iter().map(|id| id.0).collect();
    s.execute("layer.select", json!({"layers": layers})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, ids.last().copied());
    assert_eq!(s.active().unwrap().selected_layers().len(), ids.len());
}

fn create(s: &mut Session, p: Value, path: &[usize]) -> LayerId {
    let before = s.active().unwrap().history.past_len();
    s.precheck(CMD, &p).unwrap();
    let id = LayerId(s.execute(CMD, p).unwrap()["layer"].as_u64().unwrap());
    let state = s.active().unwrap();
    assert_eq!(state.doc.path_of(id).as_deref(), Some(path));
    assert_eq!(state.active_layer, Some(id));
    assert_eq!(state.selected_layers(), &[id]);
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("New Layer"));
    id
}

#[test]
fn new_layer_uses_the_top_selected_root_in_either_selection_order_and_undo_restores_the_selection() {
    for upper_active in [false, true] {
        let lower = pixels("L2");
        let upper = pixels("L4");
        let (l2, l4) = (lower.id, upper.id);
        let mut s = setup(vec![pixels("L1"), lower, pixels("L3"), upper, pixels("Not selected")]);
        let ids = if upper_active { [l2, l4] } else { [l4, l2] };
        select(&mut s, &ids);
        let selection = s.active().unwrap().selection().to_vec();
        let id = create(&mut s, json!({}), &[4]);
        assert!(!s.active().unwrap().doc.layer(id).unwrap().clipped);
        assert!(s.undo());
        let state = s.active().unwrap();
        assert!(state.doc.layer(id).is_none());
        assert_eq!(state.selection(), selection.as_slice());
        assert_eq!(state.active_layer, ids.last().copied());
    }
}

#[test]
fn new_layer_follows_group_children_and_selected_headers_in_panel_order() {
    let child = pixels("G1");
    let child_id = child.id;
    let upper = pixels("G2");
    let root = pixels("L4");
    let root_id = root.id;
    let g = group("G", vec![child, upper], true);
    let group_id = g.id;
    let mut s = setup(vec![root, g, pixels("Unselected above G")]);

    select(&mut s, &[child_id, root_id]);
    create(&mut s, json!({"name": "From dialog", "opacity": 0.8}), &[1, 1]);
    assert!(s.undo());

    select(&mut s, &[group_id, child_id, root_id]);
    create(&mut s, json!({}), &[1, 2]);
    assert!(s.undo());

    s.execute("layer.setExpanded", json!({"layer": group_id.0, "expanded": false})).unwrap();
    select(&mut s, &[group_id, root_id]);
    create(&mut s, json!({}), &[2]);
}

#[test]
fn new_layer_uses_the_top_artboard_and_treats_a_selected_board_as_its_header() {
    let a1in = pixels("A1in");
    let a2in = pixels("A2in");
    let (lower_id, upper_id) = (a1in.id, a2in.id);
    let a2 = board("A2", vec![a2in, pixels("Above A2in")], 16);
    let a2_id = a2.id;
    let mut s = setup(vec![board("A1", vec![a1in], 0), a2]);

    select(&mut s, &[upper_id, lower_id]);
    let added = create(&mut s, json!({}), &[1, 1]);
    assert_eq!(s.active().unwrap().doc.artboard_of(added), Some(a2_id));
    assert!(s.undo());

    select(&mut s, &[a2_id, lower_id]);
    let added = create(&mut s, json!({}), &[1, 2]);
    assert_eq!(s.active().unwrap().doc.artboard_of(added), Some(a2_id));
}

#[test]
fn new_layer_respects_existing_clipping_groups_at_the_new_anchor() {
    let l1 = pixels("L1");
    let l3 = pixels("L3");
    let mut l4 = pixels("L4");
    l4.clipped = true;
    let l5 = pixels("L5");
    let (low, base, clipped, above) = (l1.id, l3.id, l4.id, l5.id);
    let mut s = setup(vec![l1, l3, l4, l5]);

    select(&mut s, &[base, low]);
    let id = create(&mut s, json!({}), &[2]);
    assert!(s.active().unwrap().doc.layer(id).unwrap().clipped);
    assert!(s.active().unwrap().doc.layer(clipped).unwrap().clipped);
    assert!(s.undo());

    select(&mut s, &[above, base]);
    let id = create(&mut s, json!({}), &[4]);
    assert!(!s.active().unwrap().doc.layer(id).unwrap().clipped);
    assert!(s.undo());

    select(&mut s, &[above, low]);
    let id = create(&mut s, json!({"clipToPrevious": true}), &[4]);
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.layers[3].id, above);
    assert!(doc.layer(id).unwrap().clipped);
}

#[path = "new_layer_separate_groups_tests.rs"]
mod separate_groups;

#[test]
fn separate_ordinary_groups_and_explicit_below_keep_the_active_anchor() {
    let a = pixels("A");
    let b = pixels("B");
    let (a_id, b_id) = (a.id, b.id);
    let high = pixels("Root above both groups");
    let high_id = high.id;
    let upper = group("Y", vec![b], true);
    let upper_id = upper.id;
    let mut s = setup(vec![group("X", vec![a], true), upper, high]);

    select(&mut s, &[b_id, a_id]);
    create(&mut s, json!({}), &[1, 1]);
    assert!(s.undo());

    // Selecting the upper group's header with its child keeps the prior fallback.
    select(&mut s, &[upper_id, b_id, a_id]);
    create(&mut s, json!({}), &[0, 1]);
    assert!(s.undo());

    select(&mut s, &[high_id, a_id]);
    create(&mut s, json!({"position": "below"}), &[0, 0]);
    assert!(s.undo());

    // #20886: Alt+click's dialog follows the topmost selected layer, as the menu does.
    select(&mut s, &[high_id, a_id]);
    create(&mut s, json!({(FOOTER_ORIGIN): true}), &[3]);
    assert!(s.undo());

    select(&mut s, &[a_id]);
    create(&mut s, json!({}), &[0, 1]);
}
