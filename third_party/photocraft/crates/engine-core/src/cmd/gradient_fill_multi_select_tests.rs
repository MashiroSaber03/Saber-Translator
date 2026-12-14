//! #17516: with several layers selected, the Gradient fill layer a Gradient mode drag makes
//! (`gradient.fill.create`) goes directly above the topmost selected layer, whichever of them is
//! active, and becomes the only selected and active layer. One selected layer keeps the
//! placement above the active layer.

use serde_json::{Value, json};

use super::CREATE;
use crate::Session;
use photocraft_doc::LayerId;

fn id(v: Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

fn session(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600, "depth": depth, "background": "white"})).unwrap();
    s
}

/// Root layer names, bottom to top.
fn order(s: &Session) -> Vec<String> {
    s.active().unwrap().doc.layers.iter().map(|l| l.name.clone()).collect()
}

fn drag(s: &mut Session) -> LayerId {
    id(s.execute(CREATE, json!({"from": [100, 100], "to": [700, 500]})).unwrap())
}

/// Selects `upper`, then adds `lower`, so the lower one is active.
fn select_two_lower_active(s: &mut Session, upper: LayerId, lower: LayerId) {
    s.execute("layer.select", json!({"layer": upper.0})).unwrap();
    s.execute("layer.select", json!({"layer": lower.0, "mode": "add"})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.active_layer, Some(lower), "the lower layer is active");
    assert_eq!(st.selected_layers(), &[lower, upper], "both layers are selected");
}

fn assert_only_selected(s: &Session, layer: LayerId) {
    let st = s.active().unwrap();
    assert_eq!(st.active_layer, Some(layer), "the new fill layer is active");
    assert_eq!(st.selected_layers(), &[layer], "the new fill layer is the only selected layer");
}

/// Measured: a lower layer with Lock Image Pixels (active) and a type layer above it.
#[test]
fn a_locked_layer_and_a_type_layer_put_the_fill_above_the_type_layer() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = id(s.execute("layer.new.layer", json!({"name": "Lower"})).unwrap());
        s.execute("layer.lockLayers", json!({"pixels": true})).unwrap();
        let text = id(s.execute("type.create", json!({"x": 40, "y": 80, "text": "Hi", "size": 40, "name": "Type"})).unwrap());
        s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
        select_two_lower_active(&mut s, text, lower);

        let fill = drag(&mut s);
        assert_eq!(order(&s), ["Background", "Lower", "Type", "Gradient Fill 1", "Top"], "{depth}-bit");
        assert_only_selected(&s, fill);
    }
}

/// Measured: an empty layer and an empty layer with Lock Transparent Pixels, the lower active.
/// Neither empty layer is converted: the drag adds a new layer.
#[test]
fn two_empty_layers_put_the_fill_above_the_upper_one_and_keep_both() {
    let mut s = session(8);
    let lower = id(s.execute("layer.new.layer", json!({"name": "Lower"})).unwrap());
    let upper = id(s.execute("layer.new.layer", json!({"name": "Upper"})).unwrap());
    s.execute("layer.lockLayers", json!({"transparency": true})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    select_two_lower_active(&mut s, upper, lower);

    let fill = drag(&mut s);
    assert_eq!(order(&s), ["Background", "Lower", "Upper", "Gradient Fill 1", "Top"]);
    assert_only_selected(&s, fill);
    let doc = &s.active().unwrap().doc;
    for l in [lower, upper] {
        assert!(matches!(doc.layer(l).map(|l| &l.content), Some(photocraft_doc::LayerContent::Raster(_))), "{l:?} stays a pixel layer");
    }

    // One undo takes the fill layer away and leaves the stack as it was.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(order(&s), ["Background", "Lower", "Upper", "Top"]);
}

/// The upper of the two selected layers active: the same slot.
#[test]
fn the_upper_layer_active_gives_the_same_slot() {
    let mut s = session(8);
    let lower = id(s.execute("layer.new.layer", json!({"name": "Lower"})).unwrap());
    s.execute("layer.new.layer", json!({"name": "Middle"})).unwrap();
    let upper = id(s.execute("layer.new.layer", json!({"name": "Upper"})).unwrap());
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.execute("layer.select", json!({"layer": lower.0})).unwrap();
    s.execute("layer.select", json!({"layer": upper.0, "mode": "add"})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(upper));

    let fill = drag(&mut s);
    assert_eq!(order(&s), ["Background", "Lower", "Middle", "Upper", "Gradient Fill 1", "Top"]);
    assert_only_selected(&s, fill);
}

/// One selected layer keeps today's placement: directly above the active layer.
#[test]
fn one_selected_layer_keeps_the_fill_above_the_active_layer() {
    let mut s = session(8);
    let lower = id(s.execute("layer.new.layer", json!({"name": "Lower"})).unwrap());
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.execute("layer.select", json!({"layer": lower.0})).unwrap();

    let fill = drag(&mut s);
    assert_eq!(order(&s), ["Background", "Lower", "Gradient Fill 1", "Top"]);
    assert_only_selected(&s, fill);
}

/// Not measured: selected layers in different groups keep today's placement above the active layer.
#[test]
fn selected_layers_in_a_group_and_at_the_root_keep_the_fill_above_the_active_layer() {
    let mut s = session(8);
    let lower = id(s.execute("layer.new.layer", json!({"name": "Lower"})).unwrap());
    s.execute("layer.new.group", json!({"name": "Group"})).unwrap();
    let inner = id(s.execute("layer.new.layer", json!({"name": "Inner"})).unwrap());
    s.execute("layer.select", json!({"layer": inner.0})).unwrap();
    s.execute("layer.select", json!({"layer": lower.0, "mode": "add"})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(lower));

    drag(&mut s);
    assert_eq!(order(&s), ["Background", "Lower", "Gradient Fill 1", "Group"]);
}

/// A selection that includes a Lock All layer keeps the placement above the active layer: the fill
/// does not go above the locked layer, even when that one is the topmost selected.
#[test]
fn a_selection_with_a_lock_all_layer_keeps_the_fill_above_the_active_layer() {
    let mut s = session(8);
    let lower = id(s.execute("layer.new.layer", json!({"name": "Lower"})).unwrap());
    let upper = id(s.execute("layer.new.layer", json!({"name": "Upper"})).unwrap());
    s.execute("layer.lockLayers", json!({"all": true})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    select_two_lower_active(&mut s, upper, lower);
    assert!(s.active().and_then(super::create_anchor).is_none(), "no anchor on a Lock All layer");

    let fill = drag(&mut s);
    assert_eq!(order(&s), ["Background", "Lower", "Gradient Fill 1", "Upper", "Top"]);
    assert_only_selected(&s, fill);
}
