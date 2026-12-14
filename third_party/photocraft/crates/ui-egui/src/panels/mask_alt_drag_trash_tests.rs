//! #19602: a mask thumbnail Alt-dragged onto the Layers panel's Trash is deleted at once, with no prompt, as in
//! the reference application: the vector mask as `Delete Vector Mask`, the layer mask as `Delete Layer Mask` and
//! without applying it. A plain drag keeps the prompts.

use craft::layers::ui::tree::LayerPart;
use egui::Modifiers;
use egui::accesskit::Role;
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use serde_json::json;

use crate::dialogs::alerts;
use crate::layers_panel_nodes::{H, drag, harness, layer_id, thumb};
use crate::mask_trash_prompt::MaskTrash;

/// "Masked": a filled pixel layer whose layer mask hides its left half, with a vector mask.
fn masked() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 200, "height": 100})).unwrap();
    let layer = s.execute("layer.new.layer", json!({"name": "Masked"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({"layer": layer})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 100})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#000000", "target": "mask"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    let path = json!({"subpaths": [{"knots": [[20, 10], [120, 10], [120, 90], [20, 90]]}]});
    s.execute("layer.vectorMask.add", json!({"layer": layer, "path": path})).unwrap();
    s
}

fn layer(h: &H) -> photocraft_doc::Layer {
    h.state().session.active().unwrap().doc.layer(layer_id(h.state(), "Masked")).unwrap().clone()
}

fn steps(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

fn last_step(h: &H) -> Option<String> {
    h.state().session.active().unwrap().history.undo_label().map(str::to_string)
}

/// The Trash button, whatever it is named for the current target.
fn trash(h: &H) -> egui::Pos2 {
    ["Delete Vector Mask", "Delete Layer Mask", "Delete layer"]
        .into_iter()
        .find_map(|name| h.query_by_role_and_label(Role::Button, name).map(|n| n.rect().center()))
        .expect("the Trash button")
}

/// Drags the `part` thumbnail of "Masked" onto the Trash with `mods` held.
fn drop_on_trash(h: &mut H, part: LayerPart, mods: Modifiers) {
    let at = thumb(h, "Masked", part).center();
    let to = trash(h);
    drag(h, at, to, mods);
}

fn asked(h: &H) -> bool {
    alerts::prompt_tagged::<MaskTrash>(h.state()).is_some()
}

#[test]
fn alt_drag_deletes_the_vector_mask_without_asking() {
    let mut h = harness(masked());
    let n = steps(&h);
    drop_on_trash(&mut h, LayerPart::VectorMask, Modifiers::ALT);
    assert!(!asked(&h) && !h.state().dialog_open(), "no prompt");
    let l = layer(&h);
    assert!(l.vector_mask.is_none() && l.mask.is_some(), "only the vector mask goes");
    assert_eq!(steps(&h), n + 1, "in one step");
    assert_eq!(last_step(&h).as_deref(), Some("Delete Vector Mask"));
}

#[test]
fn alt_drag_deletes_the_layer_mask_without_applying_it() {
    let mut h = harness(masked());
    let (before, n) = (layer(&h).content, steps(&h));
    drop_on_trash(&mut h, LayerPart::LayerMask, Modifiers::ALT);
    assert!(!asked(&h) && !h.state().dialog_open(), "no prompt");
    let l = layer(&h);
    assert!(l.mask.is_none() && l.vector_mask.is_some(), "only the layer mask goes");
    assert_eq!(l.content, before, "the hidden pixels show again: deleted, not applied");
    assert_eq!(steps(&h), n + 1, "in one step");
    assert_eq!(last_step(&h).as_deref(), Some("Delete Layer Mask"));
}

#[test]
fn a_plain_drag_still_asks() {
    for part in [LayerPart::VectorMask, LayerPart::LayerMask] {
        let mut h = harness(masked());
        let n = steps(&h);
        drop_on_trash(&mut h, part, Modifiers::NONE);
        assert!(asked(&h), "{part:?}: the drop asks");
        let l = layer(&h);
        assert!(l.mask.is_some() && l.vector_mask.is_some(), "{part:?}: nothing changes before the answer");
        assert_eq!(steps(&h), n);
    }
}
