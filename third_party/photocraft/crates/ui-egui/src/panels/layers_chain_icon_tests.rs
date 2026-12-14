//! #16788: an unlinked mask's chain slot in the real Layers panel is empty while the pointer is elsewhere, shows the
//! chain while hovered, and a click there links the mask again; a linked mask shows the chain at rest.

use egui::{Event, Modifiers, Pos2, Rect, Shape};
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, click, harness, layer_id, name_point};

/// "Masked": a filled pixel layer with a layer mask and a vector mask, both unlinked.
fn unlinked() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 200, "height": 100})).unwrap();
    let layer = s.execute("layer.new.layer", json!({"name": "Masked"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({"layer": layer})).unwrap();
    let path = json!({"subpaths": [{"knots": [[20, 10], [120, 10], [120, 90], [20, 90]]}]});
    s.execute("layer.vectorMask.add", json!({"layer": layer, "path": path})).unwrap();
    for prefix in ["layer.layerMask", "layer.vectorMask"] {
        s.execute(&format!("{prefix}.linked"), json!({"layer": layer, "linked": false})).unwrap();
    }
    s
}

/// The chain slot named `label` (the panel's `Link {mask} of {layer}` / `Unlink {mask} of {layer}`).
fn slot(h: &H, label: &str) -> Rect {
    h.get_by_label(label).rect()
}

/// How many painted shapes lie inside `slot`, nested ones too: the chain glyph, and nothing else fits there.
fn drawn_in(h: &H, slot: Rect) -> usize {
    fn walk(shape: &Shape, inside: Rect, count: &mut usize) {
        match shape {
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| walk(shape, inside, count)),
            Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| walk(&clipped.shape, inside, count)),
            Shape::Noop => {}
            shape => *count += usize::from(inside.contains_rect(shape.visual_bounding_rect())),
        }
    }
    let mut count = 0;
    h.output().shapes.iter().for_each(|clipped| walk(&clipped.shape, slot.expand(1.0), &mut count));
    count
}

fn hover(h: &mut H, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.run_steps(3);
}

fn linked(h: &H, vector: bool) -> bool {
    let app = h.state();
    let layer = app.session.active().unwrap().doc.layer(layer_id(app, "Masked")).unwrap();
    if vector { layer.vector_mask.as_ref().unwrap().linked } else { layer.mask.as_ref().unwrap().linked }
}

#[test]
fn an_unlinked_mask_s_chain_slot_is_empty_at_rest_and_shows_the_chain_while_hovered() {
    let mut h = harness(unlinked());
    let away = name_point(&h, "Masked");
    for mask in ["layer mask", "vector mask"] {
        let at = slot(&h, &format!("Link {mask} of Masked"));
        hover(&mut h, away);
        assert_eq!(drawn_in(&h, at), 0, "the unlinked {mask}'s chain slot is empty at rest");
        hover(&mut h, at.center());
        assert!(drawn_in(&h, at) > 0, "the hovered slot of the unlinked {mask} shows the chain");
        hover(&mut h, away);
        assert_eq!(drawn_in(&h, at), 0, "and the {mask}'s slot is empty again once the pointer leaves");
    }
}

#[test]
fn a_click_on_the_empty_slot_links_the_mask_and_the_linked_chain_shows_at_rest() {
    let mut h = harness(unlinked());
    let away = name_point(&h, "Masked");
    for (mask, vector) in [("layer mask", false), ("vector mask", true)] {
        let at = slot(&h, &format!("Link {mask} of Masked"));
        hover(&mut h, away);
        assert_eq!(drawn_in(&h, at), 0);
        click(&mut h, at.center(), Modifiers::NONE);
        assert!(linked(&h, vector), "a click on the empty slot links the {mask}");
        hover(&mut h, away);
        let at = slot(&h, &format!("Unlink {mask} of Masked"));
        assert!(drawn_in(&h, at) > 0, "the linked {mask} shows its chain at rest");
    }
}
