//! Delete Group Only keeps how the group's children look: a clipped bottom child has no base inside the group and
//! draws unclipped, so promoted into the parent stack it must not clip to the layer below the group.

use serde_json::json;

use crate::Session;

/// The layer named `name`.
fn layer<'a>(s: &'a Session, name: &str) -> &'a photocraft_doc::Layer {
    let d = s.active().unwrap();
    d.doc.walk().into_iter().map(|(_, _, l)| l).find(|l| l.name == name).unwrap()
}

/// Fills `r` of the active layer with straight RGBA `rgba`.
fn fill(s: &mut Session, r: photocraft_geom::Rect, rgba: [f32; 4]) {
    s.edit("fill", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surf.format(), rgba);
        surf.fill_rect(r, &px);
        Ok(())
    })
    .unwrap();
}

#[test]
fn a_clipped_bottom_child_promoted_by_delete_group_only_stays_unclipped() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8, "background": "white"})).unwrap();
    // Base covers the left half only, so a layer clipped to it would vanish on the right.
    s.execute("layer.new.layer", json!({"name": "Base"})).unwrap();
    fill(&mut s, photocraft_geom::Rect::new(0, 0, 4, 8), [0.0, 0.0, 1.0, 1.0]);
    let group = s.execute("layer.new.group", json!({"name": "Group"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.new.layer", json!({"name": "Child"})).unwrap();
    fill(&mut s, photocraft_geom::Rect::new(0, 0, 8, 8), [1.0, 0.0, 0.0, 1.0]);
    let child = layer(&s, "Child").id.0;
    s.execute("layer.setProps", json!({"layer": child, "clipped": true})).unwrap();
    let right = |s: &Session| photocraft_compose::render(&s.active().unwrap().doc, photocraft_geom::Rect::new(6, 4, 7, 5)).px[0];
    assert!(right(&s)[0] > 0.9 && right(&s)[2] < 0.1, "inside the group the child draws unclipped: {:?}", right(&s));

    s.execute("layer.delete", json!({"layer": group, "groupOnly": true})).unwrap();
    assert!(!layer(&s, "Child").clipped, "the promoted child does not clip to Base");
    assert!(right(&s)[0] > 0.9 && right(&s)[2] < 0.1, "it still shows right of Base: {:?}", right(&s));
}
