//! #18277: Layer › New › Layer Via Cut is greyed while a group around the active layer has Lock All, as in the
//! reference application, instead of being offered and then refused. A Lock All on the layer itself and the other
//! lock kinds on a group were not measured and keep the entry enabled.

use photocraft_doc::{Group, Layer, LayerContent, LayerId, Locks};
use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

const CUT: &str = "layer.new.layerViaCut";
const ALL: Locks = Locks { transparency: false, pixels: false, position: false, artboard: false, all: true };

fn group(name: &str, child: Layer) -> Layer {
    Layer::new(name, LayerContent::Group(Group { children: vec![child], expanded: true, artboard: None, frame_stroke: None }))
}

/// A document with the pixel layer B1 inside the group G2, B1 active and a selection over its pixels. `nested` puts
/// B1 in a group of its own inside G2. Returns B1 and G2.
fn session(nested: bool) -> (Session, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    let b1 = LayerId(s.execute("layer.new.layer", json!({"name": "B1"})).unwrap()["layer"].as_u64().unwrap());
    s.edit("setup", |doc, _| {
        doc.layer_mut(b1).unwrap().surface_mut().unwrap().fill_rect(Rect::new(4, 4, 28, 28), &[1.0, 0.0, 0.0, 1.0]);
        let mut inside = doc.remove(b1).unwrap();
        if nested {
            inside = group("G1", inside);
        }
        doc.layers.push(group("G2", inside));
        Ok(())
    })
    .unwrap();
    let g2 = s.active().unwrap().doc.layers.last().unwrap().id;
    s.execute("layer.select", json!({"layer": b1.0})).unwrap();
    s.execute("select.rect", json!({"x": 8, "y": 8, "width": 8, "height": 8})).unwrap();
    (s, b1, g2)
}

fn lock(s: &mut Session, id: LayerId, locks: Locks) {
    s.edit("lock", |doc, _| {
        doc.layer_mut(id).unwrap().locks = locks;
        Ok(())
    })
    .unwrap();
}

#[test]
fn via_cut_is_greyed_inside_a_group_with_lock_all() {
    for nested in [false, true] {
        let (mut s, _, g2) = session(nested);
        assert!(s.is_enabled(CUT), "nested {nested}: enabled before the lock");
        lock(&mut s, g2, ALL);
        assert!(!s.is_enabled(CUT), "nested {nested}: greyed");
        assert!(s.disabled_reason(CUT).is_some_and(|reason| !reason.is_empty()), "nested {nested}: with a reason");
        // Running it is refused and leaves the document and the History as they were.
        let before = {
            let d = s.active().unwrap();
            (d.doc.layers.clone(), d.history.entries())
        };
        assert!(s.execute(CUT, json!({})).is_err(), "nested {nested}");
        let d = s.active().unwrap();
        assert!((d.doc.layers.clone(), d.history.entries()) == before, "nested {nested}: nothing changed");
        // Layer Via Copy, and Auto Tone, which shared the check, keep their state.
        assert!(s.is_enabled("layer.new.layerViaCopy") && s.is_enabled("image.autoTone"), "nested {nested}");
        // With the lock removed the entry is back.
        lock(&mut s, g2, Locks::default());
        assert!(s.is_enabled(CUT), "nested {nested}: enabled after unlocking");
    }
}

/// Not measured, so these keep the entry enabled as it was.
#[test]
fn the_unmeasured_locks_keep_via_cut_enabled() {
    let (mut s, b1, _) = session(false);
    lock(&mut s, b1, ALL);
    assert!(s.is_enabled(CUT), "Lock All on the layer itself");
    let kinds = [
        ("position", Locks { position: true, ..Locks::default() }),
        ("transparency", Locks { transparency: true, ..Locks::default() }),
        ("image pixels", Locks { pixels: true, ..Locks::default() }),
    ];
    for (name, locks) in kinds {
        let (mut s, _, g2) = session(false);
        lock(&mut s, g2, locks);
        assert!(s.is_enabled(CUT), "{name} lock on the group");
    }
}
