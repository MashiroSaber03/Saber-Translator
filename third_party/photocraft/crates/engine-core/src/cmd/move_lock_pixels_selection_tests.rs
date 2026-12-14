//! #18131: Lock image pixels refuses a Move-tool drag of the selected pixels (`locked_for_pixel_drag`), while
//! `select.float`, which the arrow-key nudge runs, keeps its meaning (not measured).

use photocraft_doc::Locks;
use serde_json::json;

use super::*;

/// A transparent document with one layer and a selection; `locks` on that layer, or on a group holding it.
fn locked(locks: Locks, on_group: bool) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 30, "background": "transparent"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("lock", |doc, _| {
        if on_group {
            let layer = doc.remove(id).unwrap();
            let mut group = photocraft_doc::Layer::new(
                "G",
                LayerContent::Group(photocraft_doc::Group { children: vec![layer], expanded: true, artboard: None, frame_stroke: None }),
            );
            group.locks = locks;
            doc.layers.push(group);
        } else {
            doc.layer_mut(id).unwrap().locks = locks;
        }
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 10, "height": 10})).unwrap();
    (s, id)
}

fn drag_refused(s: &Session, id: LayerId) -> bool {
    let doc = &s.active().unwrap().doc;
    locked_for_pixel_drag(doc, doc.layer(id).unwrap())
}

#[test]
fn lock_image_pixels_refuses_the_drag_but_not_select_float() {
    for on_group in [false, true] {
        let (s, id) = locked(Locks { pixels: true, ..Locks::default() }, on_group);
        assert!(drag_refused(&s, id), "on the group: {on_group}");
        assert!(s.is_enabled("select.float"), "the nudge's float keeps working, on the group: {on_group}");
    }
}

#[test]
fn lock_transparent_pixels_or_no_lock_lets_the_drag_through() {
    for locks in [Locks::default(), Locks { transparency: true, ..Locks::default() }] {
        let (s, id) = locked(locks, false);
        assert!(!drag_refused(&s, id), "{locks:?}");
    }
}

#[test]
fn every_lock_that_stops_a_float_also_stops_the_drag() {
    let (s, id) = locked(Locks { all: true, ..Locks::default() }, false);
    assert!(!s.is_enabled("select.float") && drag_refused(&s, id));
}
