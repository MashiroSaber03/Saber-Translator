//! Helpers shared by the Move tool's artboard tests (#18140, #18151-#18157): grey layers on
//! artboards, the Layers panel commands they use and the one-step Move drag.

use super::*;

pub(super) fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

/// A top-level grey layer covering `r`, named like a new layer, made active.
pub(super) fn add_rect(s: &mut Session, r: Rect) -> LayerId {
    let name = doc(s).next_layer_name("Layer");
    add_named_rect(s, r, &name)
}

/// A top-level grey layer named `name` covering `r`, made active.
pub(super) fn add_named_rect(s: &mut Session, r: Rect, name: &str) -> LayerId {
    s.edit("rect", |doc, active| {
        let fmt = doc.pixel_format();
        let mut l = Layer::raster(name.to_string(), fmt);
        l.surface_mut().unwrap().fill_rect(r, &photocraft_raster::from_rgba(&fmt, [0.5, 0.5, 0.5, 1.0]));
        let id = doc.insert_above(None, l);
        *active = Some(id);
        Ok(id)
    })
    .unwrap()
}

pub(super) fn board(s: &mut Session, rect: [i32; 4], name: &str) -> LayerId {
    LayerId(s.execute("layer.new.artboard", json!({"rect": rect, "name": name})).unwrap()["layer"].as_u64().unwrap())
}

/// A 1000x700 document with Board1 at 50,50-450,450 and Board2 at 550,50-950,450.
pub(super) fn two_boards() -> (Session, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1000, "height": 700})).unwrap();
    let b1 = board(&mut s, [50, 50, 400, 400], "Board1");
    let b2 = board(&mut s, [550, 50, 400, 400], "Board2");
    (s, b1, b2)
}

pub(super) fn into(s: &mut Session, id: LayerId, parent: LayerId) {
    s.execute("layer.moveTo", json!({"layer": id.0, "target": parent.0, "position": "into"})).unwrap();
}

pub(super) fn select(s: &mut Session, id: LayerId) {
    select_all(s, &[id]);
}

pub(super) fn select_all(s: &mut Session, ids: &[LayerId]) {
    for (k, id) in ids.iter().enumerate() {
        s.execute("layer.select", json!({"layer": id.0, "mode": if k == 0 { "replace" } else { "add" }})).unwrap();
    }
}

/// Locks `id` with the Layers panel's lock command (`lock` is its key: "position", "artboard" or "all").
pub(super) fn lock(s: &mut Session, id: LayerId, lock: &str) {
    select(s, id);
    s.execute("layer.lockLayers", json!({ lock: true })).unwrap();
}

/// Selects `ids` and drags them by `dx`,`dy` as the Move tool does, auto-nesting on: one "Move" step.
pub(super) fn move_layers(s: &mut Session, ids: &[LayerId], dx: i32, dy: i32) {
    select_all(s, ids);
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": dx, "dy": dy, "nest": true})).unwrap();
    let hist = &s.active().unwrap().history;
    assert_eq!((hist.past_len(), hist.undo_label()), (steps + 1, Some("Move")), "one Move step");
}

pub(super) fn bounds(s: &Session, id: LayerId) -> Rect {
    doc(s).layer(id).unwrap().surface().unwrap().content_bounds()
}

pub(super) fn children(s: &Session, board: LayerId) -> Vec<LayerId> {
    doc(s).layer(board).unwrap().children().unwrap().iter().map(|l| l.id).collect()
}

/// The top-level ids, bottom to top.
pub(super) fn top_level(s: &Session) -> Vec<LayerId> {
    doc(s).layers.iter().map(|l| l.id).collect()
}

pub(super) fn pos(ids: &[LayerId], id: LayerId) -> usize {
    ids.iter().position(|i| *i == id).unwrap()
}
