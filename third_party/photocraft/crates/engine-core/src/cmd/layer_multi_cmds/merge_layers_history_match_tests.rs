//! #17802: Layer › Merge Layers keeps the top layer's identity (its `LayerId`) as well as its name
//! and slot, so the History Brush, the Art History Brush and Fill › History, which look the target
//! up by id in the source state, paint the result from the former top layer's source pixels alone.
//! Merge Down keeps the lower layer, and a merge onto the Background keeps the Background, as
//! before. Merges with a hidden, clipped or group layer were not measured and keep a fresh id.

use photocraft_doc::{Document, LayerId};
use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;
use crate::history_source_cmds::{HistorySource, source_of};

const YELLOW: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

/// The issue's test document at a tenth of its size: A a yellow square, B above it a blue one,
/// snapshot "Setup", then A and B filled red. Returns the session, A, B and the snapshot id.
fn setup() -> (Session, LayerId, LayerId, u64) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    let a = square_layer(&mut s, "A", Rect::new(10, 10, 30, 30), YELLOW);
    let b = square_layer(&mut s, "B", Rect::new(50, 10, 70, 30), BLUE);
    let snap = s.execute("history.newSnapshot", json!({"name": "Setup"})).unwrap()["snapshot"].as_u64().unwrap();
    for id in [a, b] {
        s.edit("Fill", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(0, 0, 80, 60), &RED);
            Ok(())
        })
        .unwrap();
    }
    (s, a, b, snap)
}

fn square_layer(s: &mut Session, name: &str, r: Rect, c: [f32; 4]) -> LayerId {
    let id = LayerId(s.execute("layer.new.layer", json!({"name": name})).unwrap()["layer"].as_u64().unwrap());
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(r, &c);
        Ok(())
    })
    .unwrap();
    id
}

fn select(s: &mut Session, ids: &[LayerId]) {
    s.execute("layer.select", json!({"layer": ids[0].0})).unwrap();
    for id in &ids[1..] {
        s.execute("layer.select", json!({"layer": id.0, "mode": "toggle"})).unwrap();
    }
}

fn snapshot_doc(s: &Session, snap: u64) -> std::sync::Arc<Document> {
    source_of(s.active().unwrap(), HistorySource::Snapshot(snap)).expect("the Setup snapshot")
}

/// The source pixel the History Brush reads for layer `id`: `None` when the layer is not in the
/// source (the refusal "the target did not exist").
fn source_pixel(doc: &Document, id: LayerId, x: i32, y: i32) -> Option<[f32; 4]> {
    let px = doc.layer(id)?.surface()?.pixel(x, y);
    Some([px[0], px[1], px[2], px[3]])
}

#[test]
fn merge_layers_keeps_the_top_layers_identity_and_name() {
    let (mut s, a, b, _) = setup();
    select(&mut s, &[a, b]);
    let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(m, b, "the result keeps B's id");
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.layer(m).unwrap().name, "B");
    assert!(doc.layer(a).is_none(), "A was merged away");
    assert_eq!(s.active().unwrap().active_layer, Some(b));
}

#[test]
fn the_merged_layer_matches_the_top_layers_source_pixels_only() {
    let (mut s, a, b, snap) = setup();
    select(&mut s, &[a, b]);
    let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    let src = snapshot_doc(&s, snap);
    // 600,200 and 200,200 in the issue's 800 x 600 document.
    assert_eq!(source_pixel(&src, m, 60, 20), Some(BLUE), "B's square comes back blue");
    assert_eq!(source_pixel(&src, m, 20, 20).map(|p| p[3]), Some(0.0), "A's yellow is not brought back");
}

#[test]
fn undo_brings_both_layers_back_with_their_ids() {
    let (mut s, a, b, _) = setup();
    select(&mut s, &[a, b]);
    s.execute("layer.mergeLayers", json!({})).unwrap();
    s.undo();
    let doc = &s.active().unwrap().doc;
    assert!(doc.layer(a).is_some() && doc.layer(b).is_some());
    assert_eq!(doc.layer(b).unwrap().surface().unwrap().pixel(20, 20)[..4], RED, "B as it was before the merge");
}

#[test]
fn merge_down_keeps_the_lower_layer_as_the_match() {
    let (mut s, a, b, snap) = setup();
    let r = s.execute("layer.mergeDown", json!({"layer": b.0})).unwrap();
    assert!(s.active().unwrap().doc.layer(b).is_none(), "{r}");
    let src = snapshot_doc(&s, snap);
    assert_eq!(source_pixel(&src, a, 20, 20), Some(YELLOW));
    assert_eq!(source_pixel(&src, a, 60, 20).map(|p| p[3]), Some(0.0));
}

#[test]
fn a_merge_onto_the_background_keeps_the_background() {
    let (mut s, _, b, _) = setup();
    let bg = s.active().unwrap().doc.layers[0].id;
    select(&mut s, &[bg, b]);
    let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(m, bg);
}

#[test]
fn a_merge_with_a_hidden_layer_keeps_todays_fresh_id() {
    // Not measured: merges that include hidden, clipped or group layers.
    let (mut s, a, b, _) = setup();
    s.execute("layer.setProps", json!({"layer": a.0, "visible": false})).unwrap();
    select(&mut s, &[a, b]);
    let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert!(m != a && m != b, "a fresh id as before: {m:?}");
}
