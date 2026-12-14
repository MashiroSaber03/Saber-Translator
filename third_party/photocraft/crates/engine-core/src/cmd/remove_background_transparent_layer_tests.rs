//! Remove Background on a pixel layer whose content is an object on transparency (#19672): the
//! layer's own pixels narrow the subject search to their content bounds, and a flat object fills
//! those bounds with no background left to tell it from, so the search widens to the canvas
//! (what Select Subject searches) instead of refusing with "no subject found".
//!
//! The documents are the ones the issue measured against the reference application.

use super::*;

const W: u32 = 800;
const H: u32 = 600;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const CLEAR: [f32; 4] = [0.0; 4];

/// `[x0, y0, x1, y1)` holds a straight-RGBA colour, the rest of the layer `outside`.
type Fill = ([i32; 4], [f32; 4]);

fn inside(r: [i32; 4], x: i32, y: i32) -> bool {
    (r[0]..r[2]).contains(&x) && (r[1]..r[3]).contains(&y)
}

/// A white Background at `depth`, then one new pixel layer per entry, each painted with its
/// rectangle over `outside`. The last layer is active.
fn document(depth: u32, layers: &[(Fill, [f32; 4])]) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": W, "height": H, "depth": depth, "background": "white"})).unwrap();
    for &((rect, color), outside) in layers {
        s.execute("layer.new.layer", json!({})).unwrap();
        s.edit("paint", |doc, _| {
            let Some(surf) = doc.layers.last_mut().and_then(Layer::surface_mut) else {
                return Err(EngineError::Other("the new layer has no surface".into()));
            };
            let n = surf.channels();
            let mut data = Vec::with_capacity((W * H) as usize * n);
            for y in 0..H as i32 {
                for x in 0..W as i32 {
                    let c = if inside(rect, x, y) { color } else { outside };
                    data.extend_from_slice(&c[..n.min(4)]);
                }
            }
            surf.write_region(Rect::new(0, 0, W as i32, H as i32), &data);
            Ok(())
        })
        .unwrap();
    }
    s
}

/// The issue's document: the red 300x200 rectangle at (100, 100) on a transparent layer.
const RED_RECT: [i32; 4] = [100, 100, 400, 300];
/// The issue's second layer: a blue 200x150 rectangle at (350, 350).
const BLUE_RECT: [i32; 4] = [350, 350, 550, 500];

fn active_id(s: &Session) -> LayerId {
    s.active().unwrap().active_layer.unwrap()
}

fn layer(s: &Session, id: LayerId) -> &Layer {
    s.active().unwrap().doc.layer(id).unwrap()
}

fn steps(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

/// Checks the mask on the active layer keeps exactly `rect`: revealed inside, hidden outside,
/// and the result's bounds are the rectangle's.
fn assert_masks_exactly(s: &Session, r: &Value, rect: [i32; 4], what: &str) {
    let id = active_id(s);
    assert_eq!(r["layer"], id.0, "{what}");
    assert_eq!(r["bounds"], json!([rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]]), "{what}: bounds");
    let mask = layer(s, id).mask.as_ref().unwrap_or_else(|| panic!("{what}: no layer mask"));
    let (mut hidden_inside, mut shown_outside) = (0, 0);
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            let v = mask.value(x, y);
            if inside(rect, x, y) {
                hidden_inside += (v < 0.99) as u32;
            } else {
                shown_outside += (v > 0.01) as u32;
            }
        }
    }
    assert_eq!((hidden_inside, shown_outside), (0, 0), "{what}: (object pixels not white, transparent pixels not black)");
}

#[test]
fn remove_background_masks_an_opaque_object_on_a_transparent_layer_at_every_depth() {
    for depth in [8, 16, 32] {
        let mut s = document(depth, &[((RED_RECT, RED), CLEAR)]);
        let id = active_id(&s);
        assert!(s.is_enabled(CMD), "depth {depth}");
        let pixels = layer(&s, id).surface().unwrap().read_region(Rect::new(0, 0, W as i32, H as i32));
        let before = steps(&s);
        let r = s.execute(CMD, json!({})).unwrap_or_else(|e| panic!("depth {depth}: {e}"));
        assert_masks_exactly(&s, &r, RED_RECT, &format!("depth {depth}"));
        let history = &s.active().unwrap().history;
        assert_eq!((history.past_len(), history.undo_label()), (before + 1, Some("Remove Background")), "depth {depth}");
        assert_eq!(layer(&s, id).surface().unwrap().read_region(Rect::new(0, 0, W as i32, H as i32)), pixels, "depth {depth}: pixels changed");
        s.execute("edit.undo", json!({})).unwrap();
        assert!(layer(&s, id).mask.is_none(), "depth {depth}: mask remained after undo");
    }
}

#[test]
fn remove_background_masks_the_object_of_a_second_transparent_layer() {
    let mut s = document(8, &[((RED_RECT, RED), CLEAR), ((BLUE_RECT, BLUE), CLEAR)]);
    let before = steps(&s);
    let r = s.execute(CMD, json!({})).unwrap();
    assert_masks_exactly(&s, &r, BLUE_RECT, "blue layer");
    assert_eq!(steps(&s), before + 1);
    // The red layer below keeps no mask: only the active layer is masked.
    let red = s.active().unwrap().doc.layers[1].id;
    assert!(layer(&s, red).mask.is_none());
}

#[test]
fn remove_background_on_a_transparent_layer_without_refine_masks_the_object() {
    let mut s = document(8, &[((RED_RECT, RED), CLEAR)]);
    let r = s.execute(CMD, json!({"refine": false})).unwrap();
    assert_masks_exactly(&s, &r, RED_RECT, "refine off");
}

#[test]
fn remove_background_on_a_fully_transparent_layer_still_finds_no_subject() {
    let mut s = document(8, &[(([0, 0, 0, 0], CLEAR), CLEAR)]);
    let id = active_id(&s);
    let (before, revision) = (steps(&s), s.active().unwrap().revision);
    let e = s.execute(CMD, json!({})).unwrap_err();
    assert!(e.to_string().contains("no subject found"), "{e}");
    assert_eq!((steps(&s), s.active().unwrap().revision), (before, revision));
    assert!(layer(&s, id).mask.is_none());
}

#[test]
fn remove_background_on_an_opaque_layer_keeps_masking_the_object() {
    // White around the red rectangle: the layer is opaque, so the search was the canvas already.
    let mut s = document(8, &[((RED_RECT, RED), [1.0, 1.0, 1.0, 1.0])]);
    let id = active_id(&s);
    let before = steps(&s);
    let r = s.execute(CMD, json!({})).unwrap();
    assert_eq!(r["layer"], id.0);
    assert_eq!(steps(&s), before + 1);
    let mask = layer(&s, id).mask.as_ref().unwrap();
    assert!(mask.value(250, 200) > 0.99 && mask.value(50, 50) < 0.01 && mask.value(600, 450) < 0.01);
}

#[test]
fn remove_background_on_a_partly_transparent_object_keeps_refusing() {
    // Not measured in the reference application: a half-transparent object keeps today's
    // narrow search, which finds nothing in a flat rectangle.
    let mut s = document(8, &[((RED_RECT, [1.0, 0.0, 0.0, 0.5]), CLEAR)]);
    let id = active_id(&s);
    let before = steps(&s);
    let e = s.execute(CMD, json!({})).unwrap_err();
    assert!(e.to_string().contains("no subject found"), "{e}");
    assert_eq!(steps(&s), before);
    assert!(layer(&s, id).mask.is_none());
}
