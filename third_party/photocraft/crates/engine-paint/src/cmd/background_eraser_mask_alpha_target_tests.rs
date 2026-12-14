//! The Background Eraser with a layer mask, an alpha channel or the Quick Mask targeted (#18094): the
//! reference application refuses with an alert, erases nothing and adds no History state. A layer mask
//! gets the composite alert, before the lock check; an alpha channel and the Quick Mask the alpha one.
//! A layer with only a vector mask and the full composite erase as before.

use photocraft_raster::Surface;

use super::transparency_lock_tests::{session, target};
use super::*;

const CLICK: [[f64; 2]; 1] = [[32.0, 20.0]];
const DRAG: [[f64; 2]; 3] = [[8.0, 20.0], [32.0, 20.0], [56.0, 20.0]];

fn stroke(points: &[[f64; 2]], target: Value) -> Value {
    json!({"points": points, "size": 20, "hardness": 1, "tolerance": 50, "target": target})
}

/// The shared document in `mode`, its "Target" layer given a mask holding grey levels of its own.
fn masked(depth: u32, mode: &str) -> Session {
    let mut s = session(depth);
    if mode != "rgb" {
        s.execute(&format!("image.mode.{mode}"), json!({})).unwrap();
    }
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 10, "width": 64, "height": 20, "antiAlias": false})).unwrap();
    s.execute("edit.fill", json!({"color": "#808080", "target": "mask"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s
}

/// The layer's pixels and its mask, to compare after a refused stroke.
fn pixels_and_mask(s: &Session) -> (Surface, Option<Surface>) {
    let layer = target(s);
    (layer.surface().unwrap().clone(), layer.mask.as_ref().map(|m| m.surface.clone()))
}

/// Runs `p` and the live preview of its first point, expecting both refused with `text` and the
/// document (pixels, mask, History) left as it was.
fn assert_refused(s: &mut Session, p: Value, text: &str, case: &str) {
    let (before, steps) = (pixels_and_mask(s), s.active().unwrap().history.past_len());
    let mut first = p.clone();
    first["points"] = json!([p["points"][0]]);
    let live = live_background_eraser(s, &first).err().map(|e| e.to_string());
    assert_eq!(live.as_deref(), Some(text), "{case}: the live preview shows nothing");
    assert_eq!(s.execute("paint.backgroundEraser", p).unwrap_err().to_string(), text, "{case}");
    assert_eq!(pixels_and_mask(s), before, "{case}: the layer and its mask stay as they were");
    assert_eq!(s.active().unwrap().history.past_len(), steps, "{case}: no History state");
}

/// Runs `p`, expecting it to erase as one History step.
fn assert_erases(s: &mut Session, p: Value, case: &str) {
    let (before, steps) = (pixels_and_mask(s), s.active().unwrap().history.past_len());
    s.execute("paint.backgroundEraser", p).unwrap_or_else(|e| panic!("{case}: {e}"));
    assert_ne!(pixels_and_mask(s).0, before.0, "{case}: erased");
    assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{case}: one History step");
}

#[test]
fn a_layer_mask_refuses_the_press_and_the_drag() {
    for depth in [8, 16] {
        for mode in ["rgb", "lab", "grayscale"] {
            for enabled in [true, false] {
                for locked in [false, true] {
                    let mut s = masked(depth, mode);
                    let id = s.active().unwrap().active_layer.unwrap().0;
                    if !enabled {
                        s.execute("layer.layerMask.enabled", json!({"layer": id, "enabled": false})).unwrap();
                    }
                    if locked {
                        s.execute("layer.lockLayers", json!({"all": true})).unwrap();
                    }
                    for points in [&CLICK[..], &DRAG[..]] {
                        let case = format!("{mode} {depth}-bit, mask {}, Lock all {locked}, {} points", if enabled { "on" } else { "off" }, points.len());
                        assert_refused(&mut s, stroke(points, json!("mask")), CHANNEL_TARGET_REFUSED, &case);
                    }
                }
            }
        }
    }
}

#[test]
fn a_missing_raster_mask_is_reported_before_erasing() {
    for (depth, mode) in [(8, "rgb"), (16, "lab"), (32, "rgb"), (8, "cmyk")] {
        let mut s = session(depth);
        if mode != "rgb" {
            s.execute(&format!("image.mode.{mode}"), json!({})).unwrap();
        }
        assert!(target(&s).mask.is_none());
        assert_refused(&mut s, stroke(&DRAG, json!("mask")), "the target layer has no layer mask", &format!("{mode} {depth}-bit"));
    }

    let mut s = session(8);
    s.execute("layer.vectorMask.revealAll", json!({})).unwrap();
    assert_refused(&mut s, stroke(&DRAG, json!("mask")), "the target layer has no layer mask", "a vector mask is not a raster mask");
}

#[test]
fn an_alpha_channel_refuses_the_press_and_the_drag() {
    for depth in [8, 16] {
        let mut s = session(depth);
        s.execute("channel.new", json!({"name": "Alpha", "fill": "white"})).unwrap();
        s.execute("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
        for points in [&CLICK[..], &DRAG[..]] {
            assert_refused(&mut s, stroke(points, json!({"channel": 0})), ALPHA_TARGET_REFUSED, &format!("{depth}-bit alpha channel, {} points", points.len()));
        }
        // The targeted channel is filled in for a caller that gives no target.
        assert_refused(
            &mut s,
            json!({"points": DRAG, "size": 20, "hardness": 1, "tolerance": 50}),
            ALPHA_TARGET_REFUSED,
            &format!("{depth}-bit: the targeted alpha channel"),
        );
    }
}

#[test]
fn the_quick_mask_refuses_the_press_and_the_drag() {
    for depth in [8, 16] {
        let mut s = session(depth);
        s.execute("select.editInQuickMaskMode", json!({})).unwrap();
        for points in [&CLICK[..], &DRAG[..]] {
            assert_refused(&mut s, stroke(points, json!("quickMask")), ALPHA_TARGET_REFUSED, &format!("{depth}-bit Quick Mask, {} points", points.len()));
        }
        // A selection drawn in Quick Mask mode, to limit painting on the mask, changes nothing.
        s.execute("select.rect", json!({"x": 0, "y": 10, "width": 64, "height": 20, "antiAlias": false})).unwrap();
        for points in [&CLICK[..], &DRAG[..]] {
            assert_refused(
                &mut s,
                stroke(points, json!("quickMask")),
                ALPHA_TARGET_REFUSED,
                &format!("{depth}-bit Quick Mask with a selection, {} points", points.len()),
            );
        }
    }
}

#[test]
fn the_composite_and_a_vector_mask_only_layer_still_erase() {
    for vector in [false, true] {
        let mut s = session(8);
        if vector {
            s.execute("layer.vectorMask.revealAll", json!({})).unwrap();
        }
        assert_erases(&mut s, stroke(&DRAG, json!("pixels")), if vector { "a vector mask only" } else { "the composite" });
    }
}
