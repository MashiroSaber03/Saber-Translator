//! #18504: In a 16-bit document whose only layer is a Background, the Art History Brush shows the
//! 16-bit alert whatever the source; a lone non-Background layer stays "not directly editable".

use super::art_history_depth_tests::{BITS16, NOT_EDITABLE};
use super::art_history_noop_state_tests::{steps, stroke};
use super::*;

const CANVAS_SIZE: &str = "Could not use the art history brush because the current canvas size does not match that of the history state.";

/// The stroke's error, after checking it added no state and changed no pixel.
fn refused(s: &mut Session, extra: Value, case: &str) -> String {
    let (before, n) = (s.active().unwrap().doc.clone(), steps(s));
    let e = stroke(s, extra).expect_err(case).to_string();
    assert_eq!(steps(s), n, "{case}: no state");
    assert!(s.active().unwrap().doc == before, "{case}: no pixel changed");
    e
}

fn last_row(s: &Session) -> usize {
    s.active().unwrap().history.entries().len() - 1
}

#[test]
fn sixteen_bit_background_only_uses_the_16_bit_text_for_every_measured_source() {
    // Open state of a new 16-bit Background document.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 16, "background": "white"})).unwrap();
    assert!(s.active().unwrap().doc.background().is_some());
    assert_eq!(refused(&mut s, json!({"state": null, "tolerance": 0}), "open state"), BITS16);

    // 8-bit open state, then convert to 16 bit (Background only).
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.bits16", json!({})).unwrap();
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": 0}), "8-bit open state"), BITS16);

    // 16-bit snapshot after the conversion.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.bits16", json!({})).unwrap();
    let snap = s.execute("history.newSnapshot", json!({})).unwrap()["snapshot"].clone();
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": null, "snapshot": snap}), "16-bit snapshot"), BITS16);

    // Source with more layers (deleted since), then flatten / convert leaving a Background.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let two_layer_row = last_row(&s);
    s.execute("layer.flattenImage", json!({})).unwrap();
    s.execute("image.mode.bits16", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer_count(), 1);
    assert!(s.active().unwrap().doc.background().is_some());
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": two_layer_row}), "two-layer source"), BITS16);
}

#[test]
fn sixteen_bit_background_only_outranks_a_canvas_size_mismatch() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 60, "depth": 16, "background": "white"})).unwrap();
    let open = 0usize;
    s.execute("image.canvasSize", json!({"width": 90, "height": 60})).unwrap();
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": open}), "16-bit Background"), BITS16);

    // 8-bit keeps the canvas-size alert for the same change.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 60, "depth": 8, "background": "white"})).unwrap();
    s.execute("image.canvasSize", json!({"width": 90, "height": 60})).unwrap();
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": open}), "8-bit Background"), CANVAS_SIZE);
}

#[test]
fn sixteen_bit_lone_non_background_layer_is_not_directly_editable() {
    // Transparent new document: only Layer 1, not a Background.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 16, "background": "transparent"})).unwrap();
    assert!(s.active().unwrap().doc.background().is_none());
    assert_eq!(s.active().unwrap().doc.layer_count(), 1);
    assert_eq!(refused(&mut s, json!({"state": null, "tolerance": 0}), "transparent"), NOT_EDITABLE);

    // Background turned into Layer 0.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 16, "background": "white"})).unwrap();
    s.execute("layer.new.layerFromBackground", json!({})).unwrap();
    assert!(s.active().unwrap().doc.background().is_none());
    assert_eq!(refused(&mut s, json!({"state": null, "tolerance": 0}), "Layer 0"), NOT_EDITABLE);
}

#[test]
fn layered_sixteen_bit_and_thirty_two_bit_keep_today() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 16, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let row = last_row(&s);
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": row}), "layered 16-bit"), NOT_EDITABLE);

    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 32, "background": "white"})).unwrap();
    let bits32 =
        "Could not use the art history brush because it does not work with 32 bit per channel images (convert image to 8 or 16 bit per channel to edit).";
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": null}), "32-bit Background"), bits32);
}

/// Grayscale at 16 bit is not measured: an 8-bit Background converted to 16 bit keeps today's
/// "not directly editable" for its 8-bit source.
#[test]
fn sixteen_bit_grayscale_background_keeps_todays_depth_change_text() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8, "mode": "gray", "background": "white"})).unwrap();
    s.execute("image.mode.bits16", json!({})).unwrap();
    assert!(s.active().unwrap().doc.background().is_some());
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": 0}), "8-bit Grayscale source"), NOT_EDITABLE);
}

/// A source of another colour mode and another canvas size is not measured: the canvas-size text
/// stays ahead of the 16-bit one.
#[test]
fn a_source_of_another_mode_and_size_keeps_the_canvas_size_text() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 60, "depth": 16, "mode": "gray", "background": "white"})).unwrap();
    s.execute("image.mode.rgb", json!({})).unwrap();
    s.execute("image.canvasSize", json!({"width": 90, "height": 60})).unwrap();
    assert!(s.active().unwrap().doc.background().is_some());
    assert_eq!(refused(&mut s, json!({"tolerance": 0, "state": 0}), "Grayscale source of another size"), CANVAS_SIZE);
}
