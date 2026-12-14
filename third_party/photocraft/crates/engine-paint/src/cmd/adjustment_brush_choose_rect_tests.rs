//! #17620: `paint.adjustmentBrush` with a `"rect"` — the "Choose an object" drag without the UI.
//! The object is the one Object Selection's rectangle search finds inside the rectangle on the
//! composite; the mask covers it exactly (255 inside, 0 outside). A rectangle with no object in it
//! records one "Adjustment Brush" state, changes no mask pixel and answers the reference
//! application's alert as `"message"`. Our own fixture, drawn in code: a 320 x 240 RGB/8 document
//! with a grey "Scene" layer holding a dark blue disc and an orange square.

use photocraft_doc::{ColorMode, LayerContent};
use serde_json::{Value, json};

use super::adjustment_brush_cmds::{INDEXED_ALERT, NEW_LAYER_LABEL, NO_OBJECT_ALERT, STROKE_LABEL};
use crate::Session;

const CMD: &str = "paint.adjustmentBrush";

/// The orange square, 200..300 x 80..160.
const SQUARE: [i32; 4] = [200, 80, 300, 160];
/// A rectangle around the square with room on every side, clear of the disc (55..145 x 75..165).
const AROUND: [f64; 4] = [180.0, 60.0, 140.0, 120.0];
/// A rectangle inside the flat square: no edge in it.
const INSIDE: [f64; 4] = [225.0, 100.0, 50.0, 40.0];

/// A 320 x 240 document: a white Background and a "Scene" pixel layer — light grey 220/220/215, a
/// dark blue disc (30/50/150) centred at (100, 120) with radius 45, an orange square (240/140/30)
/// at 200..300 x 80..160. The Scene layer is active.
fn doc() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 320, "height": 240, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Scene"})).unwrap();
    s.edit("paint", |d, a| {
        let surf = d.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap();
        let grey = [220.0 / 255.0, 220.0 / 255.0, 215.0 / 255.0, 1.0];
        let blue = [30.0 / 255.0, 50.0 / 255.0, 150.0 / 255.0, 1.0];
        let orange = [240.0 / 255.0, 140.0 / 255.0, 30.0 / 255.0, 1.0];
        surf.fill_rect(photocraft_geom::Rect::new(0, 0, 320, 240), &grey);
        surf.fill_rect(photocraft_geom::Rect::new(SQUARE[0], SQUARE[1], SQUARE[2], SQUARE[3]), &orange);
        for y in 70..170 {
            for x in 50..150 {
                let (dx, dy) = (x as f32 + 0.5 - 100.0, y as f32 + 0.5 - 120.0);
                if dx * dx + dy * dy <= 45.0 * 45.0 {
                    surf.fill_rect(photocraft_geom::Rect::new(x, y, x + 1, y + 1), &blue);
                }
            }
        }
        Ok(())
    })
    .unwrap();
    s
}

fn rect(r: [f64; 4]) -> Value {
    json!({"kind": "levels", "rect": r, "size": 100, "hardness": 0.0, "opacity": 0.5, "flow": 0.5})
}

/// A soft 40 px dab on the disc, which makes a Levels layer whose mask is the dab.
fn dab() -> Value {
    json!({"kind": "levels", "points": [[100, 120, 1.0]], "size": 40, "hardness": 0.0, "opacity": 1.0, "flow": 1.0})
}

fn active(s: &Session) -> &photocraft_doc::Layer {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap()
}

/// The active layer's whole mask, row by row, in 0..=255.
fn mask(s: &Session) -> Vec<Vec<f32>> {
    let m = &active(s).mask.as_ref().expect("a layer mask").surface;
    (0..240).map(|y| (0..320).map(|x| m.sample_channel(x, y, 0) * 255.0).collect()).collect()
}

fn layer_count(s: &Session) -> usize {
    s.active().unwrap().doc.walk().len()
}

fn past(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn undo_label(s: &Session) -> Option<&str> {
    s.active().unwrap().history.undo_label()
}

fn flag(r: &Value, key: &str) -> bool {
    r.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// Pixels of `m` that break "255 inside the square, 0 outside it": the square's own edge pixels may
/// go either way, so only pixels a pixel away from it count.
fn off_the_square(m: &[Vec<f32>]) -> Vec<(i32, i32, f32)> {
    let [x0, y0, x1, y1] = SQUARE;
    let mut wrong = Vec::new();
    for (y, row) in m.iter().enumerate() {
        for (x, &v) in row.iter().enumerate() {
            let (x, y) = (x as i32, y as i32);
            let inside = x > x0 && x < x1 - 1 && y > y0 && y < y1 - 1;
            let outside = x < x0 - 1 || x > x1 || y < y0 - 1 || y > y1;
            if (inside && v != 255.0) || (outside && v != 0.0) {
                wrong.push((x, y, v));
            }
        }
    }
    wrong
}

#[test]
fn a_rectangle_around_the_square_makes_a_layer_whose_mask_is_the_square() {
    let mut s = doc();
    let (n, before) = (layer_count(&s), past(&s));
    let r = s.execute(CMD, rect(AROUND)).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (true, true), "{r} is a new layer from an object");
    assert!(r.get("message").is_none(), "a found object shows no alert: {r}");
    assert_eq!(layer_count(&s), n + 1);
    assert_eq!(past(&s), before + 1, "one history state");
    assert_eq!(undo_label(&s), Some(NEW_LAYER_LABEL), "as a click that makes the layer");
    assert!(matches!(active(&s).content, LayerContent::Adjustment(_)));
    let wrong = off_the_square(&mask(&s));
    assert!(wrong.is_empty(), "the mask is the square, hard-edged, and not scaled by Opacity or Flow: {:?}", &wrong[..wrong.len().min(8)]);
}

#[test]
fn a_rectangle_dragged_up_and_left_finds_the_same_object() {
    let mut s = doc();
    s.execute(CMD, rect(AROUND)).unwrap();
    let forwards = mask(&s);
    let mut s = doc();
    let [x, y, w, h] = AROUND;
    let r = s.execute(CMD, rect([x + w, y + h, -w, -h])).unwrap();
    assert!(flag(&r, "object"), "{r}");
    assert!(mask(&s) == forwards, "a drag's direction does not change the object");
}

#[test]
fn with_an_adjustment_brush_layer_active_the_object_joins_its_mask() {
    let mut s = doc();
    s.execute(CMD, dab()).unwrap();
    let dabbed = mask(&s)[120][100];
    assert!(dabbed > 0.0, "the dab painted the disc's centre");
    let (n, before) = (layer_count(&s), past(&s));
    let r = s.execute(CMD, rect(AROUND)).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (false, true), "{r}");
    assert_eq!(layer_count(&s), n, "no new layer");
    assert_eq!(past(&s), before + 1, "one history state");
    assert_eq!(undo_label(&s), Some(STROKE_LABEL));
    let m = mask(&s);
    assert_eq!(m[120][250], 255.0, "the square joined the mask");
    assert_eq!(m[120][100], dabbed, "the dab stays as it was");
}

#[test]
fn subtract_clears_the_square_from_the_active_mask() {
    let mut s = doc();
    // A dab that covers the whole square: a big hard brush centred on it.
    s.execute(CMD, json!({"kind": "levels", "points": [[250, 120, 1.0]], "size": 200, "hardness": 1.0, "opacity": 1.0, "flow": 1.0})).unwrap();
    assert_eq!(mask(&s)[120][250], 255.0);
    let mut p = rect(AROUND);
    p["subtract"] = json!(true);
    let r = s.execute(CMD, p).unwrap();
    assert!(flag(&r, "object"), "{r}");
    let m = mask(&s);
    assert_eq!(m[120][250], 0.0, "the square is removed from the mask");
    assert_eq!(m[120][310], 255.0, "the dab outside the square stays");
}

#[test]
fn a_rectangle_with_no_object_records_one_state_changes_nothing_and_says_why() {
    let mut s = doc();
    s.execute(CMD, dab()).unwrap();
    let (n, before, untouched) = (layer_count(&s), past(&s), mask(&s));
    let r = s.execute(CMD, rect(INSIDE)).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (false, false), "{r}");
    assert_eq!(r.get("message").and_then(Value::as_str), Some(NO_OBJECT_ALERT), "the result carries the alert");
    assert_eq!(layer_count(&s), n);
    assert_eq!(past(&s), before + 1, "one history state");
    assert_eq!(undo_label(&s), Some(STROKE_LABEL));
    assert!(mask(&s) == untouched, "no mask pixel changed");
}

#[test]
fn a_rectangle_with_no_object_and_a_pixel_layer_active_makes_no_layer() {
    let mut s = doc();
    let (n, before) = (layer_count(&s), past(&s));
    let r = s.execute(CMD, rect(INSIDE)).unwrap();
    assert!(!flag(&r, "object") && !flag(&r, "created"), "{r}");
    assert_eq!(layer_count(&s), n, "no layer is made for nothing");
    assert_eq!(past(&s), before + 1);
    assert_eq!(undo_label(&s), Some(STROKE_LABEL), "named \"Adjustment Brush\" even with a pixel layer active");
}

#[test]
fn a_rectangle_outside_the_document_finds_nothing() {
    let mut s = doc();
    let n = layer_count(&s);
    let r = s.execute(CMD, rect([400.0, 300.0, 80.0, 60.0])).unwrap();
    assert!(!flag(&r, "object"), "{r}");
    assert_eq!(layer_count(&s), n);
}

#[test]
fn malformed_rects_and_a_point_with_a_rect_are_errors_that_change_nothing() {
    let mut s = doc();
    let (n, before) = (layer_count(&s), past(&s));
    for bad in [json!([1, 2, 3]), json!("x"), json!([0, 0, f64::MAX, "w"]), json!([0, 0, 10, 10, 5])] {
        let mut p = rect(AROUND);
        p["rect"] = bad.clone();
        assert!(s.execute(CMD, p).is_err(), "{bad} is refused");
    }
    let mut both = rect(AROUND);
    both["point"] = json!([250, 120]);
    assert!(s.execute(CMD, both).is_err(), "a point and a rect together are refused");
    assert_eq!((layer_count(&s), past(&s)), (n, before), "nothing changed");
}

#[test]
fn indexed_color_still_refuses_the_rectangle() {
    let mut s = doc();
    s.execute("layer.flattenImage", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none"})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Indexed);
    let (n, before) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, rect(AROUND)).unwrap_err().to_string();
    assert!(e.contains(INDEXED_ALERT), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, before));
}

#[test]
fn a_fractional_rectangle_finds_the_same_object_as_its_whole_pixel_neighbour() {
    // The shell sends document points as they come, fractions included.
    let mut s = doc();
    s.execute(CMD, rect(AROUND)).unwrap();
    let whole = mask(&s);
    let mut s = doc();
    let r = s.execute(CMD, rect([180.4, 60.6, 139.3, 118.7])).unwrap();
    assert!(flag(&r, "object"), "{r}");
    assert!(mask(&s) == whole, "the same square");
}

#[test]
fn a_rectangle_over_the_canvas_edge_still_finds_the_object_inside() {
    let mut s = doc();
    // From above and right of the canvas down around the square.
    let r = s.execute(CMD, rect([180.0, -50.0, 200.0, 230.0])).unwrap();
    assert!(flag(&r, "object"), "{r}");
    let wrong = off_the_square(&mask(&s));
    assert!(wrong.is_empty(), "the mask is the square: {:?}", &wrong[..wrong.len().min(8)]);
}

#[test]
fn a_rectangle_without_area_finds_nothing_in_one_state() {
    let mut s = doc();
    let (n, before) = (layer_count(&s), past(&s));
    for r in [[250.0, 120.0, 0.0, 0.0], [250.0, 120.0, 60.0, 0.0]] {
        let out = s.execute(CMD, rect(r)).unwrap();
        assert!(!flag(&out, "object"), "{r:?}: {out}");
        assert_eq!(out.get("message").and_then(Value::as_str), Some(NO_OBJECT_ALERT));
    }
    assert_eq!(layer_count(&s), n);
    assert_eq!(past(&s), before + 2, "one state each");
}
