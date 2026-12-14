//! #17619: `paint.adjustmentBrush` with a `"point"` — the "Choose an object" behaviour without the
//! UI. The object is the one Object Selection's non-AI finder finds at that point on the composite,
//! and the adjustment layer's mask covers it exactly: 255 inside, 0 outside, hard-edged, not scaled
//! by Opacity or Flow. Our own fixture, drawn in code: an 320 x 240 RGB/8 document with a grey
//! "Scene" layer holding a dark blue disc and an orange square.

use photocraft_doc::{ColorMode, LayerContent};
use serde_json::{Value, json};

use super::adjustment_brush_cmds::{INDEXED_ALERT, NEW_LAYER_LABEL, STROKE_LABEL};
use crate::Session;

const CMD: &str = "paint.adjustmentBrush";

/// The disc's centre and a point inside the square; the disc runs from 55..145 x 75..165.
const DISC: (f64, f64) = (100.0, 120.0);
const SQUARE: (f64, f64) = (250.0, 120.0);

/// A 320 x 240 document: a white Background and a "Scene" pixel layer — light grey 220/220/215, a
/// dark blue disc (30/50/150) centred at (100, 120) with radius 45, an orange square (240/140/30)
/// at 200..300 x 80..160.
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
        surf.fill_rect(photocraft_geom::Rect::new(200, 80, 300, 160), &orange);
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

/// The "Scene" layer's id.
fn scene_id(s: &Session) -> u64 {
    s.active().unwrap().doc.layers.iter().find(|l| l.name == "Scene").expect("the Scene layer").id.0
}

/// `s` with a pixel layer ("Scene") active.
fn scene_active(s: &mut Session) {
    let id = scene_id(s);
    s.execute("layer.select", json!({"layer": id})).unwrap();
}

fn point(x: f64, y: f64) -> Value {
    json!({"kind": "levels", "point": [x, y], "size": 100, "hardness": 0.0, "opacity": 1.0, "flow": 1.0})
}

/// A soft 40 px dab, the stroke path of the same command.
fn dab() -> Value {
    json!({"kind": "levels", "points": [[100, 120, 1.0]], "size": 40, "hardness": 0.0, "opacity": 1.0, "flow": 1.0})
}

fn active(s: &Session) -> &photocraft_doc::Layer {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap()
}

fn mask_at(s: &Session, x: i32, y: i32) -> f32 {
    active(s).mask.as_ref().expect("a layer mask").surface.sample_channel(x, y, 0) * 255.0
}

fn layer_count(s: &Session) -> usize {
    s.active().unwrap().doc.walk().len()
}

fn past(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn order(s: &Session) -> Vec<u64> {
    s.active().unwrap().doc.layers.iter().map(|l| l.id.0).collect()
}

/// A boolean of a command result, as the tests read them.
fn flag(r: &Value, key: &str) -> bool {
    r.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// The mask values of `xs` in row `y`; every one of them MUST be the reference's hard 0 or 255.
fn hard_row(s: &Session, y: i32, xs: &[i32]) -> Vec<f32> {
    let row = xs.iter().map(|&x| mask_at(s, x, y)).collect::<Vec<_>>();
    let soft = xs.iter().zip(&row).filter(|(_, v)| **v != 0.0 && **v != 255.0).map(|(x, v)| (*x, *v)).collect::<Vec<_>>();
    assert!(soft.is_empty(), "a hard-edged mask holds only 0 and 255: {soft:?}");
    row
}

#[test]
fn a_point_on_an_object_makes_a_layer_whose_mask_is_the_object() {
    let mut s = doc();
    scene_active(&mut s);
    let (n, before, scene) = (layer_count(&s), past(&s), scene_id(&s));
    let r = s.execute(CMD, point(DISC.0, DISC.1)).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (true, true), "{r} is a new layer from an object");
    assert_eq!(layer_count(&s), n + 1);
    assert_eq!(past(&s), before + 1, "one history state");
    assert_eq!(s.active().unwrap().history.undo_label(), Some(NEW_LAYER_LABEL));
    assert_eq!(active(&s).name, "Levels 1");
    assert!(matches!(active(&s).content, LayerContent::Adjustment(_)));
    let ids = order(&s);
    let i = ids.iter().position(|id| *id == active(&s).id.0).unwrap();
    assert_eq!(ids[i - 1], scene, "directly above the active layer");
    // 255 inside the disc, 0 outside it, hard-edged along the centre row.
    let row = hard_row(&s, 120, &[10, 50, 60, 100, 140, 160, 250]);
    assert_eq!((row[0], row[1]), (0.0, 0.0), "the scene beside the disc");
    assert_eq!((row[3], row[4]), (255.0, 255.0), "inside the disc");
    assert_eq!(row[6], 0.0, "the square is a different object and stays out");
    assert_eq!((s.tools.foreground, s.tools.background), ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]));
}

#[test]
fn the_object_is_found_on_the_composite_and_the_layer_lands_above_the_active_one() {
    let mut s = doc();
    let bg = s.active().unwrap().doc.layers.iter().find(|l| l.name != "Scene").expect("the Background").id.0;
    let scene = scene_id(&s);
    let (n, before) = (layer_count(&s), past(&s));
    // Background active and empty of any shape: the disc lives on the layer above it.
    s.execute("layer.select", json!({"layer": bg})).unwrap();
    let r = s.execute(CMD, point(DISC.0, DISC.1)).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (true, true), "{r}");
    assert_eq!((layer_count(&s), past(&s)), (n + 1, before + 1));
    let ids = order(&s);
    let i = ids.iter().position(|id| *id == active(&s).id.0).unwrap();
    assert_eq!((ids[i - 1], ids[i + 1]), (bg, scene), "above Background, below Scene");
    let row = hard_row(&s, 120, &[50, 100, 160]);
    assert_eq!((row[0], row[1]), (0.0, 255.0), "the disc on the layer above was applied");
}

#[test]
fn with_an_adjustment_brush_layer_active_the_object_goes_into_its_mask() {
    let mut s = doc();
    scene_active(&mut s);
    s.execute(CMD, dab()).unwrap();
    let (n, before, id) = (layer_count(&s), past(&s), active(&s).id.0);
    let r = s.execute(CMD, point(SQUARE.0, SQUARE.1)).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (false, true), "{r}");
    assert_eq!(layer_count(&s), n, "no new layer");
    assert_eq!(active(&s).id.0, id, "the same adjustment layer");
    assert_eq!(past(&s), before + 1);
    assert_eq!(s.active().unwrap().history.undo_label(), Some(STROKE_LABEL));
    let row = hard_row(&s, 120, &[210, 250, 290]);
    assert_eq!(row, [255.0, 255.0, 255.0], "the square is revealed");
    assert_eq!(mask_at(&s, 10, 10), 0.0, "outside both shapes nothing was painted");
}

#[test]
fn subtract_mode_paints_the_object_black() {
    let mut s = doc();
    scene_active(&mut s);
    s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    assert_eq!(mask_at(&s, 100, 120), 255.0, "the new adjustment layer is revealed everywhere");
    let (n, before) = (layer_count(&s), past(&s));
    let mut p = point(DISC.0, DISC.1);
    p["subtract"] = json!(true);
    let r = s.execute(CMD, p).unwrap();
    assert_eq!((flag(&r, "created"), flag(&r, "object")), (false, true), "{r}");
    assert_eq!((layer_count(&s), past(&s)), (n, before + 1));
    assert_eq!(s.active().unwrap().history.undo_label(), Some(STROKE_LABEL));
    let row = hard_row(&s, 120, &[100, 130, 20]);
    assert_eq!((row[0], row[1]), (0.0, 0.0), "the disc is hidden");
    assert_eq!(row[2], 255.0, "outside the object the mask stays revealed");
    assert_eq!((s.tools.foreground, s.tools.background), ([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]));
}

#[test]
fn opacity_and_flow_do_not_scale_the_object_mask() {
    for (opacity, flow) in [(0.5, 0.5), (0.9, 1.0), (1.0, 0.1)] {
        let mut s = doc();
        scene_active(&mut s);
        let mut p = point(DISC.0, DISC.1);
        p["opacity"] = json!(opacity);
        p["flow"] = json!(flow);
        s.execute(CMD, p).unwrap();
        let row = hard_row(&s, 120, &[100, 130, 20]);
        assert_eq!((row[0], row[1], row[2]), (255.0, 255.0, 0.0), "Opacity {opacity}, Flow {flow}");
    }
}

#[test]
fn a_point_with_no_object_adds_one_state_and_changes_no_mask() {
    let mut s = doc();
    scene_active(&mut s);
    s.execute(CMD, dab()).unwrap();
    let (n, before, id) = (layer_count(&s), past(&s), active(&s).id.0);
    let r = s.execute(CMD, point(10.0, 20.0)).unwrap();
    assert_eq!((flag(&r, "object"), flag(&r, "created")), (false, false), "{r}: nothing was found");
    assert_eq!((layer_count(&s), past(&s)), (n, before + 1), "one history state, no new layer");
    assert_eq!(s.active().unwrap().history.undo_label(), Some(STROKE_LABEL));
    assert_eq!(active(&s).id.0, id);
    assert!(mask_at(&s, 100, 120) > 250.0, "the dab is still there: {}", mask_at(&s, 100, 120));
    assert_eq!(mask_at(&s, 10, 20), 0.0, "nothing was painted at the point");
}

#[test]
fn a_point_outside_the_document_finds_no_object() {
    let mut s = doc();
    scene_active(&mut s);
    let (n, before) = (layer_count(&s), past(&s));
    let r = s.execute(CMD, point(400.0, 300.0)).unwrap();
    assert_eq!((flag(&r, "object"), flag(&r, "created")), (false, false), "{r}");
    assert_eq!((layer_count(&s), past(&s)), (n, before + 1));
    assert_eq!(s.active().unwrap().history.undo_label(), Some(STROKE_LABEL), "a miss records an Adjustment Brush state, never a layer one");
}

#[test]
fn a_live_selection_stays_where_it_is_on_the_point_path() {
    // The reference run had no selection. The point path leaves a live one alone instead of
    // quietly turning it into the new layer's mask, and paints only the object.
    let mut s = doc();
    scene_active(&mut s);
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 30, "height": 30})).unwrap();
    s.execute(CMD, point(DISC.0, DISC.1)).unwrap();
    assert!(s.active().unwrap().doc.selection.is_some(), "the selection is not consumed");
    let row = hard_row(&s, 120, &[100, 25]);
    assert_eq!((row[0], row[1]), (255.0, 0.0), "the mask is the object only, not its union with the selection");
}

#[test]
fn a_malformed_point_is_refused_and_changes_nothing() {
    let mut s = doc();
    scene_active(&mut s);
    let (n, before) = (layer_count(&s), past(&s));
    for bad in [json!([250.0]), json!(["a", 120.0]), json!({"x": 1}), json!("100,120")] {
        let mut p = point(100.0, 120.0);
        p["point"] = bad.clone();
        let e = s.execute(CMD, p).unwrap_err().to_string();
        assert!(e.contains("point"), "{bad} should name `point` in: {e}");
    }
    assert_eq!((layer_count(&s), past(&s)), (n, before), "nothing ran");
}

#[test]
fn a_stroke_without_a_point_keeps_the_soft_dab() {
    // Neighbour guard: the brush path of the same command is untouched.
    let mut s = doc();
    scene_active(&mut s);
    let r = s.execute(CMD, json!({"kind": "levels", "points": [[100, 120, 1.0]], "size": 100, "hardness": 0.0, "opacity": 1.0, "flow": 1.0})).unwrap();
    assert_eq!((flag(&r, "created"), r.get("object").is_some()), (true, false), "no `object` key without a point");
    let row: Vec<f32> = [60, 95, 100, 105, 175].iter().map(|&x| mask_at(&s, x, 120)).collect();
    assert!(row[2] > 250.0 && row[4] < 10.0 && row.iter().any(|&v| v > 0.5 && v < 254.5), "soft falloff, not a hard edge: {row:?}");
}

#[test]
fn indexed_color_still_refuses_the_point() {
    let mut s = doc();
    scene_active(&mut s);
    s.execute("layer.flattenImage", json!({})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none"})).unwrap();
    let (n, before) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, point(DISC.0, DISC.1)).unwrap_err().to_string();
    assert!(e.contains(INDEXED_ALERT), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, before));
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Indexed);
}
