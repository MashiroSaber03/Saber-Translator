//! Tests of `select.brush`, the Selection Brush's stroke (#20337). Reference values measured in
//! the reference application on an 800 x 600 RGB document.

use photocraft_doc::ColorMode;
use serde_json::{Value, json};

use super::selection_brush_cmds::{BITMAP_REFUSAL, LABEL};
use crate::Session;

const CMD: &str = "select.brush";

fn doc() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    s
}

/// The selection value (0..255) at a pixel; 0 without a selection.
fn at(s: &Session, x: i32, y: i32) -> i32 {
    s.active().unwrap().doc.selection.as_ref().map_or(0, |m| (m.sample_channel(x, y, 0) * 255.0).round() as i32)
}

/// The selection's bounds as [x0, y0, x1, y1].
fn bounds(s: &Session) -> [i32; 4] {
    let r = s.active().unwrap().doc.selection.as_ref().expect("a selection").content_bounds();
    [r.x0, r.y0, r.x1, r.y1]
}

fn past(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn near(got: i32, want: i32, margin: i32) -> bool {
    (got - want).abs() <= margin
}

fn assert_bounds(got: [i32; 4], want: [i32; 4]) {
    assert!(got.iter().zip(want).all(|(g, w)| near(*g, w, 1)), "bounds {got:?}, measured {want:?}");
}

fn assert_profile(got: &[i32], want: &[i32], margin: i32, what: &str) {
    assert!(got.iter().zip(want).all(|(g, w)| near(*g, *w, margin)), "{what}: {got:?}, measured {want:?}");
}

/// The soft (Hardness 0) tip is the Brush tool's round tip, whose shoulder is about 2 % wider than
/// this measurement at Size 100: its values sit up to 4 units off on the steep part and in the
/// faint tail. Hard tips, opacity and the compositing match within the measured margins.
const SOFT_MARGIN: i32 = 4;

fn stroke(s: &mut Session, p: Value) -> Value {
    s.execute(CMD, p).unwrap()
}

#[test]
fn hard_click_is_a_disc_clipped_at_the_canvas() {
    let mut s = doc();
    stroke(&mut s, json!({"points": [[600, 500]], "size": 200, "hardness": 100}));
    assert_bounds(bounds(&s), [498, 398, 702, 600]);
    let sel = s.active().unwrap().doc.selection.as_ref().unwrap();
    let px = sel.to_interleaved(photocraft_geom::Rect::new(0, 0, 800, 600));
    let full = px.iter().filter(|&&v| v == 255).count() as i32;
    let partial = px.iter().filter(|&&v| v > 0 && v < 255).count() as i32;
    // About 30 300 fully and 2 100 partly selected pixels: an anti-aliased rim about 2 px wide.
    assert!(near(full, 30_300, 400), "fully selected {full}");
    assert!(near(partial, 2_100, 500), "partly selected {partial}");

    let mut s = doc();
    stroke(&mut s, json!({"points": [[200, 500]], "size": 100, "hardness": 100}));
    assert_bounds(bounds(&s), [149, 449, 252, 552]);
}

#[test]
fn soft_click_follows_the_brush_tools_soft_tip() {
    let mut s = doc();
    // The measured box is centred on (600, 501): the click landed there.
    stroke(&mut s, json!({"points": [[600, 501]], "size": 100, "hardness": 0}));
    assert_bounds(bounds(&s), [520, 421, 680, 581]);
    let got: Vec<i32> = (0..17).map(|i| at(&s, 600 + 5 * i, 501)).collect();
    assert_profile(&got, &[255, 247, 228, 202, 170, 138, 106, 78, 55, 37, 23, 14, 9, 5, 2, 1, 0], SOFT_MARGIN, "soft dab every 5 px");
    // It reaches past the nominal 50 px radius.
    assert!(at(&s, 660, 501) > 0);
}

#[test]
fn dabs_build_up_and_opacity_applies_once_per_stroke() {
    let across = |s: &Session, x: i32| -> Vec<i32> { (0..9).map(|i| at(s, x, 300 + 10 * i)).collect() };
    let mut s = doc();
    stroke(&mut s, json!({"points": [[200, 300], [600, 300]], "size": 100, "hardness": 0, "opacity": 100}));
    assert_profile(&across(&s, 400), &[255, 255, 254, 240, 190, 109, 46, 12, 0], SOFT_MARGIN, "soft drag at x 400");
    assert_profile(&across(&s, 200), &[255, 255, 246, 214, 141, 74, 28, 9, 0], SOFT_MARGIN, "soft drag at its start");
    // A maximum of the dabs would give only 255 228 170 106 55 23 9 2 0: the dabs build up.
    assert!(at(&s, 400, 320) > 170 + 50 && at(&s, 400, 330) > 106 + 50, "build-up across the stroke");

    let mut s = doc();
    stroke(&mut s, json!({"points": [[200, 300], [600, 300]], "size": 100, "hardness": 0, "opacity": 50}));
    assert_profile(&across(&s, 400), &[128, 128, 127, 121, 95, 55, 23, 6, 0], SOFT_MARGIN / 2, "Opacity 50 soft drag at x 400");
    let sel = s.active().unwrap().doc.selection.as_ref().unwrap();
    assert!(sel.to_interleaved(photocraft_geom::Rect::new(0, 0, 800, 600)).iter().all(|&v| v <= 128), "Opacity 50 never exceeds 128");
}

#[test]
fn flat_half_opacity_stroke_is_exactly_128_without_noise() {
    let mut s = doc();
    stroke(&mut s, json!({"points": [[200, 300], [600, 300]], "size": 100, "hardness": 100, "opacity": 50}));
    let core = s.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(photocraft_geom::Rect::new(200, 270, 600, 330));
    assert!(core.iter().all(|&v| v == 128), "core values {:?}", core.iter().copied().collect::<std::collections::BTreeSet<_>>());
}

/// Half-way values round up although the opacity reaches the stroke as an f32 (0.7 is a hair
/// below): Opacity 70 over nothing is 178.5, so 179, and so is 255 less Opacity 30.
#[test]
fn half_way_values_round_up_at_every_opacity() {
    let mut s = doc();
    stroke(&mut s, json!({"points": [[200, 300], [600, 300]], "size": 100, "opacity": 70}));
    assert_eq!(at(&s, 400, 300), 179, "Opacity 70 Add over nothing");
    s.execute("select.all", json!({})).unwrap();
    stroke(&mut s, json!({"points": [[200, 300], [600, 300]], "size": 100, "opacity": 30, "mode": "subtract"}));
    assert_eq!(at(&s, 400, 300), 179, "Opacity 30 Subtract from 255");
}

/// A closed stroke whose edge crosses the canvas where the tip's step caps let it paint no dab
/// still fills only its inside there, not the whole square around a sample inside.
#[test]
fn a_huge_closed_stroke_fills_only_its_inside_on_the_canvas() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 256, "height": 256, "background": "white"})).unwrap();
    let triangle = [[-600000, -600000], [600000, 600001], [600000, -600000], [-600000, -600000]];
    stroke(&mut s, json!({"points": triangle, "size": 1}));
    assert_eq!(at(&s, 200, 10), 255, "inside the triangle");
    assert_eq!(at(&s, 10, 200), 0, "across its edge, outside");
}

#[test]
fn strokes_composite_over_the_selection() {
    let mut s = doc();
    let click = json!({"points": [[200, 500]], "size": 100, "hardness": 100, "opacity": 50});
    stroke(&mut s, click.clone());
    assert_eq!(at(&s, 200, 500), 128);
    stroke(&mut s, click);
    assert_eq!(at(&s, 200, 500), 192);
    stroke(&mut s, json!({"points": [[190, 500], [210, 500]], "size": 100, "hardness": 100, "opacity": 50}));
    assert_eq!(at(&s, 200, 500), 224);
}

#[test]
fn subtract_removes_the_brush_shape_and_can_leave_no_selection() {
    let mut s = doc();
    s.execute("select.rect", json!({"x": 100, "y": 100, "width": 400, "height": 300})).unwrap();
    stroke(&mut s, json!({"points": [[300, 250]], "size": 100, "mode": "subtract"}));
    assert_eq!(at(&s, 300, 250), 0, "under the brush");
    assert_eq!(at(&s, 300, 330), 255, "past the brush, inside the rectangle");
    assert_eq!(at(&s, 120, 120), 255);

    let mut s = doc();
    stroke(&mut s, json!({"points": [[300, 300]], "size": 50}));
    stroke(&mut s, json!({"points": [[300, 300]], "size": 200, "mode": "subtract"}));
    assert!(s.active().unwrap().doc.selection.is_none(), "removing everything leaves no selection");
}

#[test]
fn defaults_are_a_200_px_hard_full_add_stroke() {
    let mut s = doc();
    stroke(&mut s, json!({"points": [[400, 300]]}));
    let [x0, _, x1, _] = bounds(&s);
    assert!(near(x1 - x0, 202, 3), "a 200 px tip, width {}", x1 - x0);
    assert_eq!(at(&s, 400, 300), 255);
    assert_eq!(at(&s, 480, 300), 255, "hard");
}

#[test]
fn bad_params_are_refused_without_a_history_step() {
    let mut s = doc();
    let before = past(&s);
    for p in [
        json!({}),
        json!({"points": []}),
        json!({"points": [["a", 1]]}),
        json!({"points": [[1]]}),
        json!({"points": [[1e300, 0]]}),
        json!({"points": [[1, 1]], "size": 0}),
        json!({"points": [[1, 1]], "size": 5001}),
        json!({"points": [[1, 1]], "hardness": -1}),
        json!({"points": [[1, 1]], "hardness": 101}),
        json!({"points": [[1, 1]], "opacity": 0}),
        json!({"points": [[1, 1]], "opacity": "50"}),
        json!({"points": [[1, 1]], "mode": "replace"}),
        json!({"points": [[1, 1]], "mode": true}),
        json!([1, 2]),
    ] {
        assert!(s.execute(CMD, p.clone()).is_err(), "{p} should be refused");
    }
    assert_eq!(past(&s), before);
    assert!(s.active().unwrap().doc.selection.is_none());
}

#[test]
fn no_document_is_refused() {
    let mut s = crate::session();
    assert!(s.execute(CMD, json!({"points": [[1, 1]]})).is_err());
}

/// A change to the active layer before the stroke.
type Tweak = fn(&mut photocraft_doc::Layer);

#[test]
fn result_never_depends_on_the_image_or_layer() {
    let reference = {
        let mut s = doc();
        stroke(&mut s, json!({"points": [[200, 300], [500, 350]], "size": 120, "hardness": 40, "opacity": 70}));
        s.active().unwrap().doc.selection.clone().unwrap()
    };
    let area = photocraft_geom::Rect::new(0, 0, 800, 600);
    let want = reference.to_interleaved(area);
    // Background active (the new document's), then locked and hidden layers.
    let setups: &[(&str, Option<Tweak>)] = &[
        ("", None),
        ("image.mode.bits16", None),
        ("image.mode.bits32", None),
        ("image.mode.cmyk", None),
        ("image.mode.lab", None),
        ("image.mode.grayscale", None),
        ("image.mode.indexedColor", None),
        ("layer.new.layer", Some(|l| l.locks.all = true)),
        ("layer.new.layer", Some(|l| l.visible = false)),
    ];
    for (cmd, tweak) in setups {
        let mut s = doc();
        if !cmd.is_empty() {
            s.execute(cmd, json!({})).unwrap_or_else(|e| panic!("{cmd}: {e}"));
        }
        if let Some(tweak) = tweak {
            s.edit("setup", |doc, active| {
                tweak(doc.layer_mut(active.expect("an active layer")).expect("the active layer"));
                Ok(())
            })
            .unwrap();
        }
        stroke(&mut s, json!({"points": [[200, 300], [500, 350]], "size": 120, "hardness": 40, "opacity": 70}));
        let got = s.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(area);
        assert!(got == want, "different selection after {cmd} {}", tweak.is_some());
    }
}

#[test]
fn bitmap_is_refused_and_nothing_changes() {
    let mut s = doc();
    s.execute("image.mode.grayscale", json!({})).unwrap();
    s.execute("image.mode.bitmap", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Bitmap);
    let before = past(&s);
    let err = s.execute(CMD, json!({"points": [[100, 100]]})).unwrap_err().to_string();
    assert!(err.contains(BITMAP_REFUSAL), "{err}");
    assert_eq!(past(&s), before);
    assert!(s.active().unwrap().doc.selection.is_none());
}

#[test]
fn one_history_step_per_stroke_and_undo_restores_exactly() {
    let mut s = doc();
    s.execute("select.rect", json!({"x": 100, "y": 100, "width": 300, "height": 200})).unwrap();
    stroke(&mut s, json!({"points": [[100, 100]], "size": 90, "hardness": 0, "opacity": 40, "mode": "subtract"}));
    let area = photocraft_geom::Rect::new(0, 0, 800, 600);
    let before = s.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(area);
    let steps = past(&s);
    stroke(&mut s, json!({"points": [[300, 200], [600, 400]], "size": 80, "hardness": 30, "opacity": 60}));
    assert_eq!(past(&s), steps + 1);
    assert_eq!(s.active().unwrap().history.undo_label(), Some(LABEL));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(area) == before);
}

#[test]
fn a_stroke_that_changes_nothing_adds_no_step() {
    let mut s = doc();
    let steps = past(&s);
    let r = stroke(&mut s, json!({"points": [[300, 300]], "mode": "subtract"}));
    assert_eq!(r["changed"], false);
    let r = stroke(&mut s, json!({"points": [[-500, -500], [-400, -900]], "size": 100}));
    assert_eq!(r["changed"], false);
    assert_eq!(past(&s), steps);
    s.execute("select.all", json!({})).unwrap();
    let steps = past(&s);
    assert_eq!(stroke(&mut s, json!({"points": [[300, 300]]}))["changed"], false, "adding to a full selection");
    assert_eq!(past(&s), steps);
}
