//! #17678: a turned crop in a Bitmap document.
//!
//! Measured in the reference application: in a Bitmap document a crop at any angle other than 0 (a
//! part or the whole canvas, Delete Cropped Pixels on or off) is refused with Image Rotation ›
//! Arbitrary's alert, and nothing changes. An upright crop still crops there, and a turned crop in
//! any other mode keeps what it does today.

use std::sync::Arc;

use super::*;

const CROP: &str = "image.crop";
const ARBITRARY: &str = "image.rotation.arbitrary";

/// A `w x h` document in `mode` with a white Background.
fn doc_in(mode: &str, w: u32, h: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": h, "mode": mode, "background": "white"})).unwrap();
    s
}

/// A Bitmap document as Image › Mode › Bitmap leaves one, with a black 8 x 8 block at the top-left.
fn bitmap(w: u32, h: u32) -> Session {
    let mut s = doc_in("grayscale", w, h);
    s.execute("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
    assert_eq!(doc_of(&s).mode, ColorMode::Bitmap, "the conversion made it a Bitmap document");
    s.edit("setup", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        surf.fill_rect(Rect::new(0, 0, 8, 8), &vec![0.0; surf.channels()]);
        Ok(())
    })
    .unwrap();
    s
}

fn doc_of(s: &Session) -> Arc<Document> {
    s.active().unwrap().doc.clone()
}

fn steps(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn size_of(s: &Session) -> (u32, u32) {
    let d = doc_of(s);
    (d.size.width, d.size.height)
}

/// The error Image Rotation › Arbitrary answers in this Bitmap document.
fn arbitrary_refusal(s: &mut Session) -> String {
    match s.execute(ARBITRARY, json!({"angle": 10})) {
        Err(EngineError::Disabled(_, why)) => why,
        other => panic!("Arbitrary is refused in a Bitmap document, got {other:?}"),
    }
}

#[test]
fn a_turned_crop_in_a_bitmap_document_is_refused_with_the_arbitrary_alert_and_changes_nothing() {
    let mut s = bitmap(40, 30);
    let refusal = arbitrary_refusal(&mut s);
    let part = json!({"x": 5, "y": 5, "width": 30, "height": 20});
    let whole = json!({"x": 0, "y": 0, "width": 40, "height": 30});
    for rect in [part, whole] {
        for delete in [true, false] {
            // 370 is a 10 degree turn too (mod 360).
            for angle in [10.0, -3.5, 370.0] {
                let mut p = rect.clone();
                p["angle"] = json!(angle);
                p["deleteCroppedPixels"] = json!(delete);
                let (doc, history) = (doc_of(&s), steps(&s));
                let e = s.execute(CROP, p.clone()).unwrap_err();
                assert!(matches!(&e, EngineError::Disabled(id, why) if id == CROP && *why == refusal), "{p}: the Arbitrary alert, got {e}");
                assert!(Arc::ptr_eq(&doc, &doc_of(&s)), "{p}: the document is untouched");
                assert_eq!(steps(&s), history, "{p}: no History step");
            }
        }
    }
    assert_eq!(size_of(&s), (40, 30), "the canvas keeps its size");
    assert_eq!(doc_of(&s).mode, ColorMode::Bitmap, "still a Bitmap document");
}

#[test]
fn an_upright_crop_still_crops_a_bitmap_document() {
    // Angle 0 and a whole turn (360, which is 0 mod 360) take the plain crop.
    for angle in [json!(0), json!(360), json!(null)] {
        let mut s = bitmap(40, 30);
        let history = steps(&s);
        s.execute(CROP, json!({"x": 5, "y": 5, "width": 30, "height": 20, "angle": angle}))
            .unwrap_or_else(|e| panic!("angle {angle}: an upright crop crops, got {e}"));
        assert_eq!(size_of(&s), (30, 20), "angle {angle}: cropped");
        assert_eq!(steps(&s), history + 1, "angle {angle}: one History step");
        assert_eq!(doc_of(&s).mode, ColorMode::Bitmap, "angle {angle}: still Bitmap");
    }
}

#[test]
fn a_turned_crop_in_the_other_modes_still_turns() {
    for mode in ["grayscale", "rgb"] {
        let mut s = doc_in(mode, 40, 30);
        let history = steps(&s);
        s.execute(CROP, json!({"x": 5, "y": 5, "width": 30, "height": 20, "angle": 10})).unwrap_or_else(|e| panic!("{mode}: a turned crop runs, got {e}"));
        assert_eq!(size_of(&s), (30, 20), "{mode}: turned and cropped");
        assert_eq!(steps(&s), history + 1, "{mode}: one History step");
    }
}
