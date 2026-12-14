//! #17476: Edit › Fill in Indexed Color and Bitmap documents takes only the modes their Mode list enables (Threshold,
//! which is Normal there, and Dissolve; Bitmap also Darken and Lighten), refuses the Contents those documents grey and,
//! in Indexed Color, a pattern made in another colour mode. A refusal leaves the document and History unchanged. RGB,
//! CMYK, Lab and Grayscale keep their lists.

use serde_json::{Value, json};

use photocraft_color::SampleType;

use super::*;

/// A white 16×12 Indexed Color document with a 8×6 selection.
fn indexed() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 12, "background": "white"})).unwrap();
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Indexed);
    s.execute("select.rect", json!({"x": 4, "y": 3, "width": 8, "height": 6})).unwrap();
    s
}

/// A white 16×12 Bitmap document with a 8×6 selection.
fn bitmap() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 12, "mode": "bitmap", "depth": 1, "background": "white"})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Bitmap);
    s.execute("select.rect", json!({"x": 4, "y": 3, "width": 8, "height": 6})).unwrap();
    s
}

fn session(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 12, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s
}

/// The `edit.fill` error for `params`; the document and History must be as before.
fn refused(s: &mut Session, params: Value) -> String {
    let (doc, steps) = (s.active().unwrap().doc.clone(), s.active().unwrap().history.past_len());
    let err = s.execute(CMD, params.clone()).expect_err(&format!("{params} is refused")).to_string();
    assert!(std::sync::Arc::ptr_eq(&doc, &s.active().unwrap().doc), "{params}: document unchanged");
    assert_eq!(s.active().unwrap().history.past_len(), steps, "{params}: no history state");
    err
}

/// The active layer's pixels after `params` filled `s`.
fn filled(mut s: Session, params: Value) -> Vec<f32> {
    let steps = s.active().unwrap().history.past_len();
    s.execute(CMD, params.clone()).unwrap_or_else(|e| panic!("{params}: {e}"));
    let st = s.active().unwrap();
    assert_eq!(st.history.past_len(), steps + 1, "{params}: one Fill state");
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(st.doc.bounds())
}

fn enabled(doc: ColorMode, depth: SampleType) -> Vec<&'static str> {
    let greyed = greyed_modes(doc, depth);
    BlendMode::LAYER_MODES.iter().filter(|m| !greyed.contains(m)).map(|m| m.label()).collect()
}

#[test]
fn only_the_measured_modes_stay_enabled() {
    assert_eq!(enabled(ColorMode::Indexed, SampleType::U8), ["Normal", "Dissolve"]);
    let s = bitmap();
    let doc = &s.active().unwrap().doc;
    assert_eq!(enabled(doc.mode, doc.depth), ["Normal", "Dissolve", "Darken", "Lighten"]);
}

#[test]
fn threshold_is_normal_in_indexed_and_bitmap() {
    for make in [indexed as fn() -> Session, bitmap] {
        let normal = filled(make(), json!({"contents": "black", "mode": "normal"}));
        let threshold = filled(make(), json!({"contents": "black", "mode": "Threshold"}));
        assert_eq!(normal, threshold);
        assert_ne!(normal, filled(make(), json!({"contents": "white", "mode": "threshold"})), "the fill painted");
    }
    for make in [indexed as fn() -> Session, bitmap] {
        filled(make(), json!({"contents": "black", "mode": "dissolve"}));
    }
    for mode in ["darken", "lighten"] {
        filled(bitmap(), json!({"contents": "black", "mode": mode}));
    }
}

#[test]
fn greyed_modes_are_refused() {
    for mode in ["multiply", "difference", "color", "darken", "lighten", "luminosity"] {
        let err = refused(&mut indexed(), json!({"contents": "black", "mode": mode}));
        assert!(err.contains("Indexed Color"), "{mode}: {err}");
    }
    for mode in ["multiply", "screen", "color", "hue"] {
        let err = refused(&mut bitmap(), json!({"contents": "black", "mode": mode}));
        assert!(err.contains("Bitmap"), "{mode}: {err}");
    }
}

#[test]
fn greyed_contents_are_refused() {
    for contents in ["contentAware", "history"] {
        refused(&mut indexed(), json!({"contents": contents}));
        refused(&mut bitmap(), json!({"contents": contents}));
    }
    refused(&mut bitmap(), json!({"contents": "gray"}));
    // 50% Gray still fills an Indexed Color document.
    filled(indexed(), json!({"contents": "gray"}));
}

#[test]
fn an_indexed_document_refuses_a_pattern_from_another_colour_mode() {
    let mut s = indexed();
    let err = refused(&mut s, json!({"contents": "pattern"}));
    assert_eq!(err, PATTERN_MODE_REFUSAL);
}

#[test]
fn an_indexed_document_keeps_filling_with_its_own_pattern() {
    let mut s = indexed();
    let r = s.execute("edit.definePattern", json!({"name": "Indexed"})).unwrap();
    let id = r["pattern"].as_str().unwrap().to_string();
    filled(s, json!({"contents": "pattern", "pattern": id}));
}

#[test]
fn other_colour_modes_keep_their_lists() {
    for (mode, depth) in [("rgb", 8), ("rgb", 16), ("cmyk", 8), ("lab", 8), ("grayscale", 8)] {
        let mut s = session(mode, depth);
        let err = s.execute(CMD, json!({"contents": "black", "mode": "threshold"})).unwrap_err().to_string();
        assert!(err.contains("unknown blend mode"), "{mode} {depth}: {err}");
        assert!(greyed_contents(s.active().unwrap().doc.mode).is_empty(), "{mode} {depth}");
        assert!(!normal_is_threshold(s.active().unwrap().doc.mode), "{mode} {depth}");
        s.execute(CMD, json!({"contents": "gray", "mode": "multiply"})).unwrap_or_else(|e| panic!("{mode} {depth}: {e}"));
        s.execute(CMD, json!({"contents": "pattern"})).unwrap_or_else(|e| panic!("{mode} {depth}: {e}"));
    }
}
