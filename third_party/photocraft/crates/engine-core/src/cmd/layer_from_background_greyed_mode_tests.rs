//! #18167: `layer.new.layerFromBackground` with a blend mode greyed in the document. The desktop app asks about it with
//! the reduced New Layer dialog in Grayscale and Lab documents (`layer_from_background_greyed_mode`); headless the
//! command refuses it, naming the mode, and leaves the Background as it was. A valid mode converts at once.

use photocraft_doc::BlendMode;
use serde_json::json;

use super::layer_from_background_greyed_mode as asks;
use crate::Session;

const CMD: &str = "layer.new.layerFromBackground";

fn document(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8, "mode": mode, "depth": depth})).unwrap();
    assert!(s.active().unwrap().doc.background().is_some(), "the fixture starts with a Background");
    s
}

#[test]
fn the_desktop_asks_about_exactly_the_modes_greyed_in_grayscale_and_lab() {
    for (mode, depth) in [("grayscale", 8), ("grayscale", 16), ("grayscale", 32), ("lab", 8), ("lab", 16)] {
        let s = document(mode, depth);
        let doc = &s.active().unwrap().doc;
        let greyed = crate::new_layer::greyed_modes(doc);
        assert!(!greyed.is_empty(), "{mode} {depth} greys modes");
        for m in BlendMode::LAYER_MODES {
            let asked = asks(doc, &json!({"mode": m.label(), "opacity": 0.4}));
            assert_eq!(asked, greyed.contains(&m).then_some(m), "{mode} {depth}: {}", m.label());
        }
    }
}

#[test]
fn documents_it_was_not_measured_in_keep_the_refusal() {
    // CMYK greys nothing; RGB 32-bit greys modes, but its scripted conversion was not measured, so it keeps the error.
    for (mode, depth) in [("cmyk", 8), ("rgb", 8), ("rgb", 32)] {
        let s = document(mode, depth);
        let doc = &s.active().unwrap().doc;
        for m in BlendMode::LAYER_MODES {
            assert_eq!(asks(doc, &json!({"mode": m.label()})), None, "{mode} {depth}: {}", m.label());
        }
    }
    let mut rgb32 = document("rgb", 32);
    assert!(rgb32.execute(CMD, json!({"mode": "Screen"})).is_err(), "RGB 32-bit still refuses Screen");
}

#[test]
fn params_the_command_refuses_anyway_are_left_to_its_error() {
    let s = document("grayscale", 8);
    let doc = &s.active().unwrap().doc;
    assert_eq!(asks(doc, &json!({"mode": "Hue", "color": "plaid"})), None, "a bad colour");
    assert_eq!(asks(doc, &json!({"mode": "Huee"})), None, "an unknown mode");
    assert_eq!(asks(doc, &json!({"opacity": 0.4})), None, "no mode");
}

#[test]
fn headless_a_greyed_mode_is_refused_by_name_and_nothing_changes() {
    for (mode, depth, blend) in [("grayscale", 8, "Luminosity"), ("grayscale", 32, "Hard Mix"), ("lab", 8, "Darken"), ("lab", 16, "Divide")] {
        let mut s = document(mode, depth);
        let (steps, bg) = {
            let st = s.active().unwrap();
            (st.history.past_len(), st.doc.background().unwrap().clone())
        };
        let err = s.execute(CMD, json!({"mode": blend, "name": "Base", "opacity": 0.4})).unwrap_err().to_string();
        assert!(err.contains(blend), "{mode} {depth}: the error names the mode: {err}");
        let st = s.active().unwrap();
        let kept = st.doc.background().expect("the Background stays");
        assert_eq!((kept.name.as_str(), kept.blend, kept.opacity), (bg.name.as_str(), bg.blend, bg.opacity), "{mode} {depth}");
        assert_eq!(st.history.past_len(), steps, "{mode} {depth}: no History step");
    }
}

#[test]
fn a_valid_mode_converts_without_asking() {
    for (mode, blend) in [("grayscale", BlendMode::Multiply), ("lab", BlendMode::Screen)] {
        let mut s = document(mode, 8);
        let p = json!({"mode": blend.label(), "opacity": 0.4});
        assert_eq!(asks(&s.active().unwrap().doc, &p), None, "{mode}");
        s.execute(CMD, p).unwrap();
        let st = s.active().unwrap();
        assert!(st.doc.background().is_none(), "{mode}: converted");
        let l = st.doc.layers.first().unwrap();
        assert_eq!(l.blend, blend, "{mode}");
        assert!((l.opacity - 0.4).abs() < 1e-6, "{mode}: {}", l.opacity);
    }
}
