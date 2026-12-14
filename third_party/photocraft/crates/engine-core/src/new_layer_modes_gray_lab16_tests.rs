//! #18166: the New Layer modes greyed in Grayscale (8, 16 and 32-bit) and Lab 16-bit documents, measured in the
//! reference application; Fill, Stroke and Fade keep their own lists.

use photocraft_doc::BlendMode;
use serde_json::json;

use crate::Session;

const GRAY: &[&str] = &["Darker Color", "Lighter Color", "Hue", "Saturation", "Color", "Luminosity"];
const BIT_32: &[&str] = &[
    "Color Burn",
    "Linear Burn",
    "Screen",
    "Color Dodge",
    "Overlay",
    "Soft Light",
    "Hard Light",
    "Vivid Light",
    "Linear Light",
    "Pin Light",
    "Hard Mix",
    "Exclusion",
];
const LAB: &[&str] = &["Darken", "Color Burn", "Lighten", "Color Dodge", "Difference", "Exclusion", "Subtract", "Divide"];

fn document(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": depth})).unwrap();
    s
}

/// What a refused command must leave alone.
fn snapshot(s: &Session) -> (usize, usize, Option<photocraft_doc::LayerId>) {
    let st = s.active().unwrap();
    (st.doc.layers.len(), st.history.past_len(), st.active_layer)
}

fn unavailable(mode: &str, depth: u32) -> Vec<&'static str> {
    match (mode, depth) {
        ("grayscale", 32) => GRAY.iter().chain(BIT_32).copied().collect(),
        ("grayscale", _) => GRAY.to_vec(),
        ("lab", 16) => LAB.to_vec(),
        _ => Vec::new(),
    }
}

#[test]
fn grayscale_and_lab_16_grey_the_measured_modes_and_nothing_else() {
    for (mode, depth) in [("grayscale", 8), ("grayscale", 16), ("grayscale", 32), ("lab", 16), ("cmyk", 8), ("cmyk", 16), ("rgb", 8), ("rgb", 16)] {
        let s = document(mode, depth);
        let greyed = crate::new_layer::greyed_modes(&s.active().unwrap().doc);
        let expected = unavailable(mode, depth);
        for blend in BlendMode::LAYER_MODES {
            assert_eq!(greyed.contains(&blend), expected.contains(&blend.label()), "{mode} {depth}: {}", blend.label());
        }
    }
}

#[test]
fn new_layer_refuses_a_greyed_mode_and_makes_nothing() {
    for (mode, depth) in [("grayscale", 8), ("grayscale", 16), ("grayscale", 32), ("lab", 16)] {
        let mut s = document(mode, depth);
        let before = snapshot(&s);
        for blend in unavailable(mode, depth) {
            let p = json!({"mode": blend});
            let err = s.execute("layer.new.layer", p.clone()).unwrap_err().to_string();
            assert!(err.contains(blend) && err.contains("not available"), "{mode} {depth}: {err}");
            assert_eq!(s.precheck("layer.new.layer", &p).unwrap_err().to_string(), err, "{mode} {depth}: the precheck agrees");
            assert_eq!(snapshot(&s), before, "{mode} {depth}: refusing {blend} changes nothing");
        }
        // A mode the list keeps still makes its layer.
        s.execute("layer.new.layer", json!({"mode": "Multiply"})).unwrap();
        assert!(snapshot(&s).0 > before.0, "{mode} {depth}: Multiply makes a layer");
    }
}

#[test]
fn cmyk_and_rgb_8_16_make_layers_in_every_mode() {
    for (mode, depth) in [("cmyk", 8), ("cmyk", 16), ("rgb", 8), ("rgb", 16)] {
        let mut s = document(mode, depth);
        for blend in BlendMode::LAYER_MODES {
            s.execute("layer.new.layer", json!({"mode": blend.label()})).unwrap_or_else(|e| panic!("{mode} {depth}: {}: {e}", blend.label()));
        }
    }
}

#[test]
fn layer_from_background_refuses_the_same_modes() {
    for (mode, depth, blend) in [("grayscale", 16, "Hue"), ("grayscale", 32, "Screen"), ("lab", 16, "Darken")] {
        let mut s = document(mode, depth);
        let err = s.execute("layer.new.layerFromBackground", json!({"mode": blend})).unwrap_err().to_string();
        assert!(err.contains(blend) && err.contains("not available"), "{mode} {depth}: {err}");
        assert!(s.active().unwrap().doc.background().is_some(), "{mode} {depth}: the Background stays");
    }
}

#[test]
fn fill_keeps_its_own_lists() {
    // Fill, Stroke and Fade were not measured in Grayscale 16/32 or Lab 16: they keep offering these modes.
    for (mode, depth, blend) in [("grayscale", 16, BlendMode::Hue), ("grayscale", 32, BlendMode::Screen), ("lab", 16, BlendMode::Darken)] {
        let s = document(mode, depth);
        assert!(crate::pixel_fill::check_mode_available("edit.fill", &s.active().unwrap().doc, blend).is_ok(), "{mode} {depth}");
    }
}
