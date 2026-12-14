//! `layer.new.layerFromBackground` takes the New Layer dialog's values, `name`, `color`, `mode` and `opacity`
//! (#14819), with the names, values and ranges of `layer.new.layer`; without them the layer is made as before.

use photocraft_doc::{BlendMode, LabelColor, Layer};
use serde_json::{Value, json};

use crate::Session;

const CMD: &str = "layer.new.layerFromBackground";

fn document(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 4, "height": 4, "background": "white", "depth": depth})).unwrap();
    assert!(s.active().unwrap().doc.background().is_some(), "the fixture starts with a Background");
    s
}

fn bottom(s: &Session) -> &Layer {
    s.active().unwrap().doc.layers.first().unwrap()
}

#[test]
fn the_dialog_values_set_the_converted_layer_in_one_step() {
    let mut s = document(8);
    let steps = s.active().unwrap().history.past_len();
    let id = s.execute(CMD, json!({"name": "Base", "color": "red", "mode": "Multiply", "opacity": 0.5})).unwrap()["layer"].as_u64().unwrap();
    let st = s.active().unwrap();
    assert!(st.doc.background().is_none(), "the Background became a layer");
    assert_eq!(st.history.past_len(), steps + 1, "one History step");
    let l = bottom(&s);
    assert_eq!(l.id.0, id, "the converted layer stays at the bottom");
    assert_eq!((l.name.as_str(), l.label, l.blend), ("Base", LabelColor::Red, BlendMode::Multiply));
    assert!((l.opacity - 0.5).abs() < 1e-6, "{}", l.opacity);
    assert_eq!(s.active().unwrap().active_layer, Some(l.id), "and active");
}

#[test]
fn without_values_the_layer_is_made_as_before() {
    let mut plain = document(8);
    plain.execute(CMD, json!({})).unwrap();
    let mut nulls = document(8);
    nulls.execute(CMD, json!({"name": null, "color": null, "mode": null, "opacity": null})).unwrap();
    let mut empty = document(8);
    empty.execute(CMD, json!({"name": "   "})).unwrap();
    for s in [&plain, &nulls, &empty] {
        let l = bottom(s);
        assert_eq!((l.name.as_str(), l.label, l.blend, l.opacity), ("Layer 0", LabelColor::None, BlendMode::Normal, 1.0));
    }
}

#[test]
fn opacity_is_clamped_to_its_range() {
    for (given, want) in [(1.5, 1.0), (-0.05, 0.0), (0.37, 0.37)] {
        let mut s = document(8);
        s.execute(CMD, json!({"opacity": given})).unwrap();
        assert!((bottom(&s).opacity - want).abs() < 1e-6, "{given} -> {}", bottom(&s).opacity);
    }
}

/// A mode the New Layer dialog greys in the document (Screen in 32-bit) is refused, as `layer.new.layer` refuses it.
#[test]
fn a_mode_the_document_greys_is_refused() {
    let mut s = document(32);
    assert!(s.execute(CMD, json!({"mode": "Screen"})).is_err());
    assert!(s.active().unwrap().doc.background().is_some(), "nothing changed");
    s.execute(CMD, json!({"mode": "Multiply"})).unwrap();
    assert_eq!(bottom(&s).blend, BlendMode::Multiply);
}

/// Bad params are errors, never panics, and leave the Background as it is. (A NaN opacity reaches the command as
/// `null`: JSON has no NaN.)
#[test]
fn bad_params_are_errors_that_change_nothing() {
    let bad: [Value; 9] = [
        json!({"name": 3}),
        json!({"color": "plaid"}),
        json!({"color": 1}),
        json!({"mode": "Sparkle"}),
        json!({"mode": "Pass Through"}),
        json!({"mode": true}),
        json!({"opacity": "half"}),
        json!({"name": ["Base"]}),
        json!({"opacity": [0.5]}),
    ];
    for p in bad {
        let mut s = document(8);
        let steps = s.active().unwrap().history.past_len();
        assert!(s.execute(CMD, p.clone()).is_err(), "{p}");
        let st = s.active().unwrap();
        assert!(st.doc.background().is_some(), "{p}: the Background stays");
        assert_eq!(st.history.past_len(), steps, "{p}: no History step");
    }
}
