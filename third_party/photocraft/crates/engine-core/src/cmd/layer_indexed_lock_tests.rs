//! An Indexed Color document takes no layer locks: `layer.setProps` refuses them and changes nothing (#17606).

use std::sync::Arc;

use serde_json::json;

use crate::{EngineError, Session};

/// A session with an 8 x 8 transparent document in `mode` ("indexed" from RGB, as Image > Mode does), its one
/// layer active.
fn document(mode: &str) -> Session {
    let mut s = crate::session();
    let made = if mode == "indexed" { "rgb" } else { mode };
    s.execute("file.new", json!({"width": 8, "height": 8, "mode": made, "background": "transparent"})).unwrap();
    if mode == "indexed" {
        s.execute("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": true})).unwrap();
    }
    s
}

#[test]
fn layer_locks_are_refused_in_an_indexed_document_and_change_nothing() {
    let mut s = document("indexed");
    let layer = s.active().unwrap().active_layer.unwrap();
    let (doc, history) = (s.active().unwrap().doc.clone(), s.active().unwrap().history.past_len());
    for params in [
        json!({"layer": layer.0, "locks": {"transparency": true}}),
        json!({"layer": layer.0, "locks": {"position": true}}),
        json!({"layer": layer.0, "locked": true}),
        json!({"layer": layer.0, "name": "Renamed", "locks": {"pixels": true}}),
    ] {
        let result = s.execute("layer.setProps", params.clone());
        assert!(matches!(result, Err(EngineError::Disabled(..))), "{params}: {result:?}");
        let after = s.active().unwrap();
        assert!(Arc::ptr_eq(&after.doc, &doc), "{params}: the document is unchanged");
        assert_eq!(after.history.past_len(), history, "{params}: no history state");
    }
    // Properties other than the locks still apply.
    s.execute("layer.setProps", json!({"layer": layer.0, "name": "Renamed"})).unwrap();
}

#[test]
fn layer_locks_still_apply_in_the_other_colour_modes() {
    for mode in ["rgb", "grayscale", "cmyk", "lab"] {
        let mut s = document(mode);
        let layer = s.active().unwrap().active_layer.unwrap();
        s.execute("layer.setProps", json!({"layer": layer.0, "locks": {"transparency": true}})).unwrap_or_else(|e| panic!("{mode}: {e:?}"));
        let locked = s.active().unwrap().doc.layer(layer).unwrap().locks.transparency;
        assert!(locked, "{mode}: Lock transparent pixels is set");
    }
}

/// A refused lock leaves a floating selection floating: the refusal comes before the piece drops,
/// so no Move step is added and nothing lands on the layer.
#[test]
fn a_refused_lock_leaves_a_floating_piece_floating() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": "rgb", "background": "white"})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none"})).unwrap();
    s.execute("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 8})).unwrap();
    s.execute("select.float", json!({"dx": 2, "dy": 0})).unwrap();
    let layer = s.active().unwrap().active_layer.unwrap();
    let (doc, history) = (s.active().unwrap().doc.clone(), s.active().unwrap().history.past_len());
    assert!(s.active().unwrap().floating.is_some(), "the piece floats");
    for params in [json!({"layer": layer.0, "locked": true}), json!({"locks": {"transparency": true}})] {
        let result = s.execute("layer.setProps", params.clone());
        assert!(matches!(result, Err(EngineError::Disabled(..))), "{params}: {result:?}");
        let after = s.active().unwrap();
        assert!(after.floating.is_some(), "{params}: the piece still floats");
        assert!(Arc::ptr_eq(&after.doc, &doc), "{params}: the document is unchanged");
        assert_eq!(after.history.past_len(), history, "{params}: no history state");
    }
}
