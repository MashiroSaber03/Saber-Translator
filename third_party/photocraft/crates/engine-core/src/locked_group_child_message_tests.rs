//! #20890: an edit refused because a group or artboard around the layer has Lock all says that
//! its group is locked; a layer with its own Lock all is still named. Neither changes pixels or
//! adds a history state.

use photocraft_doc::LayerId;
use serde_json::{Value, json};

use crate::commands::GROUP_LOCKED;
use crate::{EngineError, Session};

const LAYER_MESSAGE: &str = "Could not complete your request because the layer \"Layer 1\" is locked";

fn id(v: Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// The history length, and the pixels and mask of `layer`.
fn snapshot(s: &Session, layer: LayerId) -> (usize, photocraft_raster::Surface, photocraft_raster::Surface) {
    let d = s.active().unwrap();
    let l = d.doc.layer(layer).unwrap();
    (d.history.entries().len(), l.surface().unwrap().clone(), l.mask.as_ref().unwrap().surface.clone())
}

/// Run the pixel and mask edits on `layer`, each expecting `message`, and check that neither
/// changed the layer or the history.
fn refused_with(s: &mut Session, layer: LayerId, message: &str) {
    s.execute("layer.select", json!({"layer": layer.0})).unwrap();
    let before = snapshot(s, layer);
    for (cmd, p) in [("image.adjustments.invert", json!({})), ("image.adjustments.invert", json!({"target": "mask"}))] {
        let r = s.execute(cmd, p.clone());
        assert!(matches!(&r, Err(EngineError::Other(m)) if m == message), "{cmd} {p}: {r:?}");
        assert!(snapshot(s, layer) == before, "{cmd} {p}: the refused edit changed the layer or the history");
    }
}

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
    s
}

#[test]
fn a_layer_in_a_locked_group_or_artboard_is_refused_because_its_group_is_locked() {
    for container in ["group", "artboard"] {
        let mut s = session();
        let a = id(s.execute("layer.new.layer", json!({"name": "Layer 1"})).unwrap());
        s.execute("layer.layerMask.revealAll", json!({})).unwrap();
        let g = if container == "group" {
            id(s.execute("layer.new.groupFromLayers", json!({})).unwrap())
        } else {
            id(s.execute("layer.new.artboardFromLayers", json!({"name": "Board"})).unwrap())
        };
        s.execute("layer.setProps", json!({"layer": g.0, "locked": true})).unwrap();
        let own = s.active().unwrap().doc.layer(a).unwrap().locks;
        assert!(!own.all && !own.pixels, "{container}: the layer has no lock of its own");
        refused_with(&mut s, a, GROUP_LOCKED);
    }
}

#[test]
fn a_layer_with_its_own_lock_all_is_still_named() {
    let mut s = session();
    let a = id(s.execute("layer.new.layer", json!({"name": "Layer 1"})).unwrap());
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("layer.setProps", json!({"layer": a.0, "locked": true})).unwrap();
    refused_with(&mut s, a, LAYER_MESSAGE);

    // Its own lock still names it inside a locked group.
    let g = id(s.execute("layer.new.groupFromLayers", json!({})).unwrap());
    s.execute("layer.setProps", json!({"layer": g.0, "locked": true})).unwrap();
    refused_with(&mut s, a, LAYER_MESSAGE);
}
