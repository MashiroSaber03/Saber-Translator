//! #20831: a pixel layer locked on its own (Lock All or lock pixels) takes no Content-Aware Fill at
//! all — Current Layer, New Layer and Duplicate Layer alike — as the reference application refuses
//! all three. A group's lock keeps its own rule: only the new layer is refused there (#20789).

use super::*;

/// A 64 x 48 document with a striped Background and a selection over a red blob.
fn caf_session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48, "depth": 8, "background": "white"})).unwrap();
    s.edit("stripes", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        for x in (0..64).step_by(8) {
            surf.fill_rect(Rect::new(x, 0, x + 3, 48), &[0.0, 0.0, 0.0, 1.0]);
        }
        surf.fill_rect(Rect::new(28, 18, 36, 28), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 26, "y": 16, "width": 12, "height": 14})).unwrap();
    s
}

fn fill(layer: LayerId, output: &str) -> Value {
    json!({"layer": layer.0, "output": output, "sampling": "rectangular", "margin": 8, "colorAdaptation": "none"})
}

#[test]
fn a_layer_locked_on_its_own_offers_no_fill_and_takes_no_output() {
    for lock in ["all", "pixels"] {
        let mut s = caf_session();
        let layer = s.active().unwrap().active_layer.unwrap();
        s.execute("layer.lockLayers", json!({lock: true})).unwrap();
        assert!(!s.is_enabled("edit.contentAwareFill"), "{lock}: Content-Aware Fill is offered on a layer locked on its own");
        let before = s.active().unwrap().doc.clone();
        let (layers, past, revision) = {
            let st = s.active().unwrap();
            (st.doc.walk().len(), st.history.past_len(), st.revision)
        };
        for output in ["current", "new", "duplicate"] {
            let refusal = s.execute("edit.contentAwareFill", fill(layer, output)).unwrap_err().to_string();
            assert!(refusal.contains("locked"), "{lock} {output}: {refusal}");
            let st = s.active().unwrap();
            assert!(std::sync::Arc::ptr_eq(&before, &st.doc), "{lock} {output}: the document changed");
            assert_eq!(
                (st.doc.walk().len(), st.history.past_len(), st.revision),
                (layers, past, revision),
                "{lock} {output}: a layer was added or a step recorded"
            );
        }
        // Unlocking the layer brings the fill back, to a new layer as before.
        s.execute("layer.lockLayers", json!({lock: false})).unwrap();
        assert!(s.is_enabled("edit.contentAwareFill"), "{lock}: unlocking brings Content-Aware Fill back");
        s.execute("edit.contentAwareFill", fill(layer, "new")).unwrap();
        assert!(s.active().unwrap().doc.walk().len() > layers, "{lock}: the unlocked layer fills to a new layer");
    }
}
