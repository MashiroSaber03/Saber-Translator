//! #17803: A visible Background still supplies its own pixels to History after it absorbs the visible stack.

use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::json;

use crate::{EngineError, Result, Session, channel_cmds, history_source_cmds};

const CANVAS: Rect = Rect::new(0, 0, 64, 48);
const GRAY: [f32; 4] = [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0];
const GREEN: [f32; 4] = [40.0 / 255.0, 160.0 / 255.0, 60.0 / 255.0, 1.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

fn document(background: &str) -> Result<(Session, [LayerId; 3])> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48, "background": background}))?;
    for name in ["A", "B"] {
        s.execute("layer.new.layer", json!({"name": name}))?;
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let ids = [st.doc.layers[0].id, st.doc.layers[1].id, st.doc.layers[2].id];
    Ok((s, ids))
}

fn fill(s: &mut Session, layers: &[(LayerId, Rect, [f32; 4])]) -> Result<()> {
    s.edit("Fixture pixels", |doc, _| {
        for &(id, rect, color) in layers {
            let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
            crate::pixels_mut(layer)?.fill_rect(rect, &color);
        }
        Ok(())
    })
}

fn rgba8(pixel: [f32; 4]) -> [u8; 4] {
    pixel.map(|v| (v * 255.0).round() as u8)
}

#[test]
fn the_flattened_background_reads_its_own_pixels_from_the_history_source() -> Result<()> {
    for (cmd, label) in [("layer.mergeVisible", "Merge Visible"), ("layer.flattenImage", "Flatten Image")] {
        let (mut s, [background, a, b]) = document("white")?;
        fill(
            &mut s,
            &[
                (background, Rect::new(0, 0, 32, 48), GRAY),
                (background, Rect::new(32, 0, 64, 48), GREEN),
                (a, Rect::new(8, 8, 24, 24), [1.0, 1.0, 0.0, 1.0]),
                (b, Rect::new(40, 8, 56, 24), [0.0, 0.0, 1.0, 1.0]),
            ],
        )?;
        let snapshot = s.execute("history.newSnapshot", json!({"name": "Setup"}))?;
        s.execute("history.setSource", json!({"snapshot": snapshot["snapshot"]}))?;
        fill(&mut s, &[(background, CANVAS, RED), (a, CANVAS, RED), (b, CANVAS, RED)])?;
        s.execute("layer.select", json!({"layer": a.0}))?;

        let before = s.active().ok_or(EngineError::NoDocument)?.history.past_len();
        s.execute(cmd, json!({}))?;
        let st = s.active().ok_or(EngineError::NoDocument)?;
        assert_eq!(st.doc.layers.len(), 1, "{cmd}");
        assert_eq!(st.selected_layers(), &[background], "{cmd}");
        assert_eq!(st.history.past_len(), before + 1, "{cmd}");
        assert_eq!(st.history.undo_label(), Some(label));

        let current = channel_cmds::read_target_surface(&st.doc, st.active_layer, &json!({}))?;
        assert_eq!(rgba8(current.rgba(16, 16)), [255, 0, 0, 255], "the command still composites the current document");
        let source = history_source_cmds::source(st)
            .and_then(|source| history_source_cmds::source_of(st, source))
            .ok_or_else(|| EngineError::Other("missing Setup snapshot".into()))?;
        // This is the same layer lookup the History Brush, Art History Brush and Fill History use.
        let saved = channel_cmds::read_target_surface(&source, st.active_layer, &json!({}))?;
        assert_eq!(rgba8(saved.rgba(16, 16)), [128, 128, 128, 255], "reads the Background rather than the yellow overlay");
        assert_eq!(rgba8(saved.rgba(48, 16)), [40, 160, 60, 255], "reads the Background rather than the blue overlay");
    }
    Ok(())
}

#[test]
fn an_unmeasured_background_or_hidden_merge_remainder_keeps_a_fresh_result() -> Result<()> {
    for cmd in ["layer.mergeVisible", "layer.flattenImage"] {
        for background in ["transparent", "white"] {
            let (mut s, [base, ..]) = document(background)?;
            if background == "white" {
                s.execute("layer.setProps", json!({"layer": base.0, "visible": false}))?;
            }
            s.execute(cmd, json!({}))?;
            assert_ne!(s.active().ok_or(EngineError::NoDocument)?.active_layer, Some(base), "{cmd} on {background}");
        }
    }

    let (mut s, [background, _, hidden]) = document("white")?;
    s.execute("layer.setProps", json!({"layer": hidden.0, "visible": false}))?;
    s.execute("layer.mergeVisible", json!({}))?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    assert_ne!(st.active_layer, Some(background));
    assert!(st.doc.layer(hidden).is_some_and(|layer| !layer.visible));
    Ok(())
}
