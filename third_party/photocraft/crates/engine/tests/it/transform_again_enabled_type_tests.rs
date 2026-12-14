//! #17861: Transform Again disables a projective repeat when its targets include editable type.

use photocraft_doc::LayerId;
use photocraft_engine::{EngineError, Result, Session};
use photocraft_geom::Rect;
use serde_json::{Value, json};

const AGAIN: &str = "edit.transform.again";
const FRAME: [i32; 4] = [10, 10, 34, 28];
const DISTORT: [[i32; 2]; 4] = [[5, 12], [31, 15], [36, 31], [10, 32]];
const PERSPECTIVE: [[i32; 2]; 4] = [[14, 10], [30, 10], [35, 29], [10, 29]];

fn id_of(result: Value) -> Result<LayerId> {
    result["layer"].as_u64().map(LayerId).ok_or_else(|| EngineError::Other("fixture did not create a layer".into()))
}

fn raster(s: &mut Session, rect: Rect) -> Result<LayerId> {
    let id = id_of(s.execute("layer.new.layer", json!({}))?)?;
    s.edit("Paint fixture", |doc, _| {
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let surface = layer.surface_mut().ok_or_else(|| EngineError::Other("fixture layer has no pixels".into()))?;
        surface.fill_rect(rect, &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })?;
    Ok(id)
}

fn document(transform: Value) -> Result<(Session, LayerId)> {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 160, "height": 120, "background": "transparent"}))?;
    let pixels = raster(&mut s, Rect::new(10, 10, 34, 28))?;
    s.execute("edit.transform", transform)?;
    Ok((s, pixels))
}

fn select_both(s: &mut Session, first: LayerId, second: LayerId) -> Result<()> {
    s.execute("layer.select", json!({"layer": first.0}))?;
    s.execute("layer.select", json!({"layer": second.0, "mode": "add"}))?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    assert_eq!(st.selected_layers().len(), 2);
    Ok(())
}

#[test]
fn a_projective_repeat_on_selected_type_is_disabled_and_does_not_edit() -> Result<()> {
    for corners in [DISTORT, PERSPECTIVE] {
        let (mut s, pixels) = document(json!({"rect": FRAME, "quad": corners}))?;
        let text = id_of(s.execute("type.create", json!({"x": 55, "y": 48, "text": "Editable"}))?)?;
        for (first, second) in [(pixels, text), (text, pixels)] {
            select_both(&mut s, first, second)?;
            assert!(!s.is_enabled(AGAIN), "the text layer blocks Again in either selection order");
            let before = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
            let steps = s.active().ok_or(EngineError::NoDocument)?.history.past_len();
            let error = s.execute(AGAIN, json!({})).err().map(|e| e.to_string());
            assert!(error.is_some_and(|e| e.contains("need rasterized type")));
            let st = s.active().ok_or(EngineError::NoDocument)?;
            assert_eq!(st.doc, before);
            assert_eq!(st.history.past_len(), steps);
        }
    }
    Ok(())
}

#[test]
fn a_projective_repeat_on_unselected_linked_type_is_disabled_and_does_not_edit() -> Result<()> {
    let (mut s, pixels) = document(json!({"rect": FRAME, "quad": DISTORT}))?;
    let text = id_of(s.execute("type.create", json!({"x": 55, "y": 48, "text": "Editable"}))?)?;
    select_both(&mut s, text, pixels)?;
    assert_eq!(s.execute("layer.linkLayers", json!({}))?["linked"], true);
    s.execute("layer.select", json!({"layer": pixels.0}))?;

    let st = s.active().ok_or(EngineError::NoDocument)?;
    assert_eq!(st.selected_layers(), &[pixels]);
    assert!(!s.is_enabled(AGAIN));
    let before = st.doc.clone();
    let steps = st.history.past_len();
    let error = s.execute(AGAIN, json!({})).err().map(|e| e.to_string());
    assert!(error.is_some_and(|e| e.contains("need rasterized type")));
    let st = s.active().ok_or(EngineError::NoDocument)?;
    assert_eq!(st.doc, before);
    assert_eq!(st.history.past_len(), steps);
    Ok(())
}

#[test]
fn an_affine_repeat_on_selected_type_stays_enabled_and_runs() -> Result<()> {
    for transform in [json!({"matrix": [1, 0, 0, 1, 2, 3]}), json!({"rect": FRAME, "quad": [[12, 12], [36, 12], [39, 30], [15, 30]]})] {
        let (mut s, pixels) = document(transform)?;
        let text = id_of(s.execute("type.create", json!({"x": 55, "y": 48, "text": "Editable"}))?)?;
        select_both(&mut s, text, pixels)?;
        assert!(s.is_enabled(AGAIN));
        s.execute(AGAIN, json!({}))?;
        assert_eq!(s.active().ok_or(EngineError::NoDocument)?.history.undo_label(), Some("Transform Again"));
    }
    Ok(())
}

#[test]
fn a_projective_repeat_on_pixels_and_a_smart_object_stays_enabled_and_runs() -> Result<()> {
    let (mut s, pixels) = document(json!({"rect": FRAME, "quad": DISTORT}))?;
    raster(&mut s, Rect::new(45, 24, 75, 50))?;
    s.execute("layer.smartObjects.convertToSmartObject", json!({}))?;
    let smart = s.active().and_then(|st| st.active_layer).ok_or(EngineError::NoDocument)?;
    select_both(&mut s, pixels, smart)?;
    assert!(s.is_enabled(AGAIN));
    s.execute(AGAIN, json!({}))?;
    assert_eq!(s.active().ok_or(EngineError::NoDocument)?.history.undo_label(), Some("Transform Again"));
    Ok(())
}
