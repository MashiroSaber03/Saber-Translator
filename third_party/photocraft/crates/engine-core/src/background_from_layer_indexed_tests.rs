use super::*;
use std::sync::Arc;

#[test]
fn indexed_background_from_layer_preserves_the_layer_palette_and_history() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
    session
        .edit("Add a pixel", |doc, active| {
            let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            surface.write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    session.execute("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": true})).unwrap();

    let before = session.active().unwrap();
    assert_eq!(before.doc.mode, ColorMode::Indexed);
    assert!(before.doc.background().is_none());
    assert!(before.doc.color_table.is_some());
    let layer = before.active_layer.unwrap();
    let doc = before.doc.clone();
    let history = before.history.past_len();

    for params in [json!({}), json!({"layer": layer.0})] {
        let result = session.execute(CMD, params.clone());
        assert!(matches!(result, Err(EngineError::Disabled(_, ref reason)) if reason.contains("Indexed Color")), "{params}: {result:?}");
        let why = session.disabled_reason_with(CMD, &params).expect("Indexed Color must disable the command");
        assert!(why.contains("Indexed Color"), "{params}: {why}");
        let after = session.active().unwrap();
        assert!(Arc::ptr_eq(&after.doc, &doc), "the layer, pixels and palette remain intact");
        assert_eq!(after.history.past_len(), history);
    }
}

#[test]
fn background_from_layer_stays_available_in_supported_colour_modes() {
    for mode in ["rgb", "grayscale", "cmyk", "lab"] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 8, "height": 8, "mode": mode, "background": "transparent"})).unwrap();
        let layer = session.active().unwrap().active_layer.unwrap();

        assert!(session.is_enabled(CMD), "{mode}");
        session.execute(CMD, json!({})).expect(mode);
        assert_eq!(session.active().unwrap().doc.background().unwrap().id, layer, "{mode}");
    }
}
