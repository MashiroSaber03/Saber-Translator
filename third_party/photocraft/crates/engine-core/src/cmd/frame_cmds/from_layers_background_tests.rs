use photocraft_color::BlendMode;
use photocraft_doc::{LabelColor, Layer, LayerContent, LayerId, LayerMask, Locks, SmartSource};
use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::{EngineError, Result, Session};

fn smart_child<'a>(s: &'a Session, result: &Value) -> Result<&'a Layer> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let id = LayerId(result["layer"].as_u64().ok_or_else(|| EngineError::Other("missing frame id".into()))?);
    let frame = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    assert_eq!(st.selected_layers(), &[id]);
    let bounds = frame.frame.as_ref().ok_or_else(|| EngineError::Other("missing frame geometry".into()))?.bounds();
    assert_eq!(json!([bounds.x0, bounds.y0, bounds.width(), bounds.height()]), result["frame"]);
    assert_eq!(frame.name, "Frame 1");
    assert!(frame.vector_mask.is_some());
    let [child] = frame.children().ok_or_else(|| EngineError::Other("missing frame children".into()))? else {
        return Err(EngineError::Other("the frame should contain a single image".into()));
    };
    assert!(matches!(child.content, LayerContent::Smart(_)));
    Ok(child)
}

#[test]
fn background_frames_as_layer_zero_and_one_undo_restores_the_background() -> Result<()> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"}))?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let original = st.doc.background().ok_or_else(|| EngineError::Other("missing Background".into()))?.id;
    let before = st.history.entries();

    let result = s.execute("layer.new.frameFromLayers", json!({"layer": original.0}))?;
    assert_eq!(result["frame"], json!([0, 0, 600, 400]));
    let child = smart_child(&s, &result)?;
    assert_eq!(child.name, "Layer 0");
    let cache = child.surface().ok_or_else(|| EngineError::Other("missing frame image".into()))?;
    assert_eq!(cache.rgba(300, 200), [1.0; 4]);
    let st = s.active().ok_or(EngineError::NoDocument)?;
    assert!(st.doc.background().is_none());
    assert_eq!(st.history.entries()[before.len()..], ["Add Frame to Layers"]);
    assert!(s.undo());
    let st = s.active().ok_or(EngineError::NoDocument)?;
    assert_eq!(st.doc.background().map(|layer| layer.id), Some(original));
    assert_eq!(st.history.entries(), before);
    Ok(())
}

#[test]
fn empty_pixel_layer_frames_at_the_default_size_with_an_editable_empty_image() -> Result<()> {
    check_empty_frame(true)?;
    check_empty_frame(false)
}

fn check_empty_frame(visible: bool) -> Result<()> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "background": "white"}))?;
    let empty = s.execute("layer.new.layer", json!({"name": "Empty"}))?;
    let empty_id = empty["layer"].as_u64().ok_or_else(|| EngineError::Other("missing empty layer id".into()))?;
    assert!(
        matches!(s.execute("layer.smartObjects.convertToSmartObject", json!({"layer": empty_id})),
        Err(EngineError::Other(message)) if message.contains("the layer is empty")),
        "ordinary conversion still refuses an empty layer"
    );
    s.execute("layer.setProps", json!({"layer": empty_id, "visible": visible}))?;

    let result = s.execute("layer.new.frameFromLayers", json!({"layer": empty_id}))?;
    assert_eq!(result["frame"], json!([0, 0, 1920, 1080]));
    let child = smart_child(&s, &result)?;
    assert_eq!(child.name, "Empty");
    assert!(child.visible);
    let LayerContent::Smart(smart) = &child.content else { return Err(EngineError::Other("expected a Smart Object".into())) };
    assert!(smart.cache.as_ref().is_some_and(|surface| surface.content_bounds().is_empty()));
    let SmartSource::Embedded { file_name, bytes } = &smart.source else { return Err(EngineError::Other("expected an embedded source".into())) };
    let source = crate::smart_cmds::decode_source(file_name, bytes)?;
    assert_eq!(source.layers.len(), 1);
    assert_eq!(source.layers[0].name, "Empty");
    assert!(source.layers[0].visible, "editing the embedded layer should show its new pixels");
    assert!(source.layers[0].surface().is_some_and(|surface| surface.content_bounds().is_empty()));
    Ok(())
}

#[test]
fn an_empty_frame_keeps_layer_presentation_and_opens_unlocked_raster_contents() -> Result<()> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 24, "height": 18, "background": "white"}))?;
    let empty = s.execute("layer.new.layer", json!({"name": "Ink"}))?;
    let layer_id = LayerId(empty["layer"].as_u64().ok_or_else(|| EngineError::Other("missing empty layer id".into()))?);
    let locks = Locks { pixels: true, position: true, ..Locks::default() };
    s.edit("Style empty layer", |doc, _| {
        let layer = doc.layer_mut(layer_id).ok_or(EngineError::NoLayer(layer_id))?;
        layer.opacity = 0.5;
        layer.blend = BlendMode::Multiply;
        layer.label = LabelColor::Red;
        layer.locks = locks;
        layer.fill_opacity = 0.75;
        layer.mask = Some(LayerMask::reveal_all());
        Ok(())
    })?;
    let before = s.active().ok_or(EngineError::NoDocument)?.history.entries();

    let result = s.execute("layer.new.frameFromLayers", json!({"layer": layer_id.0}))?;
    let child = smart_child(&s, &result)?;
    let child_id = child.id;
    assert_eq!(child.name, "Ink");
    assert_eq!((child.opacity, child.blend, child.label, child.locks), (0.5, BlendMode::Multiply, LabelColor::Red, locks));
    assert!(child.mask.is_none() && child.fill_opacity == 1.0);
    assert_eq!(s.active().ok_or(EngineError::NoDocument)?.history.entries()[before.len()..], ["Add Frame to Layers"]);

    assert!(s.undo());
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let original = st.doc.layer(layer_id).ok_or(EngineError::NoLayer(layer_id))?;
    assert_eq!((original.opacity, original.blend, original.label, original.locks), (0.5, BlendMode::Multiply, LabelColor::Red, locks));
    assert!(original.mask.is_some() && original.fill_opacity == 0.75);
    assert_eq!(st.history.entries(), before);
    assert!(s.redo());

    s.execute("layer.smartObjects.editContents", json!({"layer": child_id.0}))?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let inner = st.doc.layer(layer_id).ok_or(EngineError::NoLayer(layer_id))?;
    assert!(inner.visible && inner.mask.is_some());
    assert_eq!((inner.opacity, inner.blend, inner.locks, inner.fill_opacity), (1.0, BlendMode::Normal, Locks::default(), 0.75));
    s.edit("Paint inside frame", |doc, _| {
        let surface = crate::cmd::paint_surface(doc, layer_id, &Value::Null)?;
        surface.fill_rect(Rect::new(2, 2, 4, 4), &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(surface.rgba(2, 2), [1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn an_empty_rasterized_frame_image_cannot_be_replaced_with_a_nested_frame() -> Result<()> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 24, "height": 18, "background": "white"}))?;
    s.execute("layer.new.layer", json!({"name": "Empty"}))?;
    let frame = s.execute("layer.new.frameFromLayers", json!({}))?;
    let frame_target = json!({"layer": frame["layer"]});
    let info = s.execute("layer.frame.info", frame_target.clone())?;
    let image_id = LayerId(info["content"].as_u64().ok_or_else(|| EngineError::Other("missing frame image id".into()))?);
    let image_target = json!({"layer": image_id.0});
    s.execute("layer.rasterize.smartObject", image_target.clone())?;
    let history = s.active().ok_or(EngineError::NoDocument)?.history.entries();

    let result = s.execute("layer.new.frameFromLayers", image_target);

    assert!(matches!(result, Err(EngineError::Other(message)) if message.contains("the layer is empty")));
    assert_eq!(s.execute("layer.frame.info", frame_target)?, info);
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let image = st.doc.layer(image_id).ok_or(EngineError::NoLayer(image_id))?;
    assert!(matches!(&image.content, LayerContent::Raster(surface) if surface.content_bounds().is_empty()));
    assert_eq!(st.history.entries(), history);
    Ok(())
}
