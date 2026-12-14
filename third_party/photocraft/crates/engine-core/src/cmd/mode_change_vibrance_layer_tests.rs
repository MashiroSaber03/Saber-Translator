//! Synthetic RGB fixtures for the Image › Mode Vibrance behavior (#19657).

use super::*;

const GRAYSCALE: &str = "image.mode.grayscale";
const BITS_32: &str = "image.mode.bits32";

fn adjustment() -> Layer {
    Layer::new("Vibrance", LayerContent::Adjustment(Adjustment::Vibrance { vibrance: 0.0, saturation: -100.0, temperature: 0.0, tint: 0.0, use_legacy: true }))
}

fn raster(name: &str, area: Rect, color: &[f32; 4]) -> Layer {
    let mut layer = Layer::raster(name, PixelFormat::RGBA8);
    layer.surface_mut().unwrap().fill_rect(area, color);
    layer
}

fn fixture(group_blend: BlendMode) -> (Document, LayerId, LayerId, LayerId, LayerId) {
    let mut doc = Document::new("Mode conversion", Size::new(4, 2), ColorMode::Rgb, SampleType::U8);
    let background = raster("Base", doc.bounds(), &[0.2, 0.5, 0.8, 1.0]);
    let mut hidden = raster("Hidden", doc.bounds(), &[0.9, 0.1, 0.4, 1.0]);
    hidden.visible = false;
    let colored = raster("Other pixels below Vibrance", Rect::new(1, 0, 2, 1), &[0.8, 0.1, 0.2, 1.0]);
    let vibrance = adjustment();
    let vibrance_id = vibrance.id;
    let mut group = Layer::group("Group", vec![colored, vibrance]);
    group.blend = group_blend;
    let upper = raster("Independent foreground", Rect::new(2, 0, 4, 2), &[0.7, 0.4, 0.1, 1.0]);
    let (group_id, hidden_id, upper_id) = (group.id, hidden.id, upper.id);
    doc.layers = vec![background, hidden, group, upper].into();
    (doc, vibrance_id, group_id, hidden_id, upper_id)
}

fn session(doc: Document) -> Session {
    let mut s = crate::session();
    s.add_document(doc, None);
    s
}

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

fn history_len(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

#[test]
fn color_mode_commands_discard_only_vibrance_in_one_edit() {
    for (command, target) in [(GRAYSCALE, ColorMode::Grayscale), ("image.mode.cmyk", ColorMode::Cmyk), ("image.mode.lab", ColorMode::Lab)] {
        let (mut source, vibrance, group, hidden, upper) = fixture(BlendMode::PassThrough);
        // An unrelated adjustment remains in both sessions. The source is generated here.
        let other = Layer::new("Keep me", LayerContent::Adjustment(Adjustment::Invert));
        let other_id = other.id;
        source.layers.push(other);
        let mut control = source.clone();
        control.remove(vibrance);
        let mut control = session(control);
        control.execute(command, json!({})).unwrap();

        let mut s = session(source);
        s.select_layer(vibrance).unwrap();
        let before = history_len(&s);
        s.execute(command, json!({})).unwrap();
        assert_eq!(doc(&s).mode, target);
        assert!(doc(&s).layer(vibrance).is_none());
        for id in [group, hidden, upper, other_id] {
            assert!(doc(&s).layer(id).is_some());
        }
        assert_eq!(photocraft_compose::flatten(doc(&s)).px, photocraft_compose::flatten(doc(&control)).px);
        assert_eq!(history_len(&s), before + 1);
        let active = s.active().unwrap().active_layer.unwrap();
        assert!(doc(&s).layer(active).is_some());
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(doc(&s).mode, ColorMode::Rgb);
        assert!(doc(&s).layer(vibrance).is_some());
        assert_eq!(s.active().unwrap().active_layer, Some(vibrance));
    }
}

#[test]
fn floating_conversion_bakes_the_composite_and_leaves_independent_layers() {
    for blend in [BlendMode::PassThrough, BlendMode::Normal] {
        let (source, vibrance, group, hidden, upper) = fixture(blend);
        let before = photocraft_compose::flatten(&source);
        let mut without = source.clone();
        without.remove(vibrance);
        assert_ne!(before.px, photocraft_compose::flatten(&without).px, "fixture must visibly adjust the colors");
        let mut s = session(source);
        s.select_layer(upper).unwrap();
        let steps = history_len(&s);
        s.execute(BITS_32, json!({})).unwrap();
        let result = doc(&s);
        assert_eq!(result.depth, SampleType::F32);
        assert!(result.layer(vibrance).is_none());
        assert!(result.layer(upper).is_some());
        assert!(!result.layer(hidden).unwrap().visible);
        if blend == BlendMode::Normal {
            assert!(result.layer(group).unwrap().is_group());
        }
        assert_eq!(s.active().unwrap().active_layer, Some(upper));
        assert_eq!(history_len(&s), steps + 1);
        let after = photocraft_compose::flatten(result);
        let transfer = photocraft_compose::adjust::Transfer::for_document(ColorMode::Rgb, SampleType::U8);
        for (encoded, linear) in before.px.iter().zip(&after.px) {
            for channel in 0..3 {
                assert!((encoded[channel] - transfer.encode(linear[channel])).abs() < 0.0001, "{blend:?}: {encoded:?} vs {linear:?}");
            }
            assert_eq!(encoded[3], linear[3]);
        }
        s.execute("edit.undo", json!({})).unwrap();
        assert!(doc(&s).layer(vibrance).is_some());
        assert_eq!(doc(&s).depth, SampleType::U8);
    }
}

#[test]
fn a_hidden_group_loses_only_vibrance_when_converted_to_float() {
    let (mut source, vibrance, group, hidden, upper) = fixture(BlendMode::PassThrough);
    let affected = source.layer_mut(group).unwrap();
    affected.visible = false;
    let pixels = affected.children().unwrap()[0].id;
    let mut s = session(source);
    assert!(mode_change_warns_about_vibrance(doc(&s), BITS_32));
    s.execute(BITS_32, json!({})).unwrap();
    let result = doc(&s);
    assert!(result.layer(vibrance).is_none());
    assert!(!result.layer(group).unwrap().visible);
    for id in [pixels, hidden, upper] {
        assert!(result.layer(id).is_some());
    }
}

#[test]
fn explicit_flatten_converts_the_rendered_image_in_one_edit() {
    for command in [GRAYSCALE, BITS_32] {
        let (source, vibrance, _, _, upper) = fixture(BlendMode::PassThrough);
        let mut control = session(source.clone());
        control.execute("layer.flattenImage", json!({})).unwrap();
        control.execute(command, json!({})).unwrap();
        let mut s = session(source);
        let before = history_len(&s);
        s.execute(command, json!({"flatten": true})).unwrap();
        assert_eq!(doc(&s).layer_count(), 1);
        assert!(doc(&s).background().is_some());
        assert_eq!(photocraft_compose::flatten(doc(&s)).px, photocraft_compose::flatten(doc(&control)).px);
        assert_eq!(history_len(&s), before + 1);
        s.execute("edit.undo", json!({})).unwrap();
        assert!(doc(&s).layer(vibrance).is_some() && doc(&s).layer(upper).is_some());
    }
}

#[test]
fn a_malformed_flatten_choice_does_not_discard_or_merge() {
    for command in [GRAYSCALE, BITS_32] {
        let (source, vibrance, _, _, _) = fixture(BlendMode::PassThrough);
        let mut s = session(source);
        let before = history_len(&s);
        assert!(matches!(s.execute(command, json!({"flatten": "yes"})), Err(EngineError::BadParams { .. })));
        assert!(doc(&s).layer(vibrance).is_some());
        assert_eq!((doc(&s).mode, doc(&s).depth, history_len(&s)), (ColorMode::Rgb, SampleType::U8, before));
    }
}

#[test]
fn mode_change_keeps_unmeasured_sources_and_targets_on_their_existing_route() {
    let (source, vibrance, _, _, _) = fixture(BlendMode::PassThrough);
    assert!(mode_change_warns_about_vibrance(&source, GRAYSCALE));
    assert!(mode_change_warns_about_vibrance(&source, BITS_32));
    assert!(!mode_change_warns_about_vibrance(&source, "image.mode.cmyk"));
    assert!(!mode_change_warns_about_vibrance(&source, "image.mode.lab"));
    let mut s = session(source.clone());
    s.execute("image.mode.bits16", json!({})).unwrap();
    assert!(!mode_change_warns_about_vibrance(doc(&s), GRAYSCALE));
    assert!(!mode_change_warns_about_vibrance(doc(&s), BITS_32));
    s.execute(GRAYSCALE, json!({})).unwrap();
    assert!(doc(&s).layer(vibrance).is_some());
    s.execute(BITS_32, json!({})).unwrap();
    assert!(doc(&s).layer(vibrance).is_some());

    let mut source = source;
    source.remove(vibrance);
    let layers = source.layer_count();
    let mut s = session(source);
    assert!(!mode_change_warns_about_vibrance(doc(&s), BITS_32));
    s.execute(BITS_32, json!({})).unwrap();
    assert_eq!(doc(&s).layer_count(), layers);
}

#[test]
fn an_oversized_composite_cannot_partly_convert_or_change_history() {
    let mut source = Document::new("Sparse canvas", Size::new(40_000, 40_000), ColorMode::Rgb, SampleType::U8);
    let mut base = raster("Sparse backdrop", Rect::new(0, 0, 1, 1), &[0.8, 0.1, 0.4, 1.0]);
    base.surface_mut().unwrap().write_pixel(39_999, 39_999, &[0.8, 0.1, 0.4, 1.0]);
    let vibrance = adjustment();
    source.layers = vec![base, vibrance].into();
    let mut s = session(source);
    let before = s.active().unwrap().doc.clone();
    let steps = history_len(&s);
    for params in [json!({}), json!({"flatten": true})] {
        assert!(matches!(s.execute(BITS_32, params), Err(EngineError::BadParams { .. })));
        assert!(std::sync::Arc::ptr_eq(&before, &s.active().unwrap().doc));
        assert_eq!(history_len(&s), steps);
    }
}
