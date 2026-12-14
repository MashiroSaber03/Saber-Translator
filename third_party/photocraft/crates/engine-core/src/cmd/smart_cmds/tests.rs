use super::*;

mod filter_mask_paint;
mod selection;
mod source_flatten;
mod stack_cache;
mod svg_profile;
mod svg_stack_completeness;

const DEPTHS: [u64; 3] = [8, 16, 32];
const W: i32 = 64;
const H: i32 = 48;

/// A placed PNG's committed pixels retain the requested sampler on a source re-render.
#[test]
fn smart_object_nearest_transform_keeps_the_png_edge_sharp() {
    let pixels: Vec<u8> = (0..8).flat_map(|_| (0..8).flat_map(|x| [if x < 4 { 0 } else { 255 }; 3])).collect();
    let image = photocraft_codecs::Image::from_u8(8, 8, photocraft_codecs::ChannelLayout::Rgb, pixels).unwrap();
    let png = photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("edge.png");
    std::fs::write(&path, &png).unwrap();
    let xs = [26, 29, 30, 31, 32, 33, 34, 37];
    let hard = [0., 0., 0., 0., 1., 1., 1., 1.];

    for (label, command, smart, interpolation) in [
        ("raster control", "file.placeEmbedded", false, "nearest"),
        ("embedded", "file.placeEmbedded", true, "nearest"),
        ("bicubic control", "file.placeEmbedded", true, "bicubic"),
        ("linked", "file.placeLinked", true, "nearest"),
    ] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": W, "height": H, "mode": "rgb", "depth": 8})).unwrap();
        let mut place = json!({"path": path, "scale": 100, "center": [32, 24]});
        if command == "file.placeEmbedded" {
            place["smartObject"] = json!(smart);
        }
        let placed = s.execute(command, place).unwrap();
        assert_eq!(placed["smartObject"], smart, "{label}: layer type");
        s.execute("edit.transform", json!({"scaleX": 400, "scaleY": 400, "interpolation": interpolation})).unwrap();
        let result = xs.map(|x| s.execute("document.pixel", json!({"x": x, "y": 24})).unwrap()[0].as_f64().unwrap());
        if interpolation == "bicubic" {
            assert_eq!(active_smart(&s).interpolation, Some(photocraft_geom::Interpolation::Bicubic));
            assert!(result[3] > 0. && result[3] < result[4] && result[4] < 1., "{label}: {result:?}");
            continue;
        }
        assert_eq!(result, hard, "{label}: transform edge");
        if smart {
            let state = s.active().unwrap();
            let id = state.active_layer.unwrap();
            let saved = photocraft_format::save_to_bytes(&state.doc, &Default::default()).unwrap();
            let mut reopened = photocraft_format::load_from_bytes(&saved).unwrap();
            assert!(refresh(&mut reopened, id).unwrap(), "{label}: source re-render");
            let layer = reopened.layer(id).unwrap().surface().unwrap();
            assert_eq!(xs.map(|x| layer.rgba(x, 24)[0]), hard.map(|v| v as f32), "{label}: reopen and refresh edge");
        }
        if command == "file.placeLinked" {
            std::fs::remove_file(&path).unwrap();
            // No new interpolation is requested. The missing link forces a warp of the saved
            // appearance, which must retain the placement's Nearest sampler.
            s.execute("edit.transform", json!({"scaleX": 200, "scaleY": 200})).unwrap();
            let result = xs.map(|x| s.execute("document.pixel", json!({"x": x, "y": 24})).unwrap()[0].as_f64().unwrap());
            assert_eq!(result, hard, "missing linked source keeps the edge sharp");
        }
    }
}

/// A partial filter strength keeps the source alpha and interpolates the filtered coverage, at every sample depth.
#[test]
fn filter_strength_preserves_alpha_and_interpolates_changed_coverage() {
    for sample in photocraft_color::SampleType::ALL {
        let fmt = PixelFormat { mode: photocraft_color::ColorMode::Rgb, sample, alpha: true };
        let mut base = Surface::new(fmt);
        let mut filtered = Surface::new(fmt);
        base.fill_rect(Rect::new(0, 0, 1, 1), &[0.2, 0.4, 0.6, 0.5]);
        filtered.fill_rect(Rect::new(0, 0, 1, 1), &[0.8, 0.6, 0.4, 0.5]);
        let before = base.pixel(0, 0);
        let after = filtered.pixel(0, 0);
        let tolerance = match sample {
            photocraft_color::SampleType::U8 => 1.0 / 255.0,
            photocraft_color::SampleType::U16 => 1.0 / 65535.0,
            photocraft_color::SampleType::F32 => 1e-6,
        };
        for opacity in [0.0, 0.01, 0.5, 1.0] {
            for mode in [BlendMode::Normal, BlendMode::Multiply, BlendMode::Screen, BlendMode::Luminosity] {
                let mixed = blend_surfaces(&base, &filtered, mode, opacity).pixel(0, 0);
                assert!((mixed[3] - before[3]).abs() <= tolerance);
                if mode == BlendMode::Normal {
                    for c in 0..3 {
                        assert!((mixed[c] - (before[c] + (after[c] - before[c]) * opacity)).abs() <= tolerance);
                    }
                }
            }
        }
        filtered.fill_rect(Rect::new(0, 0, 1, 1), &[0.8, 0.6, 0.4, 0.0]);
        let mixed = blend_surfaces(&base, &filtered, BlendMode::Normal, 0.5).pixel(0, 0);
        assert!((mixed[3] - before[3] * 0.5).abs() <= tolerance);
        for c in 0..3 {
            assert!((mixed[c] - before[c]).abs() <= tolerance);
        }
    }
}

/// Blending a filter result in Screen, Multiply or Luminosity keeps source-over coverage where the filter changed alpha.
#[test]
fn non_normal_coverage_changes_retain_source_over_semantics() {
    for sample in photocraft_color::SampleType::ALL {
        let fmt = PixelFormat { mode: photocraft_color::ColorMode::Rgb, sample, alpha: true };
        let mut base = Surface::new(fmt);
        let mut filtered = Surface::new(fmt);
        // Input-only, output-only, opaque input with blurred output, and a
        // translucent pixel whose alpha happens to be unchanged by this filter.
        for (x, (ba, ta)) in [(0.5, 0.0), (0.0, 0.5), (1.0, 0.25), (0.5, 0.5)].into_iter().enumerate() {
            let x = x as i32;
            base.fill_rect(Rect::new(x, 0, 1, 1), &[0.2, 0.4, 0.6, ba]);
            filtered.fill_rect(Rect::new(x, 0, 1, 1), &[0.8, 0.6, 0.4, ta]);
        }
        for mode in [BlendMode::Screen, BlendMode::Multiply, BlendMode::Luminosity] {
            for opacity in [0.0, 0.01, 0.5, 1.0] {
                let mixed = blend_surfaces(&base, &filtered, mode, opacity);
                for x in 0..4 {
                    if opacity == 0.0 {
                        assert_eq!(mixed.pixel(x, 0), base.pixel(x, 0));
                        continue;
                    }
                    let b = photocraft_raster::to_rgba(&fmt, &base.pixel(x, 0));
                    let t = photocraft_raster::to_rgba(&fmt, &filtered.pixel(x, 0));
                    let expected = photocraft_color::blend::composite(mode, b, t, opacity);
                    let mut reference = Surface::new(fmt);
                    reference.fill_rect(Rect::new(x, 0, 1, 1), &expected);
                    assert_eq!(mixed.pixel(x, 0), reference.pixel(x, 0), "{sample:?} {mode:?} {opacity} x={x}");
                }
            }
        }
    }
}

/// A `depth`-bit document with one empty layer.
fn session(depth: u64) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": W, "height": H, "depth": depth})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

/// Paints a textured block on the active layer, partly outside the canvas (top-left), so
/// conversion has to keep off-canvas pixels and crop/translate correctly.
fn paint(s: &mut Session) {
    s.edit("setup", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let r = Rect::new(-6, 5, 40, 38);
        let mut data = Vec::new();
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let v = ((x * 7 + y * 13) % 23) as f32 / 22.0;
                let a = if (x + y) % 5 == 0 { 0.5 } else { 1.0 };
                data.extend(photocraft_raster::from_rgba(&fmt, [v, 1.0 - v, ((x * y) % 7) as f32 / 6.0, a]));
            }
        }
        surf.write_region(r, &data);
        Ok(())
    })
    .unwrap();
}

fn flat(s: &Session) -> Vec<[f32; 4]> {
    photocraft_compose::flatten(&s.active().unwrap().doc).into_px()
}

fn max_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    a.iter().zip(b).flat_map(|(p, q)| (0..4).map(move |c| (p[c] - q[c]).abs())).fold(0.0, f32::max)
}

fn mean_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    let sum: f32 = a.iter().zip(b).map(|(p, q)| (0..4).map(|c| (p[c] - q[c]).abs()).sum::<f32>()).sum();
    sum / (a.len() * 4) as f32
}

fn active_smart(s: &Session) -> SmartObject {
    let d = s.active().unwrap();
    match &d.doc.layer(d.active_layer.unwrap()).unwrap().content {
        LayerContent::Smart(sm) => sm.clone(),
        other => panic!("not smart: {}", other.kind_name()),
    }
}

fn convert(s: &mut Session) -> u64 {
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].as_u64().unwrap()
}

#[test]
fn conversion_is_pixel_identical_at_every_depth() {
    for depth in DEPTHS {
        let mut s = session(depth);
        paint(&mut s);
        let id = s.active().unwrap().active_layer.unwrap();
        s.edit("opacity", |doc, _| {
            doc.layer_mut(id).unwrap().opacity = 0.6;
            Ok(())
        })
        .unwrap();
        let before = flat(&s);
        convert(&mut s);
        assert_eq!(max_diff(&flat(&s), &before), 0.0, "depth {depth}");
        let d = s.active().unwrap();
        let l = d.doc.layer(d.active_layer.unwrap()).unwrap();
        assert!((l.opacity - 0.6).abs() < 1e-6, "opacity stays on the smart layer");
        let sm = active_smart(&s);
        let SmartSource::Embedded { file_name, bytes } = &sm.source else { panic!() };
        assert!(file_name.ends_with(".pcraft"));
        // The nested document is cropped to the content, including the off-canvas part.
        let inner = decode_source(file_name, bytes).unwrap();
        assert_eq!((inner.size.width, inner.size.height), (46, 33));
        assert_eq!(inner.depth, d.doc.depth);
        assert_eq!(sm.transform, Affine::translate(-6.0, 5.0));
        // Re-rendering from the source reproduces the conversion cache exactly.
        let rendered = render(&d.doc, &sm).unwrap().unwrap();
        let b = Rect::new(-6, 5, 40, 38);
        assert_eq!(rendered.read_region(b), sm.cache.as_ref().unwrap().read_region(b), "depth {depth}");
        s.undo();
        assert_eq!(flat(&s), before);
    }
}

#[test]
fn masked_layer_and_group_convert_within_rounding() {
    let mut s = session(8);
    paint(&mut s);
    s.edit("mask", |doc, active| {
        let l = doc.layer_mut(active.unwrap()).unwrap();
        let mut m = LayerMask::reveal_all();
        m.surface.fill_rect(Rect::new(0, 0, 20, 20), &[0.3]);
        l.mask = Some(m);
        Ok(())
    })
    .unwrap();
    let before = flat(&s);
    convert(&mut s);
    assert!(max_diff(&flat(&s), &before) <= 1.0 / 255.0 + 1e-6);
    // A group converts too (its children move into the nested document).
    s.execute("layer.new.layer", json!({})).unwrap();
    paint(&mut s);
    s.execute("layer.groupLayers", json!({})).unwrap();
    let before = flat(&s);
    convert(&mut s);
    assert!(max_diff(&flat(&s), &before) <= 1.0 / 255.0 + 1e-6);
}

#[test]
fn pattern_fill_converts_to_editable_smart_object_without_losing_its_pattern() {
    let mut s = session(8);
    s.execute("layer.newFillLayer.pattern", json!({"pattern": "Bricks"})).unwrap();
    let before = flat(&s);
    let pattern_id = s.active().unwrap().doc.patterns[0].id.clone();
    assert!(before.iter().any(|p| p[3] > 0.0), "the pattern fill is visible");

    convert(&mut s);
    assert!(max_diff(&flat(&s), &before) < 1e-6, "conversion keeps every pattern pixel");
    let sm = active_smart(&s);
    let SmartSource::Embedded { file_name, bytes } = &sm.source else { panic!("not embedded") };
    let inner = decode_source(file_name, bytes).unwrap();
    assert!(inner.patterns.iter().any(|p| p.id == pattern_id), "the embedded source keeps the pattern resource");

    // The smart object's source remains live after opening and editing its contents.
    let child = s.execute("layer.smartObjects.editContents", json!({})).unwrap()["document"].as_u64().unwrap() as usize;
    assert_eq!(s.active_index(), Some(child));
    assert!(s.active().unwrap().doc.patterns.iter().any(|p| p.id == pattern_id));
    s.set_active(0);
    assert!(max_diff(&flat(&s), &before) < 1e-6);
    s.undo();
    assert!(max_diff(&flat(&s), &before) < 1e-6);
}

#[test]
fn empty_layer_cannot_be_converted() {
    let mut s = session(8);
    assert!(s.execute("layer.smartObjects.convertToSmartObject", json!({})).is_err());
}

/// The reference keeps Convert to Smart Object live on a smart object and nests it in a new one (#18485).
#[test]
fn convert_to_smart_object_nests_a_layer_that_is_already_smart() {
    let mut s = session(8);
    paint(&mut s);
    let inner = LayerId(convert(&mut s));
    assert!(s.is_enabled("layer.smartObjects.convertToSmartObject"));
    let outer = LayerId(convert(&mut s));
    assert_ne!(outer, inner, "a new smart object wraps the old one");
    let doc = &s.active().unwrap().doc;
    assert!(doc.layer(inner).is_none(), "the old smart object moved inside");
    assert!(matches!(doc.layer(outer).unwrap().content, LayerContent::Smart(_)), "the result is a smart object");
    let (name, bytes) = contents_of(doc, outer).unwrap();
    let nested = decode_source(&name, &bytes).unwrap();
    assert!(matches!(nested.layers.as_slice(), [only] if matches!(only.content, LayerContent::Smart(_))), "the contents hold the old smart object");
}

/// Nesting a smart object whose contents are open would leave that document nothing to save into: refused.
#[test]
fn convert_to_smart_object_refuses_to_nest_a_smart_object_with_open_contents() {
    let mut s = session(8);
    paint(&mut s);
    let inner = LayerId(convert(&mut s));
    let child = s.execute("layer.smartObjects.editContents", json!({})).unwrap()["document"].as_u64().unwrap() as usize;
    s.set_active(0);
    let steps = s.active().unwrap().history.entries().len();
    let err = s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap_err().to_string();
    assert!(err.contains(SMART_CONTENTS_OPEN), "{err}");
    assert!(s.active().unwrap().doc.layer(inner).is_some(), "the smart object stays where it was");
    assert_eq!(s.active().unwrap().history.entries().len(), steps, "no history step");
    assert!(commit_child(&mut s, child).unwrap(), "the open contents still save into it");
}

#[test]
fn convert_to_smart_object_stays_enabled_for_a_selection_that_includes_a_smart_object() {
    let mut s = session(8);
    paint(&mut s);
    let smart_id = LayerId(convert(&mut s));
    s.execute("layer.new.layer", json!({})).unwrap();
    let other_id = s.active().unwrap().active_layer.unwrap();
    crate::layer_multi_cmds::set_selection(&mut s, vec![smart_id, other_id], Some(other_id), None).unwrap();
    assert!(s.is_enabled("layer.smartObjects.convertToSmartObject"));
}

#[test]
fn smart_filters_are_re_editable() {
    for depth in [8, 16] {
        let mut s = session(depth);
        paint(&mut s);
        let original = flat(&s);
        s.execute("filter.convertForSmartFilters", json!({})).unwrap();
        assert!(!s.is_enabled("filter.convertForSmartFilters"), "already smart");
        s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap();
        let r2 = flat(&s);
        assert!(max_diff(&r2, &original) > 0.05);
        let sm = active_smart(&s);
        assert_eq!(sm.smart_filters.len(), 1);
        let SmartSource::Embedded { bytes, .. } = &sm.source else { panic!() };
        // Change the radius: the result comes from the source, not from the blurred pixels.
        s.execute("layer.smartFilter.setParams", json!({"index": 0, "params": {"radius": 6}})).unwrap();
        let r6 = flat(&s);
        assert!(max_diff(&r6, &r2) > 0.01);
        s.execute("layer.smartFilter.setParams", json!({"params": {"radius": 2}})).unwrap();
        assert!(max_diff(&flat(&s), &r2) < 1e-6, "same params, same pixels");
        // Hiding the filter shows the original exactly.
        s.execute("layer.smartFilter.setVisible", json!({"index": 0})).unwrap();
        assert_eq!(flat(&s), original);
        assert!(!active_smart(&s).smart_filters[0].visible);
        s.undo();
        assert!(max_diff(&flat(&s), &r2) < 1e-6);
        s.redo();
        assert_eq!(flat(&s), original);
        // All of that decoded the contents at most once (the conversion seeded the cache).
        assert!(source_decode_count(bytes, s.active().unwrap().doc.pixel_format()) <= 1);
    }
}

#[test]
fn filter_stack_order_blend_disable_and_clear() {
    let mut s = session(8);
    paint(&mut s);
    let original = flat(&s);
    convert(&mut s);
    s.execute("filter.other.offset", json!({"horizontal": 5, "undefinedAreas": "transparent"})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 3})).unwrap();
    let ab = flat(&s);
    s.execute("layer.smartFilter.move", json!({"index": 1, "to": 0})).unwrap();
    assert_eq!(active_smart(&s).smart_filters[0].command, "filter.blur.gaussianBlur");
    assert!(max_diff(&flat(&s), &ab) > 1e-3, "order matters");
    s.undo();
    assert_eq!(flat(&s), ab);
    // 0 % opacity on both filters = original.
    s.execute("layer.smartFilter.blendingOptions", json!({"index": 0, "opacity": 0})).unwrap();
    s.execute("layer.smartFilter.blendingOptions", json!({"index": 1, "opacity": 0, "blend": "multiply"})).unwrap();
    assert!(max_diff(&flat(&s), &original) < 1e-6);
    assert_eq!(active_smart(&s).smart_filters[1].blend, BlendMode::Multiply);
    assert!(s.execute("layer.smartFilter.blendingOptions", json!({"blend": "nope"})).is_err());
    s.undo();
    s.undo();
    s.execute("layer.smartFilter.disableSmartFilters", json!({})).unwrap();
    assert_eq!(flat(&s), original);
    assert!(!active_smart(&s).filters_enabled);
    s.execute("layer.smartFilter.disableSmartFilters", json!({})).unwrap();
    assert_eq!(flat(&s), ab);
    s.execute("layer.smartFilter.delete", json!({"index": 0})).unwrap();
    assert_eq!(active_smart(&s).smart_filters.len(), 1);
    assert!(s.execute("layer.smartFilter.delete", json!({"index": 5})).is_err());
    s.execute("layer.smartFilter.clearSmartFilters", json!({})).unwrap();
    assert_eq!(flat(&s), original);
    assert!(!s.is_enabled("layer.smartFilter.clearSmartFilters"));
}

/// Issue #466: an explicit `layer` target is checked instead of the active layer, which stays
/// active; without one the commands still follow the active layer (menus).
#[test]
fn smart_filter_commands_check_an_explicit_layer_target() {
    let mut s = session(8);
    paint(&mut s);
    let so = convert(&mut s);
    s.execute("filter.sharpen.smartSharpen", json!({"amount": 65, "radius": 1})).unwrap();
    let curves = s.execute("layer.newAdjustmentLayer.curves", json!({"points": [[0, 0], [255, 255]]})).unwrap()["layer"].as_u64().unwrap();
    let active = |s: &Session| s.active().unwrap().active_layer.unwrap().0;
    assert_eq!(active(&s), curves);
    let filter = |s: &Session| match &s.active().unwrap().doc.layer(LayerId(so)).unwrap().content {
        LayerContent::Smart(sm) => sm.smart_filters[0].clone(),
        other => panic!("not smart: {}", other.kind_name()),
    };
    // No target: the active Curves layer decides, as the menu shows.
    assert!(!s.is_enabled("layer.smartFilter.setParams"));
    assert!(matches!(s.execute("layer.smartFilter.setParams", json!({"params": {"amount": 80}})), Err(EngineError::Disabled(..))));
    let r = s.execute("layer.smartFilter.setParams", json!({"layer": so, "index": 0, "params": {"amount": 80}})).unwrap();
    assert_eq!(r, json!({"layer": so}));
    assert_eq!(filter(&s).params["amount"], json!(80));
    s.execute("layer.smartFilter.setVisible", json!({"layer": so, "visible": false})).unwrap();
    assert!(!filter(&s).visible);
    assert_eq!(active(&s), curves, "the active layer stays");
    // A target that isn't a smart object with filters is still refused, and the active layer stays.
    assert!(matches!(s.execute("layer.smartFilter.setParams", json!({"layer": curves, "params": {}})), Err(EngineError::Disabled(..))));
    assert!(s.execute("layer.smartFilter.setParams", json!({"layer": u64::MAX, "params": {}})).is_err());
    assert_eq!(active(&s), curves);
}

/// #4271: dragging smart filters onto another smart object moves them, ⌥-dragging copies them;
/// one filter or all of them (with the filter mask), each in one undo step.
#[test]
fn smart_filters_move_or_copy_to_another_smart_object() {
    let mut s = session(8);
    paint(&mut s);
    let a = convert(&mut s);
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 48})).unwrap();
    s.execute("filter.other.offset", json!({"horizontal": 5, "undefinedAreas": "transparent"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 3})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    paint(&mut s);
    let b = convert(&mut s);
    let pixel = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    let so = |s: &Session, id: u64| match &s.active().unwrap().doc.layer(LayerId(id)).unwrap().content {
        LayerContent::Smart(sm) => sm.clone(),
        other => panic!("not smart: {}", other.kind_name()),
    };
    let commands = |sm: &SmartObject| sm.smart_filters.iter().map(|f| f.command.clone()).collect::<Vec<_>>();
    let (offset, blur) = ("filter.other.offset", "filter.blur.gaussianBlur");
    assert_eq!(commands(&so(&s, a)), [offset, blur]);
    assert!(so(&s, a).filter_mask.is_some());
    let before = flat(&s);

    // ⌥-drag the blur: B gets a copy (re-rendered), A keeps it.
    s.execute("layer.smartFilter.transfer", json!({"from": a, "to": b, "filter": 1, "copy": true})).unwrap();
    assert_eq!(commands(&so(&s, b)), [blur]);
    assert_eq!(commands(&so(&s, a)), [offset, blur]);
    assert!(so(&s, b).filter_mask.is_none(), "one filter comes without the mask");
    assert!(max_diff(&flat(&s), &before) > 1e-3, "B is blurred");
    s.undo();
    assert!(so(&s, b).smart_filters.is_empty());
    assert_eq!(flat(&s), before);

    // Drag the offset: it moves to the top of B's filters.
    s.redo();
    s.execute("layer.smartFilter.transfer", json!({"from": a, "to": b, "filter": 0})).unwrap();
    assert_eq!(commands(&so(&s, a)), [blur]);
    assert_eq!(commands(&so(&s, b)), [blur, offset]);

    // Drag the Smart Filters row: all of A's filters and its filter mask move to B.
    let mask = so(&s, a).filter_mask;
    s.execute("layer.smartFilter.transfer", json!({"from": a, "to": b})).unwrap();
    assert!(so(&s, a).smart_filters.is_empty() && so(&s, a).filter_mask.is_none());
    assert_eq!(commands(&so(&s, b)), [blur, offset, blur]);
    assert_eq!(so(&s, b).filter_mask, mask);
    s.undo();
    assert_eq!(so(&s, a).smart_filters.len(), 1);
    assert_eq!(so(&s, b).smart_filters.len(), 2);

    // Refused: onto itself, onto a layer that isn't a smart object, a bad index, no filters.
    let transfer = |s: &mut Session, p: Value| s.execute("layer.smartFilter.transfer", p);
    assert!(transfer(&mut s, json!({"from": a, "to": a})).is_err());
    assert!(transfer(&mut s, json!({"from": a, "to": pixel})).is_err());
    assert!(transfer(&mut s, json!({"from": a, "to": b, "filter": 5})).is_err());
    assert!(transfer(&mut s, json!({"from": a, "to": b, "index": 0})).is_err(), "`index` isn't taken for `filter`");
    assert!(transfer(&mut s, json!({"from": pixel, "to": b})).is_err());
    s.execute("layer.smartFilter.clearSmartFilters", json!({"layer": a})).unwrap();
    assert!(transfer(&mut s, json!({"from": a, "to": b})).is_err());
    assert_eq!(so(&s, b).smart_filters.len(), 2, "nothing changed");
}

#[test]
fn selection_becomes_the_filter_mask() {
    let mut s = session(8);
    paint(&mut s);
    let original = flat(&s);
    convert(&mut s);
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 48})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 3})).unwrap();
    assert!(active_smart(&s).filter_mask.is_some());
    let px = flat(&s);
    let at = |v: &Vec<[f32; 4]>, x: i32, y: i32| v[(y * W + x) as usize];
    assert_eq!(at(&px, 30, 20), at(&original, 30, 20), "outside the mask: unfiltered");
    assert_ne!(at(&px, 6, 20), at(&original, 6, 20), "inside the mask: filtered");
    s.execute("layer.smartFilter.disableFilterMask", json!({})).unwrap();
    assert_ne!(at(&flat(&s), 30, 20), at(&original, 30, 20));
    s.execute("layer.smartFilter.deleteFilterMask", json!({})).unwrap();
    assert!(active_smart(&s).filter_mask.is_none());
    assert!(!s.is_enabled("layer.smartFilter.deleteFilterMask"));
    // A Photoshop action deletes the mask Photoshop adds by default: with `ifPresent`, no mask
    // is no step and no error. A layer that isn't a smart object still refuses.
    let steps = s.active().unwrap().history.past_len();
    assert_eq!(s.execute("layer.smartFilter.deleteFilterMask", json!({"ifPresent": true})).unwrap(), Value::Null);
    assert_eq!(s.active().unwrap().history.past_len(), steps);
    s.execute("layer.new.layer", json!({})).unwrap();
    assert!(s.execute("layer.smartFilter.deleteFilterMask", json!({"ifPresent": true})).is_err());
}

/// #5619: deleting (or dragging away) the last smart filter removes the filter mask with it, so
/// the next filter takes the new selection instead of the old one.
#[test]
fn removing_the_last_filter_removes_its_filter_mask() {
    let mut s = session(8);
    paint(&mut s);
    let original = flat(&s);
    let a = convert(&mut s);
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 48})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 3})).unwrap();
    assert!(active_smart(&s).filter_mask.is_some());
    s.execute("layer.smartFilter.delete", json!({})).unwrap();
    assert!(active_smart(&s).filter_mask.is_none(), "the last filter takes its mask along");
    s.execute("select.rect", json!({"x": 20, "y": 0, "width": 20, "height": 48})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 3})).unwrap();
    let px = flat(&s);
    let at = |v: &Vec<[f32; 4]>, x: i32, y: i32| v[(y * W + x) as usize];
    assert_eq!(at(&px, 6, 20), at(&original, 6, 20), "the old selection is not filtered");
    assert_ne!(at(&px, 30, 20), at(&original, 30, 20), "the new selection is filtered");

    // Dragging the only filter to another smart object leaves no mask behind either.
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    paint(&mut s);
    let b = convert(&mut s);
    s.execute("layer.smartFilter.transfer", json!({"from": a, "to": b, "filter": 0})).unwrap();
    let doc = &s.active().unwrap().doc;
    let LayerContent::Smart(sm) = &doc.layer(LayerId(a)).unwrap().content else { panic!("not smart") };
    assert!(sm.smart_filters.is_empty() && sm.filter_mask.is_none());
}

/// Scales `id` to 10 % around the origin and back, returning the composite.
fn shrink_and_grow(s: &mut Session, id: u64) -> Vec<[f32; 4]> {
    s.execute("edit.transform", json!({"layer": id, "matrix": [0.1, 0, 0, 0.1, 0, 0]})).unwrap();
    s.execute("edit.transform", json!({"layer": id, "matrix": [10, 0, 0, 10, 0, 0]})).unwrap();
    flat(s)
}

#[test]
fn transforms_re_render_from_source_losslessly() {
    let mut raster = session(8);
    paint(&mut raster);
    let original = flat(&raster);
    let rid = raster.active().unwrap().active_layer.unwrap().0;
    let raster_result = shrink_and_grow(&mut raster, rid);

    let mut smart = session(8);
    paint(&mut smart);
    let sid = convert(&mut smart);
    // Scaled down, the smart object really is small...
    smart.execute("edit.transform", json!({"layer": sid, "matrix": [0.1, 0, 0, 0.1, 0, 0]})).unwrap();
    let small = active_smart(&smart).cache.unwrap().content_bounds();
    assert!(small.width() <= 7, "{small:?}");
    // ...and scaled back up it is the original again.
    smart.execute("edit.transform", json!({"layer": sid, "matrix": [10, 0, 0, 10, 0, 0]})).unwrap();
    let smart_result = flat(&smart);
    let (es, er) = (mean_diff(&smart_result, &original), mean_diff(&raster_result, &original));
    assert!(es < 1e-6, "smart error {es}");
    assert!(er > 0.02, "raster error {er}");
    // A non-integer move re-renders with bicubic; moving back is exact again.
    smart.execute("edit.transform", json!({"layer": sid, "matrix": [1, 0, 0, 1, 0.5, 0.25]})).unwrap();
    assert!(max_diff(&flat(&smart), &original) > 0.01);
    smart.execute("edit.transform", json!({"layer": sid, "matrix": [1, 0, 0, 1, -0.5, -0.25]})).unwrap();
    assert!(max_diff(&flat(&smart), &original) < 1e-6);
    // Whole-pixel moves (Move tool) shift without re-rendering.
    smart.execute("layer.translate", json!({"dx": 3, "dy": -2})).unwrap();
    assert_eq!(active_smart(&smart).transform, Affine::translate(-3.0, 3.0));
    // Perspective keeps the full projective placement (and stays a smart object).
    smart.execute("edit.transform", json!({"layer": sid, "quad": [[0, 0], [10, 0], [12, 10], [-2, 10]]})).unwrap();
    assert!(active_smart(&smart).perspective.is_some());
}

/// The contents' box centre in document pixels under `sm`'s placement: what an affine placement is
/// centred on, and where the box centre of a projective one maps to.
fn placed_centre(s: &Session, sm: &SmartObject) -> (f64, f64) {
    let b = crate::smart_cmds::source_box(&s.active().unwrap().doc, sm).unwrap();
    placement(sm).apply((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
}

/// The average of the four corners of `sm`'s placement in document pixels: the point Reset
/// Transform keeps (measured in the reference application 2026-11-06, see the #11675 discussion).
/// It is the box centre under an affine placement, and the quad's centre under a projective one.
fn quad_centre(s: &Session, sm: &SmartObject) -> (f64, f64) {
    let b = crate::smart_cmds::source_box(&s.active().unwrap().doc, sm).unwrap();
    let h = placement(sm);
    let (mut x, mut y) = (0.0, 0.0);
    for (u, v) in [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])] {
        let (px, py) = h.apply(u, v);
        x += px;
        y += py;
    }
    (x / 4.0, y / 4.0)
}

/// Layer ▸ Smart Objects ▸ Reset Transform (#11662): 100 % of the contents' own size, no rotation,
/// skew, Distort or Perspective, and the object stays centred where it is.
#[test]
fn reset_transform_restores_100_percent_in_place() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    let fresh = active_smart(&s).cache.unwrap().content_bounds();
    s.execute("edit.transform", json!({"layer": id, "scaleX": 200, "scaleY": 200, "rotate": 30})).unwrap();
    s.execute("layer.translate", json!({"dx": 7, "dy": 4})).unwrap();
    let sm = active_smart(&s);
    assert!(sm.transform.m[0].hypot(sm.transform.m[1]) > 1.5, "the object really is scaled up");
    assert_ne!(sm.transform.m[1], 0.0, "…and rotated");
    let centre = placed_centre(&s, &sm);
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    let after = active_smart(&s);
    assert!(after.perspective.is_none(), "no projective placement left");
    assert_eq!(&after.transform.m[..4], &[1.0, 0.0, 0.0, 1.0], "100 %, square, neither rotated nor skewed");
    let now = placed_centre(&s, &after);
    assert!((now.0 - centre.0).abs() < 1e-6 && (now.1 - centre.1).abs() < 1e-6, "centred where it was: {now:?} vs {centre:?}");
    let r = after.cache.unwrap().content_bounds();
    assert_eq!((r.width(), r.height()), (fresh.width(), fresh.height()), "the contents at their own size");
    // Re-rendered from the source rather than resampled from the rotated pixels: the reset object
    // is exactly the converted layer moved by the same whole-pixel distance.
    let mut control = session(8);
    paint(&mut control);
    convert(&mut control);
    control.execute("layer.translate", json!({"dx": 7, "dy": 4})).unwrap();
    let (got, want) = (flat(&s), flat(&control));
    assert!(max_diff(&got, &want) < 1e-6, "lossless reset (mean {})", mean_diff(&got, &want));
    // Already reset: the second run changes nothing.
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    assert_eq!(active_smart(&s).transform, after.transform, "idempotent");
}

/// Reset Transform takes the Warp back with the transform and keeps the smart filter stack:
/// measured in the reference application 2026-11-06 (an Arc 50 warp came back as no warp at all),
/// see the #11675 discussion.
#[test]
fn reset_transform_clears_the_warp_and_keeps_the_smart_filters() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    s.execute("edit.transform.warp", json!({"style": "arc", "bend": 30})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap();
    let before = active_smart(&s);
    assert!(before.warp.is_some(), "the fixture is warped");
    let r = before.cache.unwrap().content_bounds();
    let (x0, y0, x1, y1) = (f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1));
    s.execute("edit.transform", json!({"layer": id, "rect": [x0, y0, x1, y1], "quad": [[x0, y0], [x1, y0], [x1 - 12.0, y1 - 8.0], [x0, y1]]})).unwrap();
    assert!(active_smart(&s).perspective.is_some(), "Distort keeps a projective placement");
    let centre = quad_centre(&s, &active_smart(&s));
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    let after = active_smart(&s);
    assert!(after.warp.is_none(), "the Warp goes with the transform, as the reference does");
    assert_eq!(after.smart_filters.len(), 1, "the smart filter stack stays");
    assert!(after.perspective.is_none(), "Distort is cleared");
    assert_eq!(&after.transform.m[..4], &[1.0, 0.0, 0.0, 1.0]);
    let now = placed_centre(&s, &after);
    assert!((now.0 - centre.0).abs() < 1e-6 && (now.1 - centre.1).abs() < 1e-6, "centred where it was: {now:?} vs {centre:?}");
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    let again = active_smart(&s);
    assert_eq!(again.transform, after.transform, "idempotent");
    assert!(again.warp.is_none(), "and still unwarpd");
}

/// The centre Reset Transform keeps is the average of the placement's four corners, not the point
/// its box centre maps to: they differ once Distort or Perspective bends the quad, and the
/// reference application keeps the corners' average (measured 2026-11-06, #11675 discussion).
#[test]
fn reset_transform_centres_a_distorted_object_on_its_corner_average() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    let r = active_smart(&s).cache.unwrap().content_bounds();
    let (x0, y0, x1, y1) = (f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1));
    let quad = [[x0 - 10.0, y0 - 6.0], [x1 + 26.0, y0 - 2.0], [x1 + 4.0, y1 + 18.0], [x0 - 16.0, y1 + 8.0]];
    s.execute("edit.transform", json!({"layer": id, "rect": [x0, y0, x1, y1], "quad": quad})).unwrap();
    let sm = active_smart(&s);
    assert!(sm.perspective.is_some(), "a projective placement");
    let corners = quad_centre(&s, &sm);
    let middle = placed_centre(&s, &sm);
    assert!((corners.0 - middle.0).abs() + (corners.1 - middle.1).abs() > 1.0, "the fixture splits the two centres: {corners:?} vs {middle:?}");
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    let after = active_smart(&s);
    assert_eq!(&after.transform.m[..4], &[1.0, 0.0, 0.0, 1.0], "100 %, square");
    assert!(after.perspective.is_none() && after.warp.is_none(), "no projective placement or warp left");
    let now = placed_centre(&s, &after);
    assert!((now.0 - corners.0).abs() < 1e-6 && (now.1 - corners.1).abs() < 1e-6, "centred on the corners: {now:?} vs {corners:?}");
    assert!((now.0 - middle.0).abs() + (now.1 - middle.1).abs() > 1.0, "not on the point the box centre mapped to");
}

/// A stack holding a filter this build can't apply can't be re-rendered without the warp, so Reset
/// Transform refuses the whole step instead of recording the old warped pixels at the new
/// placement: no history state, and placement, warp and stack left exactly as they were.
#[test]
fn reset_transform_refuses_a_stack_it_cannot_re_render() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    s.execute("edit.transform.warp", json!({"style": "arc", "bend": 30})).unwrap();
    s.execute("edit.transform", json!({"scaleX": 160, "scaleY": 160})).unwrap();
    // A smart filter whose command this build doesn't have, as an imported PSD leaves it.
    s.edit("unsupported filter", |doc, active| {
        let LayerContent::Smart(sm) = &mut doc.layer_mut(active.unwrap()).unwrap().content else { panic!("a smart object") };
        sm.smart_filters.push(SmartFilter {
            command: UNSUPPORTED_FILTER.into(),
            params: json!({"name": "Camera Raw Filter"}),
            blend: BlendMode::Normal,
            opacity: 1.0,
            visible: true,
        });
        Ok(())
    })
    .unwrap();
    let before = active_smart(&s);
    assert!(!super::rendering::unapplied_filters(&before).is_empty(), "the fixture's filter can't be applied");
    let states = s.active().unwrap().history.entries().len();
    let err = s.execute("layer.smartObjects.resetTransform", json!({})).unwrap_err().to_string();
    assert!(err.contains("Camera Raw Filter"), "the error names the filter that blocks it: {err}");
    let after = active_smart(&s);
    assert_eq!(after.transform, before.transform, "the placement is left alone");
    assert_eq!(after.warp, before.warp, "the warp is still there");
    assert_eq!(after.smart_filters, before.smart_filters, "so is the stack");
    assert_eq!(s.active().unwrap().history.entries().len(), states, "a refused step records no history state");
    // Only this step is refused: with the stack gone the same object resets normally.
    s.execute("layer.smartFilter.clearSmartFilters", json!({})).unwrap();
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    let cleared = active_smart(&s);
    assert_eq!(&cleared.transform.m[..4], &[1.0, 0.0, 0.0, 1.0], "then the reset goes through");
    assert!(cleared.warp.is_none(), "with the warp");
}

/// Enabled for a smart object only, and one undo step back (#11662).
#[test]
fn reset_transform_needs_a_smart_object_and_undoes_in_one_step() {
    let mut empty = crate::session();
    assert!(!empty.is_enabled("layer.smartObjects.resetTransform"), "no document");
    assert!(empty.execute("layer.smartObjects.resetTransform", json!({})).is_err());
    let mut s = session(8);
    paint(&mut s);
    let plain = s.active().unwrap().active_layer.unwrap().0;
    assert!(!s.is_enabled("layer.smartObjects.resetTransform"), "a pixel layer has no placement to reset");
    assert!(s.execute("layer.smartObjects.resetTransform", json!({"layer": plain})).is_err());
    let id = convert(&mut s);
    assert!(s.is_enabled("layer.smartObjects.resetTransform"));
    s.execute("edit.transform", json!({"layer": id, "matrix": [2, 0, 0, 2, 0, 0]})).unwrap();
    let scaled = active_smart(&s);
    s.execute("layer.smartObjects.resetTransform", json!({})).unwrap();
    assert_eq!(&active_smart(&s).transform.m[..4], &[1.0, 0.0, 0.0, 1.0]);
    s.execute("edit.undo", json!({})).unwrap();
    let back = active_smart(&s);
    assert_eq!(back.transform, scaled.transform, "one history step back to the scaled placement");
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(&active_smart(&s).transform.m[..4], &[1.0, 0.0, 0.0, 1.0], "…and forward again");
    // Hostile targets are refused, never acted on.
    assert!(s.execute("layer.smartObjects.resetTransform", json!({"layer": u64::MAX})).is_err());
    assert!(s.execute("layer.smartObjects.resetTransform", json!({"layer": "nope"})).is_err());
    // A locked layer can't be moved.
    assert_eq!(s.active().unwrap().selected_layers(), &[LayerId(id)]);
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    let locked = active_smart(&s).transform;
    assert!(s.execute("layer.smartObjects.resetTransform", json!({})).is_err());
    assert_eq!(active_smart(&s).transform, locked, "the placement is left alone");
}

#[test]
fn filters_follow_transforms() {
    let mut s = session(16);
    paint(&mut s);
    let id = convert(&mut s);
    s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap();
    let blurred = flat(&s);
    s.execute("edit.transform", json!({"layer": id, "matrix": [2, 0, 0, 2, 0, 0]})).unwrap();
    assert_eq!(active_smart(&s).smart_filters.len(), 1);
    s.execute("edit.transform", json!({"layer": id, "matrix": [0.5, 0, 0, 0.5, 0, 0]})).unwrap();
    assert!(max_diff(&flat(&s), &blurred) < 1e-6, "filter re-applied to the re-rendered source");
}

#[test]
fn edit_contents_updates_the_parent() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    let before = flat(&s);
    let r = s.execute("layer.smartObjects.editContents", json!({})).unwrap();
    let child = r["document"].as_u64().unwrap() as usize;
    assert_eq!(s.active_index(), Some(child));
    assert!(s.is_enabled("layer.smartObjects.saveContents"));
    // Paint the nested document's layer solid red.
    s.edit("paint", |doc, _| {
        let l = &mut doc.layers[0];
        let b = Rect::new(0, 0, 46, 33);
        l.surface_mut().unwrap().fill_rect(b, &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.smartObjects.saveContents", json!({})).unwrap();
    assert!(!s.active().unwrap().is_dirty());
    s.set_active(0);
    let after = flat(&s);
    assert_eq!(after[(20 * W + 10) as usize], [1.0, 0.0, 0.0, 1.0]);
    assert_ne!(after, before);
    s.undo();
    assert_eq!(flat(&s), before, "the update is one undoable step in the parent");
    s.redo();
    // Editing the same smart object again switches to the open document, no second copy.
    let open = s.documents().len();
    let again = s.execute("layer.smartObjects.editContents", json!({})).unwrap();
    assert_eq!((again["document"].as_u64(), s.active_index(), s.documents().len()), (Some(child as u64), Some(child), open));
    // Closing an edited contents document without saving discards the edits (#17250): the "No"
    // of the save prompt closes it with `file.close`, as does every spelling of discard.
    s.set_active(0);
    let revision = s.active().unwrap().revision;
    for close in [json!({}), json!({"save": "discard"}), json!({"save": false})] {
        let child = s.execute("layer.smartObjects.editContents", json!({})).unwrap()["document"].as_u64().unwrap() as usize;
        s.edit("paint2", |doc, _| {
            doc.layers[0].surface_mut().unwrap().fill_rect(Rect::new(0, 0, 46, 33), &[0.0, 0.0, 1.0, 1.0]);
            Ok(())
        })
        .unwrap();
        let mut p = close.clone();
        p["document"] = json!(child);
        s.execute("file.close", p).unwrap();
        assert!(s.smart_links.is_empty(), "{close}");
        s.set_active(0);
        assert_eq!(flat(&s)[(20 * W + 10) as usize], [1.0, 0.0, 0.0, 1.0], "{close}: the smart object keeps its saved contents");
        assert_eq!(s.active().unwrap().revision, revision, "{close}: no Edit Contents step in the parent");
    }
    let d = s.active().unwrap();
    assert!(matches!(d.doc.layer(LayerId(id)).unwrap().content, LayerContent::Smart(_)));
}

#[test]
fn rasterize_and_via_copy() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap();
    let blurred = flat(&s);
    // Via copy: an independent smart object above.
    let copy = s.execute("layer.smartObjects.newSmartObjectViaCopy", json!({})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(LayerId(copy)));
    s.execute("layer.smartFilter.setParams", json!({"params": {"radius": 8}})).unwrap();
    let d = s.active().unwrap();
    let n_smart = d.doc.walk().iter().filter(|(_, _, l)| matches!(l.content, LayerContent::Smart(_))).count();
    assert_eq!(n_smart, 2);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("layer.smartObjects.rasterize", json!({})).unwrap();
    let d = s.active().unwrap();
    assert!(matches!(d.doc.layer(d.active_layer.unwrap()).unwrap().content, LayerContent::Raster(_)));
    assert!(max_diff(&flat(&s), &blurred) <= 1.0 / 255.0 + 1e-6);
    assert!(!s.is_enabled("layer.smartObjects.rasterize"));
}

#[test]
fn pcraft_round_trip_keeps_live_smart_objects() {
    for depth in [8, 16] {
        let mut s = session(depth);
        paint(&mut s);
        convert(&mut s);
        s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 30, "height": 30})).unwrap();
        s.execute("filter.noise.addNoise", json!({"amount": 20, "seed": 3})).unwrap();
        s.execute("layer.smartFilter.blendingOptions", json!({"opacity": 0.5, "blend": "screen"})).unwrap();
        let doc = s.active().unwrap().doc.clone();
        let bytes = photocraft_format::save_to_bytes(&doc, &Default::default()).unwrap();
        let back = photocraft_format::load_from_bytes(&bytes).unwrap();
        let id = s.active().unwrap().active_layer.unwrap();
        let (a, b) = (smart(&doc, id).unwrap(), smart(&back, id).unwrap());
        assert_eq!(a, b, "depth {depth}");
        assert_eq!(b.smart_filters.len(), 2);
        assert!(b.filter_mask.is_some());
        // Still live after loading: re-editing works and matches a fresh render.
        let mut s2 = crate::session();
        s2.add_document(back, None);
        s2.select_layer(id).unwrap();
        s2.execute("layer.smartFilter.setVisible", json!({"index": 1, "visible": false})).unwrap();
        s.execute("layer.smartFilter.setVisible", json!({"index": 1, "visible": false})).unwrap();
        assert_eq!(flat(&s2), flat(&s));
    }
}

#[test]
fn psd_placed_layer_renders_from_lnk2_data() {
    // A PNG embedded the way Photoshop stores placed files: a global lnk2 block keyed by uuid.
    let mut inner = Document::with_background(
        "in",
        Size::new(10, 8),
        photocraft_color::ColorMode::Rgb,
        photocraft_color::SampleType::U8,
        photocraft_color::Color::rgba(0.0, 1.0, 0.0, 1.0),
    );
    inner.layers[0].surface_mut().unwrap().fill_rect(Rect::new(0, 0, 5, 8), &[1.0, 0.0, 0.0, 1.0]);
    let png = photocraft_io::export(&inner, "png", &Default::default()).unwrap().bytes;
    let lnk2 = photocraft_io::linked::encode_linked_file(&photocraft_io::linked::LinkedFile { uuid: "uuid-1".into(), file_name: "in.png".into(), bytes: png });
    let mut s = session(8);
    s.edit("place", |doc, active| {
        doc.metadata.psd_global_blocks.push((*b"8BIM", *b"lnk2", Arc::new(lnk2)));
        // Photoshop's rendering (deliberately different, to see the re-render happen).
        let mut cache = Surface::new(doc.pixel_format());
        cache.fill_rect(Rect::new(20, 10, 40, 26), &[0.0, 0.0, 1.0, 1.0]);
        let mut sm = SmartObject::new(SmartSource::Linked { path: "uuid-1".into() }, Affine { m: [2.0, 0.0, 0.0, 2.0, 20.0, 10.0] }, Some(cache));
        sm.psd_raw = Some(Arc::new(vec![1, 2, 3]));
        let mut l = Layer::new("placed", LayerContent::Smart(sm));
        l.psd_blocks.push((*b"SoLd", Arc::new(vec![1, 2, 3])));
        *active = Some(doc.insert_above(*active, l));
        Ok(())
    })
    .unwrap();
    // Nothing re-renders until something changes (PSD round trips stay byte-stable).
    assert_eq!(active_smart(&s).cache.unwrap().rgba(25, 12), [0.0, 0.0, 1.0, 1.0]);
    s.execute("filter.other.offset", json!({"horizontal": 0})).unwrap();
    let c = active_smart(&s).cache.unwrap();
    assert_eq!(c.rgba(23, 15), [1.0, 0.0, 0.0, 1.0], "left half red, from the source");
    assert_eq!(c.rgba(37, 15), [0.0, 1.0, 0.0, 1.0]);
    assert!(active_smart(&s).psd_raw.is_some(), "filters alone keep the placed-layer block");
    // Embedding resolves the lnk2 data.
    assert!(s.is_enabled("layer.smartObjects.convertToEmbedded"));
    s.execute("layer.smartObjects.convertToEmbedded", json!({})).unwrap();
    assert!(matches!(active_smart(&s).source, SmartSource::Embedded { ref file_name, .. } if file_name == "in.png"));
}

#[test]
fn export_replace_and_linked_contents() {
    let dir = std::env::temp_dir().join(format!("pcraft-smart-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    let out = dir.join("contents.pcraft");
    let r = s.execute("layer.smartObjects.exportContents", json!({"path": out.to_str().unwrap()})).unwrap();
    assert!(photocraft_format::is_pcraft(&std::fs::read(&out).unwrap()));
    assert_eq!(r["converted"], false);
    // Another extension exports the contents in that format.
    for (ext, magic) in [("png", &b"\x89PNG"[..]), ("jpeg", &b"\xFF\xD8\xFF"[..]), ("psd", &b"8BPS"[..])] {
        let other = dir.join(format!("contents.{ext}"));
        let r = s.execute("layer.smartObjects.exportContents", json!({"path": other.to_str().unwrap()})).unwrap();
        assert_eq!(r["converted"], true, "{ext}");
        assert!(std::fs::read(&other).unwrap().starts_with(magic), "{ext}");
    }
    let bad = dir.join("contents.nope");
    assert!(s.execute("layer.smartObjects.exportContents", json!({"path": bad.to_str().unwrap()})).is_err());
    // Replace with a flat PNG.
    let png_doc = Document::with_background(
        "p",
        Size::new(4, 4),
        photocraft_color::ColorMode::Rgb,
        photocraft_color::SampleType::U8,
        photocraft_color::Color::rgba(1.0, 1.0, 0.0, 1.0),
    );
    let png = dir.join("yellow.png");
    std::fs::write(&png, photocraft_io::export(&png_doc, "png", &Default::default()).unwrap().bytes).unwrap();
    s.execute("layer.smartObjects.replaceContents", json!({"path": png.to_str().unwrap()})).unwrap();
    let sm = active_smart(&s);
    assert_eq!(sm.cache.as_ref().unwrap().content_bounds(), Rect::new(-6, 5, -2, 9), "transform kept");
    assert!(s.execute("layer.smartObjects.replaceContents", json!({})).is_err());
    // Linked: write out, edit the file, update.
    let linked = dir.join("linked.png");
    s.execute("layer.smartObjects.convertToLinked", json!({"path": linked.to_str().unwrap()})).unwrap();
    assert!(matches!(active_smart(&s).source, SmartSource::Linked { .. }));
    let mut red = png_doc.clone();
    let rb = red.bounds();
    red.layers[0].surface_mut().unwrap().fill_rect(rb, &[1.0, 0.0, 0.0, 1.0]);
    std::fs::write(&linked, photocraft_io::export(&red, "png", &Default::default()).unwrap().bytes).unwrap();
    s.execute("layer.smartObjects.updateAllModifiedContent", json!({})).unwrap();
    assert_eq!(active_smart(&s).cache.unwrap().rgba(-5, 6), [1.0, 0.0, 0.0, 1.0]);
    s.execute("layer.smartObjects.convertToEmbedded", json!({})).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    // Missing linked file: re-rendering fails cleanly and changes nothing.
    s.execute("layer.smartObjects.relinkToFile", json!({"path": dir.join("gone.png").to_str().unwrap()})).unwrap_err();
    assert!(matches!(active_smart(&s).source, SmartSource::Embedded { .. }));
}

#[test]
fn commands_are_registered_with_catalog_ids() {
    crate::install().unwrap();
    for id in [
        "layer.smartObjects.convertToSmartObject",
        "filter.convertForSmartFilters",
        "layer.smartObjects.newSmartObjectViaCopy",
        "layer.smartObjects.rasterize",
        "layer.smartObjects.editContents",
        "layer.smartObjects.resetTransform",
        "layer.smartObjects.replaceContents",
        "layer.smartObjects.exportContents",
        "layer.smartObjects.updateModifiedContent",
        "layer.smartObjects.updateAllModifiedContent",
        "layer.smartObjects.convertToEmbedded",
        "layer.smartObjects.convertToLinked",
        "layer.smartObjects.relinkToFile",
        "layer.smartFilter.disableSmartFilters",
        "layer.smartFilter.clearSmartFilters",
        "layer.smartFilter.blendingOptions",
        "layer.smartFilter.deleteFilterMask",
        "layer.smartFilter.disableFilterMask",
    ] {
        let spec = crate::commands::find(id).unwrap_or_else(|| panic!("{id}"));
        assert!(!spec.menu.is_empty(), "{id}");
    }
    let s = crate::session();
    assert!(!s.is_enabled("layer.smartObjects.convertToSmartObject"));
    assert!(!s.is_enabled("layer.smartObjects.editContents"));
}

#[test]
fn smart_filter_blur_repeats_the_canvas_edge_like_a_layer_filter() {
    for depth in [8, 32] {
        let fill_canvas = |s: &mut Session| {
            s.edit("setup", |doc, active| {
                let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
                let fmt = surf.format();
                let r = Rect::new(0, 0, W, H);
                let mut data = Vec::new();
                for y in r.y0..r.y1 {
                    for x in r.x0..r.x1 {
                        let v = if (x / 8 + y / 8) % 2 == 0 { 0.2 } else { 0.9 };
                        data.extend(photocraft_raster::from_rgba(&fmt, [v, 0.5, 1.0 - v, 1.0]));
                    }
                }
                surf.write_region(r, &data);
                Ok(())
            })
            .unwrap();
        };
        let mut layer = session(depth);
        fill_canvas(&mut layer);
        layer.execute("filter.blur.gaussianBlur", json!({"radius": 4})).unwrap();
        let mut smart = session(depth);
        fill_canvas(&mut smart);
        convert(&mut smart);
        smart.execute("filter.blur.gaussianBlur", json!({"radius": 4})).unwrap();
        let (a, b) = (flat(&layer), flat(&smart));
        // The corner stays opaque (no transparency fades in from outside the canvas).
        assert!((b[0][3] - 1.0).abs() < 1e-3, "corner alpha {}", b[0][3]);
        assert!(max_diff(&a, &b) < 2.0 / 255.0, "smart re-render matches the layer filter ({depth}-bit)");
    }
}

/// A distorted smart object keeps its fourth corner: through Edit Contents → Save (which
/// re-renders from the source) the placement and the rendered corners don't move.
#[test]
fn distort_survives_edit_contents() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    let r = active_smart(&s).cache.unwrap().content_bounds();
    let (x0, y0, x1, y1) = (r.x0, r.y0, r.x1, r.y1);
    // Distort: only the bottom-right corner moves (in by 12, up by 8): not a parallelogram.
    let quad = json!([[x0, y0], [x1, y0], [x1 - 12, y1 - 8], [x0, y1]]);
    s.execute("edit.transform", json!({"layer": id, "rect": [x0, y0, x1, y1], "quad": quad})).unwrap();
    let placed = active_smart(&s);
    assert!(placed.perspective.is_some(), "Distort keeps a projective placement");
    let before = flat(&s);
    s.execute("layer.smartObjects.editContents", json!({})).unwrap();
    s.execute("layer.smartObjects.saveContents", json!({})).unwrap();
    s.set_active(0);
    assert_eq!(active_smart(&s).perspective, placed.perspective, "the placement survives the save");
    assert!(mean_diff(&before, &flat(&s)) < 0.01, "the re-render matches the distorted look");
    // The bottom-right of the original frame is now empty: the corner really moved in.
    let sm = active_smart(&s);
    let c = sm.cache.as_ref().unwrap();
    assert_eq!(c.rgba(x1 - 2, y1 - 2)[3], 0.0, "no pixels where the corner used to be");
}

/// Warp handles on a distorted smart object sit on its four distorted corners (the warp is mapped
/// through the full projective placement, not its affine approximation), and warping it keeps the
/// Distort placement.
#[test]
fn warp_on_a_distorted_smart_object_follows_the_corners() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    let r = active_smart(&s).cache.unwrap().content_bounds();
    let (x0, y0, x1, y1) = (f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1));
    let quad = [[x0, y0], [x1, y0], [x1 - 12.0, y1 - 8.0], [x0, y1]];
    s.execute("edit.transform", json!({"layer": id, "rect": [x0, y0, x1, y1], "quad": quad})).unwrap();
    let mut sm = active_smart(&s);
    let h = placement(&sm);
    let inv = h.inverse().unwrap();
    let src: Vec<(f64, f64)> = quad.iter().map(|p| inv.apply(p[0], p[1])).collect();
    let b = src.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p.0), b[1].min(p.1), b[2].max(p.0), b[3].max(p.1)]);
    sm.warp = Some(photocraft_geom::warp::Warp::custom(photocraft_geom::warp::BezierMesh::identity(b, 1, 1), b));
    let layer = Layer::new("w", LayerContent::Smart(sm));
    let doc_warp = crate::warp_cmds::smart_warp_doc_space(&layer).unwrap();
    let pts = doc_warp.mesh.unwrap().points;
    for (q, i) in quad.iter().zip([0usize, 3, 15, 12]) {
        let p = pts[i];
        assert!((p[0] - q[0]).abs() < 1e-6 && (p[1] - q[1]).abs() < 1e-6, "corner {i}: {p:?} vs {q:?}");
    }
    // Warping the distorted smart object works and keeps its projective placement.
    let before = active_smart(&s).perspective;
    assert!(before.is_some());
    s.execute("edit.transform.warp", json!({"style": "arc", "bend": 30})).unwrap();
    let after = active_smart(&s);
    assert!(after.warp.is_some());
    assert_eq!(after.perspective, before);
}

/// A `mesh` whose points are exactly the placement leaves a sheared smart object unchanged: its
/// knots span the contents, not the bounding frame of the warp box seen from the contents (#4113).
#[test]
fn identity_mesh_on_a_skewed_smart_object_changes_nothing() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    let r = active_smart(&s).cache.unwrap().content_bounds();
    let (x0, y0, x1, y1) = (f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1));
    let quad = [[x0, y0], [x1, y0 + 10.0], [x1, y1 + 10.0], [x0, y1]];
    s.execute("edit.transform", json!({"layer": id, "rect": [x0, y0, x1, y1], "quad": quad})).unwrap();
    let before = flat(&s);
    let sm = active_smart(&s);
    let (h, b) = (placement(&sm), crate::smart_cmds::source_box(&s.active().unwrap().doc, &sm).unwrap());
    let place = |u: f64, v: f64| {
        let (x, y) = h.apply(b[0] + u * (b[2] - b[0]), b[1] + v * (b[3] - b[1]));
        [x, y]
    };
    let mesh = photocraft_geom::warp::BezierMesh::fit(&place, vec![0.0, 1.0], vec![0.0, 0.25, 1.0]);
    let rect = [x0, y0, x1, y1 + 10.0];
    s.execute("layer.smartObjects.warp", json!({"layer": id, "style": "custom", "rect": rect, "mesh": mesh})).unwrap();
    // In source space the stored warp leaves every point where it was.
    let w = active_smart(&s).warp.unwrap();
    for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.5, 0.3), (0.0, 1.0), (1.0, 1.0)] {
        let (x, y) = (b[0] + u * (b[2] - b[0]), b[1] + v * (b[3] - b[1]));
        let (wx, wy) = w.map(x, y);
        assert!((wx - x).abs() < 0.05 && (wy - y).abs() < 0.05, "({x}, {y}) -> ({wx}, {wy})");
    }
    // A warped smart object samples with the warp's smooth kernel (#17577), not the placement's
    // bicubic, so the pixels differ by that alone (about 0.012); half a pixel off is about 0.06.
    assert!(mean_diff(&before, &flat(&s)) < 0.02, "mean diff {}", mean_diff(&before, &flat(&s)));
}

fn convert_to_layers(s: &mut Session) -> Value {
    s.execute("layer.smartObjects.convertToLayers", json!({})).unwrap()
}

fn active_layer(s: &Session) -> Layer {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().clone()
}

#[test]
fn convert_to_layers_round_trips_a_layer_at_every_depth() {
    for depth in DEPTHS {
        let mut s = session(depth);
        paint(&mut s);
        let id = s.active().unwrap().active_layer.unwrap();
        s.edit("props", |doc, _| {
            let l = doc.layer_mut(id).unwrap();
            l.name = "Sky".into();
            l.opacity = 0.6;
            l.blend = BlendMode::Multiply;
            Ok(())
        })
        .unwrap();
        let before = flat(&s);
        convert(&mut s);
        let smart = flat(&s);
        let r = convert_to_layers(&mut s);
        assert_eq!(r["group"], false, "one layer replaces the smart object");
        let l = active_layer(&s);
        assert_eq!(l.id.0, r["layer"].as_u64().unwrap());
        assert!(matches!(&l.content, LayerContent::Raster(px) if px.format() == s.active().unwrap().doc.pixel_format()), "depth {depth}");
        assert_eq!((l.name.as_str(), l.blend), ("Sky", BlendMode::Multiply));
        assert!((l.opacity - 0.6).abs() < 1e-6);
        assert_eq!(max_diff(&flat(&s), &before), 0.0, "depth {depth}: whole-pixel placement is exact");
        s.undo();
        assert!(matches!(active_layer(&s).content, LayerContent::Smart(_)), "one undoable step");
        assert_eq!(flat(&s), smart);
    }
}

#[test]
fn convert_to_layers_brings_the_contents_patterns_into_the_document() {
    let mut s = session(8);
    s.execute("layer.newFillLayer.pattern", json!({"pattern": "Bricks"})).unwrap();
    let before = flat(&s);
    let pattern_id = s.active().unwrap().doc.patterns[0].id.clone();
    convert(&mut s);
    // As if the smart object had been placed from another file: only its contents own the pattern.
    s.edit("drop patterns", |doc, _| {
        doc.patterns.clear();
        Ok(())
    })
    .unwrap();
    assert!(max_diff(&flat(&s), &before) < 1e-6, "the smart object renders from its own contents");
    convert_to_layers(&mut s);
    assert!(s.active().unwrap().doc.patterns.iter().any(|p| p.id == pattern_id), "the pattern resource reaches the document");
    assert!(max_diff(&flat(&s), &before) < 1e-6, "the unpacked fill keeps its pattern");
    s.undo();
    assert!(s.active().unwrap().doc.patterns.is_empty(), "undo removes the imported pattern");
}

#[test]
fn convert_to_layers_unpacks_several_layers_into_a_group_with_the_smart_layers_properties() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    s.execute("layer.setProps", json!({"layer": id, "name": "Placed", "opacity": 0.5})).unwrap();
    // A second layer inside the contents (Edit Contents, then save).
    let child = s.execute("layer.smartObjects.editContents", json!({})).unwrap()["document"].as_u64().unwrap() as usize;
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.edit("paint", |doc, active| {
        doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 8, 8), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.smartObjects.saveContents", json!({})).unwrap();
    s.execute("file.close", json!({})).unwrap();
    assert_ne!(s.active_index(), Some(child));
    s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 1})).unwrap();
    // Without the filters, the smart object looks exactly like the unpacked group.
    s.execute("layer.smartFilter.disableSmartFilters", json!({})).unwrap();
    let before = flat(&s);
    let r = convert_to_layers(&mut s);
    assert_eq!((r["group"].as_bool(), r["discardedSmartFilters"].as_u64()), (Some(true), Some(2)));
    let g = active_layer(&s);
    assert_eq!((g.name.as_str(), g.blend), ("Placed", BlendMode::Normal), "named after the smart object, isolated");
    assert!((g.opacity - 0.5).abs() < 1e-6);
    let names: Vec<_> = g.children().unwrap().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names.last(), Some(&"Top"));
    assert_eq!(names.len(), 2);
    assert!(max_diff(&flat(&s), &before) <= 1.0 / 255.0 + 1e-6);
    assert!(!s.is_enabled("layer.smartObjects.convertToLayers"), "a group isn't a smart object");
}

#[test]
fn convert_to_layers_keeps_a_smart_layer_mask_on_a_group() {
    let mut s = session(16);
    paint(&mut s);
    convert(&mut s);
    s.execute("layer.layerMask.hideAll", json!({})).unwrap();
    let before = flat(&s);
    assert!(convert_to_layers(&mut s)["group"].as_bool().unwrap(), "the mask can't fold into the layer");
    let g = active_layer(&s);
    assert!(g.mask.is_some() && g.children().unwrap()[0].mask.is_none());
    assert_eq!(max_diff(&flat(&s), &before), 0.0);
}

/// #9753: a smart object isolates its contents, so a knockout inside it stops at its bottom.
/// Folded into the parent stack, it would punch through the layers beneath to the Background; a
/// group keeps the look, as Photoshop's Convert to Layers does. The group takes the smart object's
/// blend mode and opacity, and without a knockout the one layer still folds as before.
#[test]
fn convert_to_layers_keeps_a_knockout_inside_a_group() {
    let fill = |s: &mut Session, r: Rect, rgba: [f32; 4]| {
        s.edit("paint", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap().fill_rect(r, &rgba);
            Ok(())
        })
        .unwrap();
    };
    for knockout in ["none", "shallow", "deep"] {
        for (blend, mode, opacity) in [("normal", BlendMode::Normal, 1.0), ("multiply", BlendMode::Multiply, 0.6)] {
            let case = format!("{knockout}, {blend} at {opacity}");
            let mut s = crate::session();
            s.execute("file.new", json!({"width": W, "height": H})).unwrap();
            fill(&mut s, Rect::new(0, 0, W, H), [0.0, 0.0, 1.0, 1.0]);
            s.execute("layer.new.layer", json!({})).unwrap();
            fill(&mut s, Rect::new(0, 0, W, H), [1.0, 1.0, 0.0, 1.0]);
            s.execute("layer.new.layer", json!({})).unwrap();
            fill(&mut s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
            s.execute("layer.layerStyle.blendingOptions", json!({"knockout": knockout, "fillOpacity": 50})).unwrap();
            let id = convert(&mut s);
            s.execute("layer.setProps", json!({"layer": id, "blend": blend, "opacity": opacity})).unwrap();
            let before = flat(&s);
            let r = convert_to_layers(&mut s);
            let g = active_layer(&s);
            assert!(max_diff(&flat(&s), &before) <= 1.0 / 255.0 + 1e-6, "{case}: the look is kept");
            assert_eq!(g.blend, mode, "{case}");
            if knockout == "none" {
                // Fill opacity on the one layer folds into it unchanged, as before #9753.
                assert_eq!(r["group"], false, "{case}: folds into one layer");
                assert!((g.opacity - opacity).abs() < 1e-6, "{case}: opacity {}", g.opacity);
                continue;
            }
            assert_eq!(r["group"], true, "{case}: the contents stay isolated");
            assert!((g.opacity - opacity).abs() < 1e-6, "{case}: the group's opacity {}", g.opacity);
            assert_eq!(g.children().unwrap()[0].advanced.knockout.name(), knockout, "{case}: the knockout setting survives");
        }
    }
}

#[test]
fn convert_to_layers_applies_the_placement() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    s.execute("edit.transform", json!({"layer": id, "matrix": [0.5, 0, 0, 0.5, 10.25, 3]})).unwrap();
    let before = flat(&s);
    convert_to_layers(&mut s);
    let l = active_layer(&s);
    assert!(matches!(l.content, LayerContent::Raster(_)));
    assert!(mean_diff(&flat(&s), &before) < 2e-3, "{}", mean_diff(&flat(&s), &before));
    // Distort keeps the projective placement for pixels.
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    s.execute("edit.transform", json!({"layer": id, "quad": [[0, 0], [30, 0], [36, 30], [-4, 30]]})).unwrap();
    let before = flat(&s);
    convert_to_layers(&mut s);
    assert!(mean_diff(&flat(&s), &before) < 2e-3);
}

#[test]
fn convert_to_layers_rejects_what_it_cannot_unpack() {
    let mut s = session(8);
    assert!(!s.is_enabled("layer.smartObjects.convertToLayers"));
    assert!(s.execute("layer.smartObjects.convertToLayers", json!({})).is_err());
    paint(&mut s);
    let raster = s.active().unwrap().active_layer.unwrap().0;
    let id = convert(&mut s);
    // Bad targets fail without panicking: a pixel layer, a missing layer.
    for p in [json!({"layer": raster}), json!({"layer": u64::MAX})] {
        assert!(s.execute("layer.smartObjects.convertToLayers", p).is_err());
    }
    // A warp can't be applied to the unpacked layers: an error, and the document is unchanged.
    s.execute("edit.transform.warp", json!({"layer": id, "style": "arc", "bend": 30})).unwrap();
    let steps = s.active().unwrap().history.entries().len();
    assert!(s.execute("layer.smartObjects.convertToLayers", json!({})).is_err());
    assert_eq!(s.active().unwrap().history.entries().len(), steps);
}

#[test]
fn convert_to_layers_conforms_the_contents_to_the_document_mode_and_depth() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    // The contents stay 8-bit RGB while the document becomes 16-bit grayscale.
    s.execute("image.mode.bits16", json!({})).unwrap();
    s.execute("image.mode.grayscale", json!({})).unwrap();
    convert_to_layers(&mut s);
    let fmt = s.active().unwrap().doc.pixel_format();
    assert!(matches!(&active_layer(&s).content, LayerContent::Raster(px) if px.format().mode == fmt.mode && px.format().sample == fmt.sample));
}

fn deny_contents_paths(cmd: &str, p: &Value) -> Result<()> {
    if matches!(cmd, "layer.smartObjects.editContents" | "layer.smartObjects.convertToLayers" | "layer.smartObjects.saveContents") && p.get("path").is_some() {
        return Err(other(format!("source path refused: {cmd}: {}", p["path"])));
    }
    Ok(())
}

#[test]
fn automation_smart_contents_accepts_memory_sources_and_explicit_targets() {
    for (depth, psd_uuid) in [(8, false), (16, true), (32, false)] {
        let mut s = session(depth);
        paint(&mut s);
        let id = convert(&mut s);
        if psd_uuid {
            s.edit("PSD source", |doc, _| {
                let SmartSource::Embedded { file_name, bytes } = smart(doc, LayerId(id))?.source.clone() else { panic!() };
                let linked = photocraft_io::linked::LinkedFile { uuid: "embedded-id".into(), file_name, bytes: bytes.to_vec() };
                doc.metadata.psd_global_blocks.push((*b"8BIM", *b"lnk2", Arc::new(photocraft_io::linked::encode_linked_file(&linked))));
                smart_mut(doc, LayerId(id))?.source = SmartSource::Linked { path: linked.uuid };
                Ok(())
            })
            .unwrap();
        }
        // An explicit smart-object target must work while a pixel layer is selected.
        let raster = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
        s.authorize = Some(deny_contents_paths);
        let child = s.execute("layer.smartObjects.editContents", json!({"layer": id})).unwrap()["document"].as_u64().unwrap() as usize;
        assert_eq!(s.active().unwrap().doc.depth.bits(), depth as u32);
        assert!(s.active().unwrap().path.is_none());
        assert_eq!(s.documents()[0].active_layer, Some(LayerId(raster)));
        s.close(child).unwrap();
        let r = s.execute("layer.smartObjects.convertToLayers", json!({"layer": id})).unwrap();
        assert!(matches!(s.active().unwrap().doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap().content, LayerContent::Raster(_)));
    }
}

fn contents_file() -> std::path::PathBuf {
    let doc = Document::with_background(
        "source",
        Size::new(4, 4),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_color::Color::rgb(1.0, 0.0, 0.0),
    );
    let path = std::env::temp_dir().join(format!("pcraft-contents-{}-{}.pcraft", std::process::id(), doc.id.0));
    std::fs::write(&path, encode_source(&doc).unwrap()).unwrap();
    path
}

#[test]
fn automation_smart_contents_refuses_disk_sources_before_changes() {
    let path = contents_file();
    let source_bytes = std::fs::read(&path).unwrap();
    for cmd in ["layer.smartObjects.editContents", "layer.smartObjects.convertToLayers"] {
        let mut s = session(8);
        paint(&mut s);
        let id = convert(&mut s);
        let sibling = s
            .edit("linked sources", |doc, _| {
                let source = SmartSource::Linked { path: path.to_string_lossy().into_owned() };
                smart_mut(doc, LayerId(id))?.source = source.clone();
                let mut cache = Surface::new(doc.pixel_format());
                cache.fill_rect(Rect::new(0, 0, 4, 4), &[0.0, 0.0, 1.0, 1.0]);
                let sibling = Layer::new("linked sibling", LayerContent::Smart(SmartObject::new(source, Affine::IDENTITY, Some(cache))));
                let sid = sibling.id;
                doc.layers.insert(0, sibling);
                Ok(sid)
            })
            .unwrap();
        s.authorize = Some(deny_contents_paths);
        let before = s.active().unwrap().doc.clone();
        let revision = s.active().unwrap().revision;
        let history = s.active().unwrap().history.entries().len();
        let error = s.execute(cmd, json!({"layer": id})).unwrap_err().to_string();
        // The error Debug-quotes the path (doubled backslashes on Windows), so match its file name.
        assert!(error.contains("source path refused") && error.contains(path.file_name().unwrap().to_str().unwrap()), "{error}");
        assert!(Arc::ptr_eq(&before, &s.active().unwrap().doc));
        assert_eq!((s.documents().len(), s.active().unwrap().revision, s.active().unwrap().history.entries().len()), (1, revision, history));

        // Human commands retain their linked-file behavior. Returning to an already-open child
        // reads no source, and saving it updates only its parent layer, never a linked sibling.
        s.authorize = None;
        let r = s.execute(cmd, json!({"layer": id})).unwrap();
        if cmd.ends_with("editContents") {
            let child = r["document"].as_u64().unwrap() as usize;
            s.set_active(0);
            s.authorize = Some(deny_contents_paths);
            let again = s.execute(cmd, json!({"layer": id})).unwrap();
            assert_eq!(again["document"], r["document"]);
            assert_eq!(s.documents().len(), 2);
            s.execute("image.adjustments.invert", json!({})).unwrap();
            s.execute("layer.smartObjects.saveContents", json!({})).unwrap();
            assert!(!s.active().unwrap().is_dirty());
            let parent = &s.documents()[0].doc;
            assert!(matches!(smart(parent, LayerId(id)).unwrap().source, SmartSource::Embedded { .. }));
            assert_eq!(smart(parent, sibling).unwrap().cache.as_ref().unwrap().rgba(1, 1), [0.0, 0.0, 1.0, 1.0]);
            s.close(child).unwrap();
        } else {
            assert_eq!(s.active().unwrap().doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap().surface().unwrap().rgba(-5, 6), [1.0, 0.0, 0.0, 1.0]);
        }
    }
    assert_eq!(std::fs::read(&path).unwrap(), source_bytes, "committing contents does not overwrite the linked file");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn automation_smart_contents_checks_nested_reads_at_nontrivial_placements() {
    let path = contents_file();
    for (scale, psd_uuid, allowed) in [(1.0, false, true), (1.5, false, false), (1.5, true, true)] {
        let mut inner = Document::new("inner", Size::new(4, 4), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        let source_path = if psd_uuid {
            let linked =
                photocraft_io::linked::LinkedFile { uuid: "nested-id".into(), file_name: "source.pcraft".into(), bytes: std::fs::read(&path).unwrap() };
            inner.metadata.psd_global_blocks.push((*b"8BIM", *b"lnk2", Arc::new(photocraft_io::linked::encode_linked_file(&linked))));
            linked.uuid
        } else {
            path.to_string_lossy().into_owned()
        };
        let mut cache = Surface::new(inner.pixel_format());
        cache.fill_rect(Rect::new(0, 0, 4, 4), &[0.0, 0.0, 1.0, 1.0]);
        let nested =
            Layer::new("nested", LayerContent::Smart(SmartObject::new(SmartSource::Linked { path: source_path }, Affine::IDENTITY, Some(cache.clone()))));
        inner.layers.push(Layer::group("group", vec![nested]));
        let mut parent = Document::new("parent", Size::new(8, 8), inner.mode, inner.depth);
        parent.layers.push(Layer::new(
            "outer",
            LayerContent::Smart(SmartObject::new(
                SmartSource::Embedded { file_name: "inner.pcraft".into(), bytes: Arc::new(encode_source(&inner).unwrap()) },
                Affine { m: [scale, 0.0, 0.0, scale, 0.0, 0.0] },
                Some(cache),
            )),
        ));
        let mut s = crate::session();
        s.add_document(parent, None);
        s.authorize = Some(deny_contents_paths);
        let before = s.active().unwrap().doc.clone();
        let r = s.execute("layer.smartObjects.convertToLayers", json!({}));
        if !allowed {
            assert!(r.unwrap_err().to_string().contains("source path refused"));
            assert!(Arc::ptr_eq(&before, &s.active().unwrap().doc));
            assert_eq!(s.active().unwrap().revision, 1);
        } else {
            r.unwrap();
            let sm = s
                .active()
                .unwrap()
                .doc
                .walk()
                .into_iter()
                .find_map(|(_, _, l)| match &l.content {
                    LayerContent::Smart(sm) => Some(sm),
                    _ => None,
                })
                .unwrap();
            assert_eq!(sm.cache.as_ref().unwrap().rgba(1, 1), if psd_uuid { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] });
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn automation_smart_contents_malformed_embedded_sources_leave_documents_unchanged() {
    for cmd in ["layer.smartObjects.editContents", "layer.smartObjects.convertToLayers"] {
        let mut s = session(8);
        paint(&mut s);
        let id = convert(&mut s);
        s.edit("bad source", |doc, _| {
            smart_mut(doc, LayerId(id))?.source = SmartSource::Embedded { file_name: "broken.psd".into(), bytes: Arc::new(b"8BPS".to_vec()) };
            Ok(())
        })
        .unwrap();
        s.authorize = Some(deny_contents_paths);
        let before = s.active().unwrap().doc.clone();
        let revision = s.active().unwrap().revision;
        assert!(s.execute(cmd, json!({})).is_err());
        assert!(Arc::ptr_eq(&before, &s.active().unwrap().doc));
        assert_eq!((s.documents().len(), s.active().unwrap().revision), (1, revision));
    }
}

#[test]
fn inspect_reports_the_smart_source() {
    // A PSD placed layer: its file in the global `lnk2` block, the layer linked to its uuid.
    let inner = Document::with_background(
        "in",
        Size::new(4, 4),
        photocraft_color::ColorMode::Rgb,
        photocraft_color::SampleType::U8,
        photocraft_color::Color::rgba(0.0, 1.0, 0.0, 1.0),
    );
    let png = photocraft_io::export(&inner, "png", &Default::default()).unwrap().bytes;
    let lnk2 = photocraft_io::linked::encode_linked_file(&photocraft_io::linked::LinkedFile { uuid: "uuid-1".into(), file_name: "in.png".into(), bytes: png });
    let mut s = session(8);
    s.edit("place", |doc, active| {
        doc.metadata.psd_global_blocks.push((*b"8BIM", *b"lnk2", Arc::new(lnk2)));
        let sm = SmartObject::new(SmartSource::Linked { path: "uuid-1".into() }, Affine::IDENTITY, None);
        *active = Some(doc.insert_above(*active, Layer::new("front", LayerContent::Smart(sm))));
        Ok(())
    })
    .unwrap();
    let source = |s: &Session| crate::inspect::layer(s.active().unwrap().doc.layer(s.active().unwrap().active_layer.unwrap()).unwrap())["smartSource"].clone();
    let front = source(&s);
    assert_eq!(front, json!({"kind": "linked", "path": "uuid-1"}));
    // The document's info knows the file is embedded in the PSD (a `liFD` item) and says so,
    // with its file name; the uuid stays its key.
    let info = crate::inspect::document(s.active().unwrap());
    assert_eq!(info["layers"][0]["smartSource"], json!({"kind": "embedded", "fileName": "in.png", "uuid": "uuid-1"}));
    // A duplicate shares the file; New Smart Object via Copy gets its own.
    s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(source(&s), front, "a duplicate shares its source");
    s.execute("layer.smartObjects.newSmartObjectViaCopy", json!({})).unwrap();
    assert_eq!(source(&s), json!({"kind": "embedded", "fileName": "in.png"}), "via copy embeds its own");

    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    assert_eq!(source(&s)["kind"], "embedded");
    assert!(source(&s)["fileName"].is_string());
}

#[test]
fn displace_smart_filter_reads_its_map_path_on_re_render() {
    let dir = std::env::temp_dir().join(format!("pcraft-displace-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A white map displaces by the full scale; mid-grey would not move anything.
    let white = Document::with_background(
        "map",
        Size::new(W as u32, H as u32),
        photocraft_color::ColorMode::Rgb,
        photocraft_color::SampleType::U8,
        photocraft_color::Color::rgba(1.0, 1.0, 1.0, 1.0),
    );
    let map = dir.join("white.png");
    std::fs::write(&map, photocraft_io::export(&white, "png", &Default::default()).unwrap().bytes).unwrap();
    for depth in DEPTHS {
        let mut s = session(depth);
        paint(&mut s);
        convert(&mut s);
        let before = flat(&s);
        s.execute("filter.distort.displace", json!({"horizontal": 8, "vertical": 8, "mapPath": map.to_str().unwrap()})).unwrap();
        assert!(max_diff(&before, &flat(&s)) > 0.1, "the smart filter displaced the pixels at {depth}-bit");
        // A later re-render (here: hide and show the filter) reads the map again.
        s.execute("layer.smartFilter.setVisible", json!({"index": 0, "visible": false})).unwrap();
        assert_eq!(max_diff(&before, &flat(&s)), 0.0, "hidden at {depth}-bit");
        s.execute("layer.smartFilter.setVisible", json!({"index": 0, "visible": true})).unwrap();
        assert!(max_diff(&before, &flat(&s)) > 0.1, "shown again at {depth}-bit");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Clouds and Difference Clouds on a smart object are smart filters, as in Photoshop, and keep
/// the colours they were drawn with: re-rendering after the colours change gives the same clouds.
#[test]
fn clouds_on_a_smart_object_are_smart_filters_with_their_colours() {
    for depth in DEPTHS {
        let mut s = session(depth);
        paint(&mut s);
        s.execute("filter.convertForSmartFilters", json!({})).unwrap();
        s.tools.foreground = [1.0, 0.0, 0.0, 1.0];
        s.tools.background = [0.0, 0.0, 1.0, 1.0];
        s.execute("filter.render.clouds", json!({"seed": 5})).unwrap();
        s.execute("filter.render.differenceClouds", json!({"seed": 9})).unwrap();
        let sm = active_smart(&s);
        let commands: Vec<&str> = sm.smart_filters.iter().map(|f| f.command.as_str()).collect();
        assert_eq!(commands, ["filter.render.clouds", "filter.render.differenceClouds"]);
        assert_eq!(sm.smart_filters[0].params["foreground"], json!([1.0, 0.0, 0.0, 1.0]));
        assert_eq!(sm.smart_filters[1].params["background"], json!([0.0, 0.0, 1.0, 1.0]));
        // Red-to-blue clouds, and their difference, have no green: they fill the object (painted
        // from (-6, 5) to (40, 38)) over the white background.
        let rendered = flat(&s);
        let object: Vec<[f32; 4]> = (5..38).flat_map(|y| (0..40).map(move |x| (y * W + x) as usize)).map(|i| rendered[i]).collect();
        assert!(object.iter().all(|p| p[1] < 0.02), "depth {depth}");
        assert!(max_diff(&object, &vec![object[0]; object.len()]) > 0.05, "the clouds vary");
        s.tools.foreground = [0.0, 1.0, 0.0, 1.0];
        s.execute("layer.smartFilter.setParams", json!({"index": 1, "params": {"seed": 9}})).unwrap();
        assert!(max_diff(&flat(&s), &rendered) < 1e-6, "depth {depth}: same params, same clouds");
        s.undo();
        s.undo();
        assert_eq!(active_smart(&s).smart_filters.len(), 1);
    }
}

/// Render filters on a smart object work within the object, as in Photoshop (and as PSD stores
/// them): Lens Flare's centre is a fraction of the object's bounds, not of the canvas.
#[test]
fn lens_flare_centres_on_the_smart_object() {
    let mut s = session(8);
    let block = Rect::new(32, 24, W, H);
    s.edit("setup", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let px = photocraft_raster::from_rgba(&fmt, [0.1, 0.1, 0.1, 1.0]);
        surf.write_region(block, &px.repeat((block.width() * block.height()) as usize));
        Ok(())
    })
    .unwrap();
    convert(&mut s);
    s.execute("filter.render.lensFlare", json!({"centerX": 0.5, "centerY": 0.5, "lens": "prime105"})).unwrap();
    // The centre of the brightest pixels inside the object (the canvas around it is white).
    let px = flat(&s);
    let inside: Vec<(i32, i32, f32)> =
        (block.y0..block.y1).flat_map(|y| (block.x0..block.x1).map(move |x| (x, y))).map(|(x, y)| (x, y, px[(y * W + x) as usize][1])).collect();
    let peak = inside.iter().map(|p| p.2).fold(0.0, f32::max);
    let core: Vec<_> = inside.iter().filter(|p| p.2 >= peak - 0.02).collect();
    let (x, y) = (core.iter().map(|p| p.0).sum::<i32>() / core.len() as i32, core.iter().map(|p| p.1).sum::<i32>() / core.len() as i32);
    assert!((x - 48).abs() <= 1 && (y - 36).abs() <= 1, "flare at {x},{y}, the object's centre is 48,36");
}

/// Moving a smart object moves its Clouds and Fibers with it: the pattern is anchored at the
/// object, not at the canvas, so re-rendering after the move doesn't change the texture.
#[test]
fn clouds_and_fibers_move_with_the_smart_object() {
    for (command, params) in [("filter.render.clouds", json!({"seed": 3})), ("filter.render.fibers", json!({"seed": 3}))] {
        let mut s = session(8);
        paint(&mut s);
        let id = convert(&mut s);
        s.execute(command, params).unwrap();
        let before = flat(&s);
        s.execute("edit.transform", json!({"layer": id, "matrix": [1, 0, 0, 1, 8, 6]})).unwrap();
        let after = flat(&s);
        // Inside the object (painted from (-6, 5) to (40, 38)) both before and after the move.
        for y in 8..30 {
            for x in 2..30 {
                let (a, b) = (before[(y * W + x) as usize], after[((y + 6) * W + x + 8) as usize]);
                assert!((0..4).all(|c| (a[c] - b[c]).abs() < 1e-3), "{command} at {x},{y}: {a:?} vs {b:?}");
            }
        }
    }
}

/// The native-source digest cache keys by allocation without keeping sources alive, never
/// returns a digest for different bytes, and stays within its capacity.
#[test]
fn native_digest_cache_is_bounded_weak_and_never_stale() {
    let mut cache = NativeDigests::new(4);
    let source = Arc::new(b"%PDF-1.7\nfirst".to_vec());
    let digest = *blake3::hash(&source).as_bytes();
    assert_eq!(cache.get(&source), None);
    cache.insert(&source, digest);
    assert_eq!(cache.get(&source), Some(digest));
    assert_eq!(Arc::strong_count(&source), 1, "the cache must not own the source");
    // Equal bytes in another allocation are a different identity: verified separately.
    let copy = Arc::new(source.as_ref().clone());
    assert_eq!(cache.get(&copy), None);
    // A dropped source's entry is pruned; a new source of the same length is never served
    // the old digest, even if the allocator reuses the buffer.
    drop(copy);
    let address = Arc::as_ptr(&source);
    drop(source);
    let replacement = Arc::new(b"%PDF-1.7\nother".to_vec());
    assert_ne!(Arc::as_ptr(&replacement), address, "the entry pins the old header address");
    assert_eq!(cache.get(&replacement), None);
    assert!(cache.entries.is_empty(), "dead entries are pruned");
    // Capacity is a hard bound with least-recently-used eviction.
    let live: Vec<Arc<Vec<u8>>> = (0..10u8).map(|n| Arc::new(vec![n; 8])).collect();
    for bytes in &live {
        cache.insert(bytes, *blake3::hash(bytes).as_bytes());
        assert!(cache.entries.len() <= 4);
    }
    assert!(live[..6].iter().all(|bytes| cache.get(bytes).is_none()));
    assert!(live[6..].iter().all(|bytes| cache.get(bytes) == Some(*blake3::hash(bytes).as_bytes())));
    assert!(live.iter().all(|bytes| Arc::strong_count(bytes) == 1));
    let mut disabled = NativeDigests::new(0);
    disabled.insert(&live[0], [0; 32]);
    assert!(disabled.entries.is_empty());
}

/// Commands edit sources copy-on-write. The cache keys by allocation, so it is only sound if a
/// remembered allocation can never be changed in place. A live `Weak` guarantees that:
/// `Arc::get_mut` refuses and `Arc::make_mut` moves the bytes to a new allocation (a miss), both
/// for a uniquely held source and for one shared with another document. Lookups also refresh
/// recency, so a source in active use is not evicted by newer one-off reads.
#[test]
fn native_digest_cache_misses_after_copy_on_write_and_keeps_recently_used_sources() {
    let mut cache = NativeDigests::new(2);
    let mut unique = Arc::new(b"%PDF-1.7\nunique".to_vec());
    let before = *blake3::hash(&unique).as_bytes();
    cache.insert(&unique, before);
    assert!(Arc::get_mut(&mut unique).is_none(), "a remembered allocation cannot be edited in place");
    let old_address = Arc::as_ptr(&unique);
    Arc::make_mut(&mut unique).extend_from_slice(b" edited");
    assert_ne!(Arc::as_ptr(&unique), old_address, "copy-on-write moved the edited bytes");
    assert_eq!(cache.get(&unique), None, "the edited source must be hashed again");
    // The entry for the old allocation is dead (its bytes are gone) and is pruned.
    assert!(cache.entries.is_empty());
    let mut shared = Arc::new(b"%PDF-1.7\nshared".to_vec());
    let other_document = Arc::clone(&shared);
    let digest = *blake3::hash(&shared).as_bytes();
    cache.insert(&shared, digest);
    Arc::make_mut(&mut shared).push(b'!');
    assert_eq!(cache.get(&shared), None);
    assert_eq!(cache.get(&other_document), Some(digest), "the untouched copy keeps its digest");
    assert_eq!(Arc::strong_count(&other_document), 1, "only the other document owns it");
    // Recency: `get` moves an entry to the back, so the next insert evicts the other one.
    let newer = Arc::new(vec![1u8; 4]);
    cache.insert(&newer, [1; 32]);
    assert_eq!(cache.get(&other_document), Some(digest));
    let newest = Arc::new(vec![2u8; 4]);
    cache.insert(&newest, [2; 32]);
    assert_eq!(cache.get(&other_document), Some(digest), "a recently read source survives eviction");
    assert_eq!(cache.get(&newer), None, "the least recently used entry was evicted");
    // A remembered source's buffer is released with its last owner: only a dead Weak remains.
    let weak = Arc::downgrade(&newest);
    drop(newest);
    assert!(weak.upgrade().is_none());
}

/// `replace` makes `params` the filter's whole settings, so a key the edit left out stops
/// applying; without it the params merge, as partial edits rely on. Either way it is one undo.
#[test]
fn set_params_replace_drops_the_keys_it_leaves_out() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    s.execute("image.adjustments.channelMixer", json!({"monochrome": true, "gray": [30, 30, 40, 0]})).unwrap();
    let params = |s: &Session| active_smart(s).smart_filters[0].params.clone();

    s.execute("layer.smartFilter.setParams", json!({"params": {"monochrome": false}})).unwrap();
    assert_eq!(params(&s), json!({"monochrome": false, "gray": [30, 30, 40, 0]}), "merged by default");

    let edit = json!({"monochrome": false, "red": [70, 30, 0, 0]});
    s.execute("layer.smartFilter.setParams", json!({"params": edit, "replace": true})).unwrap();
    assert_eq!(params(&s), edit, "replaced");

    s.undo();
    assert_eq!(params(&s), json!({"monochrome": false, "gray": [30, 30, 40, 0]}));
}

/// `replace` also holds for Shape Blur, whose settings otherwise merge before its shape resolves.
#[test]
fn set_params_replace_drops_a_shape_blur_radius_it_leaves_out() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    s.execute("filter.blur.shapeBlur", json!({"radius": 5, "shape": "circle"})).unwrap();
    let params = |s: &Session| active_smart(s).smart_filters[0].params.clone();

    s.execute("layer.smartFilter.setParams", json!({"params": {"shape": "circle"}})).unwrap();
    assert_eq!(params(&s)["radius"], json!(5), "merged by default");

    s.execute("layer.smartFilter.setParams", json!({"params": {"shape": "circle"}, "replace": true})).unwrap();
    assert!(params(&s).get("radius").is_none(), "replaced: {}", params(&s));
}

/// Mean absolute horizontal gradient of the first channel over `r`: high where the texture is sharp.
fn roughness(px: &[[f32; 4]], r: Rect) -> f32 {
    let n = ((r.x1 - r.x0 - 1) * (r.y1 - r.y0)) as f32;
    (r.y0..r.y1)
        .flat_map(|y| (r.x0..r.x1 - 1).map(move |x| (x, y)))
        .map(|(x, y)| (px[(y * W + x) as usize][0] - px[(y * W + x + 1) as usize][0]).abs())
        .sum::<f32>()
        / n
}

/// A Blur Gallery pin is a fraction of the smart object, so moving the object (which re-renders
/// the filter from the source) moves the blur with it instead of leaving it on the canvas. Two pins
/// of different strengths, so a pin that stayed on the canvas would show: the blurred and the sharp
/// region differ before the move, and both move with the object.
#[test]
fn blur_gallery_pins_move_with_the_smart_object() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    s.execute("filter.blurGallery.fieldBlur", json!({"pins": [{"x": 0.25, "y": 0.25, "blur": 12.0}, {"x": 0.75, "y": 0.75, "blur": 0.0}]})).unwrap();
    let before = flat(&s);
    // The object spans (0,5)-(40,38): the strong pin sits near (10,13), the weak one near (30,29).
    let (strong, weak) = (Rect::new(6, 9, 15, 18), Rect::new(26, 25, 35, 34));
    assert!(roughness(&before, weak) > roughness(&before, strong) * 1.5, "the regions must differ before the move");
    s.execute("edit.transform", json!({"layer": id, "matrix": [1, 0, 0, 1, 8, 6], "interpolation": "nearest"})).unwrap();
    let after = flat(&s);
    for y in 18..30 {
        for x in 14..30 {
            let (a, b) = (before[(y * W + x) as usize], after[((y + 6) * W + x + 8) as usize]);
            assert!((0..4).all(|c| (a[c] - b[c]).abs() < 0.02), "at {x},{y}: {a:?} vs {b:?}");
        }
    }
    let moved = |r: Rect| Rect::new(r.x0 + 8, r.y0 + 6, r.x1 + 8, r.y1 + 6);
    assert!(roughness(&after, moved(weak)) > roughness(&after, moved(strong)) * 1.5, "and after it, at the object's new place");
}

/// A Blur Gallery filter records the space its pins are fractions of: the object for a new one (unless the caller said
/// otherwise), so a later reading doesn't depend on a default that could change.
#[test]
fn a_new_blur_gallery_filter_records_the_space_of_its_pins() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    s.execute("filter.blurGallery.fieldBlur", json!({"pins": [{"x": 0.5, "y": 0.5, "blur": 6.0}]})).unwrap();
    s.execute("filter.blurGallery.fieldBlur", json!({"pinSpace": "canvas", "pins": [{"x": 0.5, "y": 0.5, "blur": 6.0}]})).unwrap();
    s.execute("filter.blur.gaussianBlur", json!({"radius": 2.0})).unwrap();
    let filters = &active_smart(&s).smart_filters;
    assert_eq!(filters[0].params[PIN_SPACE], json!(PIN_SPACE_OBJECT));
    assert_eq!(filters[1].params[PIN_SPACE], json!("canvas"), "a choice made is kept");
    assert!(filters[2].params.get(PIN_SPACE).is_none(), "other filters record none");
}

/// A Blur Gallery filter saved before pins followed the object (no `pinSpace`) keeps its canvas fractions: the object
/// sits in the lower half of the canvas, so the same tilt-shift sharpens the canvas centre when recorded without the
/// space and the object's centre when recorded with it.
#[test]
fn a_blur_gallery_filter_without_a_pin_space_keeps_canvas_fractions() {
    let mut s = session(8);
    let block = Rect::new(0, 24, W, H);
    s.edit("setup", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let mut data = Vec::new();
        for y in block.y0..block.y1 {
            for x in block.x0..block.x1 {
                let v = if (x + y) % 2 == 0 { 0.0 } else { 1.0 };
                data.extend(photocraft_raster::from_rgba(&fmt, [v, v, v, 1.0]));
            }
        }
        surf.write_region(block, &data);
        Ok(())
    })
    .unwrap();
    convert(&mut s);
    let tilt = json!({"centerX": 0.5, "centerY": 0.5, "blur": 10.0, "focus": 0.2, "transition": 0.3});
    s.execute("filter.blurGallery.tiltShift", tilt.clone()).unwrap();
    assert_eq!(active_smart(&s).smart_filters[0].params[PIN_SPACE], json!(PIN_SPACE_OBJECT));
    let sharp = |px: &[[f32; 4]], y: i32| (0..W - 1).map(|x| (px[(y * W + x) as usize][1] - px[(y * W + x + 1) as usize][1]).abs()).sum::<f32>();
    let object = flat(&s);
    // Rows 25 (the top of the object: the canvas centre is row 24), 36 (the object's centre) and 46 (its bottom).
    assert!(sharp(&object, 36) > sharp(&object, 25) * 2.0 && sharp(&object, 36) > sharp(&object, 46) * 2.0, "object fractions");
    // The same record without the space, as an earlier version saved it (the record never had one): canvas fractions.
    s.edit("an earlier record", |doc, active| {
        let layer = doc.layer_mut(active.unwrap()).unwrap();
        let LayerContent::Smart(sm) = &mut layer.content else { panic!("a smart object") };
        sm.smart_filters[0].params.as_object_mut().unwrap().remove(PIN_SPACE);
        Ok(())
    })
    .unwrap();
    // Editing another setting merges into the record, which keeps having no space.
    s.execute("layer.smartFilter.setParams", json!({"index": 0, "params": {"blur": 10.0}})).unwrap();
    assert!(active_smart(&s).smart_filters[0].params.get(PIN_SPACE).is_none());
    let legacy = flat(&s);
    assert!(sharp(&legacy, 25) > sharp(&legacy, 36) && sharp(&legacy, 25) > sharp(&legacy, 46) * 2.0, "canvas fractions: {}", sharp(&legacy, 25));
}

/// Replacing a Blur Gallery filter's params without naming a space keeps the space it was recorded in, as an editor
/// holding the settings may not know it; one that names a space sets it.
#[test]
fn replacing_a_blur_gallery_filters_params_keeps_its_pin_space() {
    let mut s = session(8);
    paint(&mut s);
    convert(&mut s);
    let pins = json!({"pins": [{"x": 0.5, "y": 0.5, "blur": 6.0}]});
    s.execute("filter.blurGallery.fieldBlur", pins.clone()).unwrap();
    s.execute("filter.blurGallery.fieldBlur", json!({"pinSpace": "canvas", "pins": [{"x": 0.5, "y": 0.5, "blur": 6.0}]})).unwrap();
    for index in 0..2 {
        s.execute("layer.smartFilter.setParams", json!({"index": index, "params": pins.clone(), "replace": true})).unwrap();
    }
    let filters = active_smart(&s).smart_filters;
    assert_eq!(filters[0].params[PIN_SPACE], json!(PIN_SPACE_OBJECT), "an object-space filter stays so");
    assert_eq!(filters[1].params[PIN_SPACE], json!("canvas"), "and a canvas-space one");
    s.execute(
        "layer.smartFilter.setParams",
        json!({"index": 0, "params": {"pinSpace": "canvas", "pins": [{"x": 0.5, "y": 0.5, "blur": 6.0}]}, "replace": true}),
    )
    .unwrap();
    assert_eq!(active_smart(&s).smart_filters[0].params[PIN_SPACE], json!("canvas"), "a space named is taken");
}

/// A filter applied to a Smart Object whose source can't be rendered works on the pixels it has, with the canvas (or
/// the selection) as its bounds: its pins are recorded as fractions of that, not of the object.
#[test]
fn a_blur_gallery_filter_on_an_unrenderable_source_records_the_canvas() {
    let mut s = session(8);
    paint(&mut s);
    let id = convert(&mut s);
    s.edit("source gone", |doc, _| {
        smart_mut(doc, LayerId(id))?.source = SmartSource::Linked { path: "/no/such/source.pcraft".into() };
        Ok(())
    })
    .unwrap();
    s.execute("filter.blurGallery.fieldBlur", json!({"pins": [{"x": 0.5, "y": 0.5, "blur": 6.0}]})).unwrap();
    assert_eq!(active_smart(&s).smart_filters[0].params[PIN_SPACE], json!("canvas"));
}

/// On a source that can't be rendered a Blur Gallery filter's pins are fractions of the canvas whatever the selection
/// is: inside the selection the pixels equal those of the same filter applied with no selection.
#[test]
fn an_unrenderable_blur_gallery_filter_puts_its_pins_on_the_canvas_whatever_the_selection() {
    let pins = json!({"pins": [{"x": 0.25, "y": 0.25, "blur": 12.0}, {"x": 0.75, "y": 0.75, "blur": 0.0}]});
    let run = |selected: bool| {
        let mut s = session(8);
        paint(&mut s);
        let id = convert(&mut s);
        s.edit("source gone", |doc, _| {
            smart_mut(doc, LayerId(id))?.source = SmartSource::Linked { path: "/no/such/source.pcraft".into() };
            Ok(())
        })
        .unwrap();
        if selected {
            s.execute("select.rect", json!({"x": 6, "y": 8, "width": 20, "height": 20})).unwrap();
        }
        s.execute("filter.blurGallery.fieldBlur", pins.clone()).unwrap();
        flat(&s)
    };
    let (with, without) = (run(true), run(false));
    // The same document before any filter, to see that the blur did something inside the selection.
    let unfiltered = {
        let mut s = session(8);
        paint(&mut s);
        convert(&mut s);
        flat(&s)
    };
    let mut changed = 0;
    for y in 8..28 {
        for x in 6..26 {
            let i = (y * W + x) as usize;
            assert!((0..4).all(|c| (with[i][c] - without[i][c]).abs() < 0.02), "at {x},{y}: {:?} vs {:?}", with[i], without[i]);
            if (0..4).any(|c| (with[i][c] - unfiltered[i][c]).abs() > 0.02) {
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "the filter changed pixels inside the selection");
}

/// A tilt-shift's centre is a fraction of the object: for an object in the lower part of a taller
/// canvas the sharp band sits at the object's vertical centre, not the canvas's.
#[test]
fn blur_gallery_pins_are_fractions_of_the_object() {
    let mut s = session(8);
    let block = Rect::new(0, 24, W, H);
    s.edit("setup", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let fmt = surf.format();
        let mut data = Vec::new();
        for y in block.y0..block.y1 {
            for x in block.x0..block.x1 {
                let v = if (x + y) % 2 == 0 { 0.0 } else { 1.0 };
                data.extend(photocraft_raster::from_rgba(&fmt, [v, v, v, 1.0]));
            }
        }
        surf.write_region(block, &data);
        Ok(())
    })
    .unwrap();
    convert(&mut s);
    s.execute("filter.blurGallery.tiltShift", json!({"centerX": 0.5, "centerY": 0.5, "blur": 10.0, "focus": 0.2, "transition": 0.3})).unwrap();
    let px = flat(&s);
    // Mean absolute horizontal gradient per row: high where the checkerboard is still sharp.
    let sharp = |y: i32| (0..W - 1).map(|x| (px[(y * W + x) as usize][1] - px[(y * W + x + 1) as usize][1]).abs()).sum::<f32>();
    let (centre, top, bottom) = (sharp(36), sharp(25), sharp(46));
    assert!(centre > top * 2.0 && centre > bottom * 2.0, "rows: top {top}, centre {centre}, bottom {bottom}");
}

/// A smart filter re-renders from its params alone, without the document's alpha channels (#7400): Lens Blur refuses an
/// alpha channel as its depth on a Smart Object, both when it is applied and when a recorded filter's params are edited
/// (merged or replaced), and the refused edit changes neither the filter nor the history.
#[test]
fn lens_blur_smart_filter_refuses_an_alpha_channel_depth_on_edit() {
    let mut s = session(8);
    paint(&mut s);
    s.execute("select.all", json!({})).unwrap();
    s.execute("select.saveSelection", json!({"name": "Depth"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("filter.convertForSmartFilters", json!({})).unwrap();
    let channel = json!({"radius": 4, "depthMap": "channel", "depthChannel": 0});
    let applied = s.execute("filter.blur.lensBlur", channel.clone()).unwrap_err().to_string();
    assert!(applied.contains("rasterize the layer first"), "{applied}");
    s.execute("filter.blur.lensBlur", json!({"radius": 4, "depthMap": "transparency"})).unwrap();
    let recorded = active_smart(&s).smart_filters[0].params.clone();
    let steps = s.active().unwrap().history.past_len();
    for replace in [false, true] {
        let e = s.execute("layer.smartFilter.setParams", json!({"index": 0, "params": channel, "replace": replace})).unwrap_err().to_string();
        assert!(e.contains("rasterize the layer first"), "replace={replace}: {e}");
        assert_eq!(active_smart(&s).smart_filters[0].params, recorded, "replace={replace}");
        assert_eq!(s.active().unwrap().history.past_len(), steps, "replace={replace}");
    }
    // Sources that need no channel stay editable.
    s.execute("layer.smartFilter.setParams", json!({"index": 0, "params": {"depthMap": "none"}})).unwrap();
    assert_eq!(active_smart(&s).smart_filters[0].params["depthMap"], json!("none"));
}

/// The box Free Transform and the Move tool's controls show on a smart object: the source rect's
/// corners where the placement puts them. Turned with the object; absent for a warped object and
/// for a pixel layer, whose box stays upright.
#[test]
fn placed_box_is_the_source_rect_through_the_placement() {
    let mut s = session(8);
    paint(&mut s);
    let pixels = s.active().unwrap();
    assert!(placed_box(&pixels.doc, pixels.doc.layer(pixels.active_layer.unwrap()).unwrap()).is_none(), "a pixel layer has no placed box");
    let id = convert(&mut s);
    s.execute("edit.transform", json!({"layer": id, "scaleX": 50, "scaleY": 50, "rotate": 30})).unwrap();
    let d = s.active().unwrap();
    let layer = d.doc.layer(LayerId(id)).unwrap();
    let (source, quad) = placed_box(&d.doc, layer).expect("a rotated smart object has a placed box");
    let h = placement(&active_smart(&s));
    let corners = [(source[0], source[1]), (source[2], source[1]), (source[2], source[3]), (source[0], source[3])];
    for (corner, got) in corners.iter().zip(quad) {
        let want = h.apply(corner.0, corner.1);
        assert!((want.0 - got[0]).abs() < 1e-9 && (want.1 - got[1]).abs() < 1e-9, "{corner:?} lands on {want:?}, not {got:?}");
    }
    assert!((quad[1][1] - quad[0][1]).abs() > 1e-3, "the top edge is turned with the object");
    s.execute("edit.transform.warp", json!({"style": "arc", "bend": 30})).unwrap();
    let d = s.active().unwrap();
    assert!(placed_box(&d.doc, d.doc.layer(LayerId(id)).unwrap()).is_none(), "a warped object keeps the warp's own box");
}
