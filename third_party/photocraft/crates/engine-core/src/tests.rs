use super::*;
use serde_json::json;

/// Sets the pixels of `area` (the whole canvas when `None`) on the active layer to `hex`, through the
/// document: the state `edit.fill` leaves, without the paint command core does not install.
pub(crate) fn fill_active(s: &mut Session, area: Option<photocraft_geom::Rect>, hex: &str) {
    let rgba = crate::cmd::parse_hex(hex).unwrap();
    s.edit("setup", |doc, active| {
        let area = area.unwrap_or_else(|| doc.bounds());
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let px = photocraft_raster::from_rgba(&surf.format(), rgba);
        let data: Vec<f32> = (0..(area.width() * area.height()) as usize).flat_map(|_| px.iter().copied()).collect();
        surf.write_region(area, &data);
        Ok(())
    })
    .unwrap();
}

fn session_with_doc() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    s
}

#[test]
fn successful_save_identity_is_not_undone_or_redone() {
    for depth in [8, 16, 32] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 4, "height": 4, "depth": depth, "name": "Untitled-1"})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        let original = s.active().unwrap().doc.clone();
        let revision = s.active().unwrap().revision;
        s.saved_to("C:\\作品\\My picture.PSD".into());
        let saved = s.active().unwrap();
        assert_eq!(saved.doc.name, "My picture.PSD");
        assert_eq!(saved.doc.id, original.id);
        assert_eq!(saved.revision, revision);
        assert!(!saved.is_dirty());
        assert_eq!(original.name, "Untitled-1", "the exported snapshot remains immutable");
        let snapshot = saved.doc.clone();
        s.saved_to("C:\\作品\\My picture.PSD".into());
        assert!(Arc::ptr_eq(&s.active().unwrap().doc, &snapshot), "saving the same name does not invalidate snapshots or jobs");
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.name, "My picture.PSD");
        s.saved_to("renamed.psb".into());
        assert!(s.redo());
        assert_eq!(s.active().unwrap().doc.name, "renamed.psb");
        assert_eq!(s.active().unwrap().path.as_deref(), Some("renamed.psb"));
        assert!(s.active().unwrap().is_dirty());
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.name, "renamed.psb");
    }
}

fn px(s: &mut Session, x: i32, y: i32) -> Vec<f32> {
    serde_json::from_value(s.execute("document.pixel", json!({"x": x, "y": y})).unwrap()).unwrap()
}

#[test]
fn document_pixel_at_the_coordinate_limits() {
    let mut s = session_with_doc();
    // The last representable column used to panic (its 1x1 rect saturated to empty).
    assert_eq!(px(&mut s, i32::MAX, 0), vec![0.0; 4]);
    assert_eq!(px(&mut s, i32::MIN, i32::MAX), vec![0.0; 4]);
    // Values beyond i32 used to wrap around onto the canvas (2^32 read column 0).
    let e = s.execute("document.pixel", json!({"x": 1i64 << 32, "y": 0})).unwrap_err();
    assert!(matches!(e, EngineError::BadParams { .. }), "{e}");
}

#[test]
fn file_new_at_the_size_limit_does_not_fill_every_tile() {
    // A 300000² white background used to fill ~360 GB of tiles before returning (#705).
    for background in ["white", "black", "backgroundColor", "#336699"] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 300_000, "height": 300_000, "background": background})).unwrap();
        assert_eq!(px(&mut s, 299_999, 299_999)[3], 1.0, "{background}");
        assert_eq!(px(&mut s, 0, 0)[3], 1.0, "{background}");
    }
}

#[test]
fn command_ids_are_unique_and_documented() {
    crate::install().unwrap();
    let mut seen = std::collections::HashSet::new();
    for c in command_specs() {
        assert!(seen.insert(c.id), "duplicate command id {}", c.id);
        assert!(!c.label.is_empty());
        assert!(c.id.contains('.'), "{} should be namespaced", c.id);
    }
    assert!(command_specs().len() > 60, "{}", command_specs().len());
}

#[test]
fn unknown_and_disabled_commands_error() {
    let mut s = crate::session();
    assert!(matches!(s.execute("nope.nothing", json!({})), Err(EngineError::UnknownCommand(_))));
    assert!(matches!(s.execute("layer.new.layer", json!({})), Err(EngineError::Disabled(..))));
    assert!(!s.is_enabled("edit.undo"));
}

#[test]
fn file_new_takes_whole_floats_and_survives_odd_sizes() {
    // #254: the New dialog sent `512.0`; it must not fall back to 1920 x 1080.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 512.0, "height": 511.6})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!((d.size.width, d.size.height), (512, 512));
    assert!(s.execute("file.new", json!({"width": -5.0, "height": "x"})).is_err());
    let d = &s.active().unwrap().doc;
    assert_eq!((d.size.width, d.size.height), (512, 512));
    assert_eq!(s.documents().len(), 1);
}

#[test]
fn file_new_rejects_invalid_fields_without_changing_the_session() {
    let mut s = session_with_doc();
    let original = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.entries();
    for (key, values) in [
        ("width", vec![json!(0), json!(-1), json!(300001), json!("32"), json!(null)]),
        ("height", vec![json!(0), json!(-1), json!(1e30), json!(true)]),
        ("resolution", vec![json!(0), json!(30000.001), json!("72"), json!([])]),
        ("mode", vec![json!("hsv"), json!(false), json!(null)]),
        ("depth", vec![json!(12), json!("16"), json!(-1), json!(256)]),
        ("background", vec![json!("#zzzzzz"), json!("#+0+0+0"), json!("##112233"), json!("pink"), json!(42)]),
        ("backgroundColor", vec![json!([1, 0]), json!([2, 0, 0]), json!("red")]),
        ("name", vec![json!(false), json!(null)]),
        ("widht", vec![json!(32)]),
    ] {
        for value in values {
            let mut p = json!({});
            p[key] = value;
            let error = s.execute("file.new", p).unwrap_err().to_string();
            assert!(error.contains("file.new") && error.contains(key), "{error}");
            assert_eq!(s.documents().len(), 1);
            assert_eq!(s.active_index(), Some(0));
            assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &original));
            assert_eq!(s.active().unwrap().history.entries(), history);
        }
    }
}

#[test]
fn invalid_file_new_leaves_a_floating_selection_uncommitted() {
    let mut s = session_with_doc();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
    s.execute("select.float", json!({"dx": 8})).unwrap();
    let original = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.entries();
    assert!(s.execute("file.new", json!({"depth": 12})).is_err());
    assert!(crate::float_cmds::floating(s.active().unwrap()).is_some());
    assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &original));
    assert_eq!(s.active().unwrap().history.entries(), history);
    assert_eq!(s.documents().len(), 1);
}

#[test]
fn file_new_keeps_defaults_and_supported_modes_and_depths() {
    for params in [json!({}), Value::Null] {
        let mut s = crate::session();
        s.execute("file.new", params).unwrap();
        let d = &s.active().unwrap().doc;
        assert_eq!((d.size.width, d.size.height, d.resolution_dpi), (1920, 1080, 72.0));
    }
    for mode in ["rgb", "gray", "grayscale", "cmyk", "lab"] {
        for depth in [8, 16, 32] {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 4.0, "height": 3, "mode": mode, "depth": depth, "resolution": 300})).unwrap();
            let d = &s.active().unwrap().doc;
            assert_eq!(Some(d.mode), crate::document_preset_cmds::color_mode(mode));
            assert_eq!(Some(d.depth), crate::document_preset_cmds::sample_type(depth));
            assert_eq!(d.resolution_dpi, 300.0);
        }
    }
}

#[test]
fn file_new_tags_the_document_with_the_chosen_profile() {
    // #321: New Document › Color Profile, as in Photoshop: another profile than the working space.
    let desc = |s: &Session| {
        let bytes = s.active().unwrap().doc.icc_profile.clone();
        bytes.map(|b| craft_cms::Profile::parse(&b).unwrap().description)
    };
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 4, "height": 4, "profile": "adobe-rgb-compat"})).unwrap();
    assert_eq!(desc(&s).as_deref(), Some(craft_cms::Builtin::AdobeRgbCompat.description()));
    s.execute("file.new", json!({"width": 4, "height": 4, "mode": "cmyk", "profile": "coated-cmyk"})).unwrap();
    assert!(desc(&s).is_some());
    // The working space (the default, or asked for) leaves it as before.
    for p in [json!({"width": 4, "height": 4}), json!({"width": 4, "height": 4, "profile": "working"})] {
        s.execute("file.new", p).unwrap();
        assert_eq!(desc(&s), None);
    }
    // A profile that doesn't suit the mode, an unknown one or a wrong type opens nothing.
    let open = s.documents().len();
    let (active, steps) = (s.active().unwrap().doc.id, s.active().unwrap().history.past_len());
    for bad in [json!("coated-cmyk"), json!("no-such-profile"), json!(""), json!(7), json!(null)] {
        assert!(s.execute("file.new", json!({"width": 4, "height": 4, "profile": bad})).is_err(), "{bad}");
        assert_eq!(s.documents().len(), open, "{bad}");
        assert_eq!((s.active().unwrap().doc.id, s.active().unwrap().history.past_len()), (active, steps), "{bad}");
    }
}

#[test]
fn file_new_variants() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 10, "height": 5, "background": "transparent"})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers[0].name, "Layer 1");
    s.execute("file.new", json!({"width": 10, "height": 5, "mode": "cmyk", "depth": 16})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!(d.mode, photocraft_color::ColorMode::Cmyk);
    assert_eq!(d.depth, photocraft_color::SampleType::U16);
    s.execute("file.new", json!({"background": "#ff0000", "width": 4, "height": 4})).unwrap();
    assert_eq!(px(&mut s, 1, 1), vec![1.0, 0.0, 0.0, 1.0]);
    assert_eq!(s.documents().len(), 3);
    s.execute("file.close", json!({})).unwrap();
    assert_eq!(s.documents().len(), 2);
}

#[test]
fn layer_lifecycle_with_undo() {
    let mut s = session_with_doc();
    let r = s.execute("layer.new.layer", json!({})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(LayerId(id)));
    s.execute("layer.setProps", json!({"name": "Ink", "opacity": 0.5, "blend": "multiply"})).unwrap();
    let doc = &s.active().unwrap().doc;
    let l = doc.layer(LayerId(id)).unwrap();
    assert_eq!((l.name.as_str(), l.opacity, l.blend), ("Ink", 0.5, photocraft_color::BlendMode::Multiply));
    s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer_count(), 3);
    s.execute("layer.delete", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer_count(), 2);
    for _ in 0..4 {
        s.execute("edit.undo", json!({})).unwrap();
    }
    assert_eq!(s.active().unwrap().doc.layer_count(), 1);
    assert!(!s.is_enabled("edit.undo"));
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer_count(), 2);
}

#[test]
fn bad_blend_mode_is_a_param_error() {
    let mut s = session_with_doc();
    let e = s.execute("layer.setProps", json!({"blend": "sparkle"})).unwrap_err();
    assert!(matches!(e, EngineError::BadParams { .. }), "{e}");
}

#[test]
fn adjustment_layers_change_composite() {
    let mut s = session_with_doc();
    s.execute("layer.newAdjustmentLayer.invert", json!({})).unwrap();
    assert_eq!(px(&mut s, 3, 3), vec![0.0, 0.0, 0.0, 1.0]);
    let doc = s.execute("document.inspect", json!({})).unwrap();
    assert_eq!(doc["layers"][0]["kind"], "Adjustment");
    assert_eq!(doc["layers"][0]["name"], "Invert 1");
    s.execute("layer.setProps", json!({"visible": false})).unwrap();
    assert_eq!(px(&mut s, 3, 3), vec![1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn new_adjustment_and_fill_layers_are_masked_by_the_selection() {
    // #1250: as in Photoshop, a new adjustment or fill layer made while a selection is active
    // gets the selection as its layer mask, so it acts on the selected area only.
    for depth in [8, 16, 32] {
        // (command, params, whether it turns the white canvas black inside the selection)
        for (id, params, blackens) in [
            ("layer.newAdjustmentLayer.invert", json!({}), true),
            ("layer.newAdjustmentLayer.hueSaturation", json!({"hue": 40, "saturation": 20}), false),
            ("layer.newFillLayer.solidColor", json!({"color": "#000000"}), true),
            ("layer.newFillLayer.gradient", json!({"from": "#000000", "to": "#000000"}), true),
            ("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard"}), false),
        ] {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 64, "height": 48, "depth": depth})).unwrap();
            s.execute("select.rect", json!({"x": 8, "y": 8, "width": 16, "height": 16})).unwrap();
            let layer = LayerId(s.execute(id, params).unwrap()["layer"].as_u64().unwrap());
            let d = s.active().unwrap();
            let mask = d.doc.layer(layer).unwrap().mask.as_ref().unwrap_or_else(|| panic!("{id} at {depth}-bit: no layer mask"));
            assert_eq!(mask.value(10, 10), 1.0, "{id} at {depth}-bit: the mask hides the selected area");
            assert_eq!(mask.value(2, 2), 0.0, "{id} at {depth}-bit: the mask reveals outside the selection");
            assert!(mask.linked && mask.enabled, "{id}");
            // The selection went into the mask, so Photoshop drops it, as Layer › Layer Mask ›
            // Reveal Selection does (#5251, #8801).
            assert!(d.doc.selection.is_none(), "{id} at {depth}-bit kept the selection");
            // The white canvas is untouched outside the selection.
            assert_eq!(px(&mut s, 2, 2), vec![1.0, 1.0, 1.0, 1.0], "{id} at {depth}-bit changed pixels outside the selection");
            if blackens {
                assert_eq!(px(&mut s, 10, 10)[..3], [0.0, 0.0, 0.0][..], "{id} at {depth}-bit: no effect inside the selection");
            }
            s.execute("edit.undo", json!({})).unwrap();
            assert!(s.active().unwrap().doc.layer(layer).is_none(), "{id}: undo keeps the layer");
            let sel = s.active().unwrap().doc.selection.as_ref().unwrap_or_else(|| panic!("{id}: undo does not bring the selection back"));
            assert_eq!(sel.content_bounds(), photocraft_geom::Rect::new(8, 8, 24, 24), "{id}: undo restores the same selection");
        }
    }
}

#[test]
fn new_adjustment_and_fill_layers_have_white_masks_without_a_selection() {
    for depth in [8, 16, 32] {
        for (id, params) in [
            ("layer.newAdjustmentLayer.invert", json!({})),
            ("layer.newFillLayer.solidColor", json!({"color": "#000000"})),
            ("layer.newFillLayer.gradient", json!({})),
            ("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard"})),
        ] {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 64, "height": 48, "depth": depth})).unwrap();
            let history = s.active().unwrap().history.entries().len();
            let layer = LayerId(s.execute(id, params).unwrap()["layer"].as_u64().unwrap());
            let d = s.active().unwrap();
            let mask = d.doc.layer(layer).unwrap().mask.as_ref().unwrap_or_else(|| panic!("{id} at {depth}-bit: no mask"));
            assert!(mask.enabled && mask.linked, "{id}");
            assert_eq!(mask.surface.tile_count(), 0, "a reveal-all mask does not allocate canvas-sized pixels");
            for (x, y) in [(0, 0), (63, 47), (-1, -1), (300_000, 300_000)] {
                assert_eq!(mask.value(x, y), 1.0, "{id}: the default mask reveals all pixels");
            }
            assert_eq!(d.history.entries().len(), history + 1, "the mask belongs to the layer's one history step");
            s.execute("edit.undo", json!({})).unwrap();
            assert!(s.active().unwrap().doc.layer(layer).is_none());
            s.execute("edit.redo", json!({})).unwrap();
            assert_eq!(s.active().unwrap().doc.layer(layer).unwrap().mask.as_ref().unwrap().value(20, 20), 1.0);
        }
    }
}

#[test]
fn new_fill_and_adjustment_layers_take_the_active_path_as_their_vector_mask() {
    // #1419: as in Photoshop, the path selected in the Paths panel becomes the vector mask of a
    // new fill or adjustment layer (a Solid Color fill becomes a shape) and wins over a selection.
    let square = json!({"subpaths": [{"closed": true, "knots": [[8, 8], [24, 8], [24, 24], [8, 24]]}]});
    for depth in [8, 16, 32] {
        for (id, params, blackens) in [
            ("layer.newFillLayer.solidColor", json!({"color": "#000000"}), true),
            ("layer.newFillLayer.gradient", json!({"from": "#000000", "to": "#000000"}), true),
            ("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard"}), false),
            ("layer.newAdjustmentLayer.invert", json!({}), true),
        ] {
            for (path_name, setup) in [("work", "work"), ("Saved", "Saved")] {
                let mut s = crate::session();
                s.execute("file.new", json!({"width": 64, "height": 48, "depth": depth})).unwrap();
                s.execute("path.set", json!({"name": setup, "path": square})).unwrap();
                // A selection elsewhere: the path wins, as in Photoshop.
                s.execute("select.rect", json!({"x": 40, "y": 30, "width": 8, "height": 8})).unwrap();
                let mut p = params.clone();
                p["path"] = json!(path_name);
                let layer = LayerId(s.execute(id, p).unwrap()["layer"].as_u64().unwrap());
                let d = s.active().unwrap();
                let l = d.doc.layer(layer).unwrap();
                let vm = l.vector_mask.as_ref().unwrap_or_else(|| panic!("{id} ({path_name}) at {depth}-bit: no vector mask"));
                let want = if path_name == "work" { d.doc.work_path.clone().unwrap() } else { d.doc.paths[0].path.clone() };
                assert_eq!(vm.path, want, "{id}: the vector mask is the path");
                assert!(l.mask.is_none(), "{id}: the path wins over the selection");
                assert!(d.doc.selection.is_some(), "{id}: an unused selection stays");
                for (x, y) in [(2, 2), (42, 32), (30, 30)] {
                    assert_eq!(px(&mut s, x, y), vec![1.0, 1.0, 1.0, 1.0], "{id} ({path_name}) at {depth}-bit changed pixels outside the path at ({x}, {y})");
                }
                if blackens {
                    assert_eq!(px(&mut s, 16, 16)[..3], [0.0, 0.0, 0.0][..], "{id} ({path_name}) at {depth}-bit: no effect inside the path");
                }
                s.execute("edit.undo", json!({})).unwrap();
                assert!(s.active().unwrap().doc.layer(layer).is_none(), "{id}: undo keeps the layer");
            }
        }
    }
}

#[test]
fn new_fill_layer_with_a_missing_path_fails_without_a_layer() {
    let mut s = session_with_doc();
    let before = s.active().unwrap().doc.layers.len();
    for (id, params) in [
        ("layer.newFillLayer.solidColor", json!({"path": "work"})),
        ("layer.newFillLayer.solidColor", json!({"path": "Nope"})),
        ("layer.newFillLayer.gradient", json!({"path": "Nope"})),
        ("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard", "path": "Nope"})),
        ("layer.newAdjustmentLayer.invert", json!({"path": "Nope"})),
        ("layer.newFillLayer.solidColor", json!({"path": 42})),
        ("layer.newFillLayer.solidColor", json!({"path": {"subpaths": "x"}})),
    ] {
        assert!(s.execute(id, params.clone()).is_err(), "{id} {params}: no error");
        assert_eq!(s.active().unwrap().doc.layers.len(), before, "{id} {params}: added a layer");
    }
}

#[test]
fn every_adjustment_command_runs() {
    crate::install().unwrap();
    let mut s = session_with_doc();
    let ids: Vec<&str> =
        command_specs().iter().map(|c| c.id).filter(|id| id.starts_with("layer.newAdjustmentLayer.") || id.starts_with("image.adjustments.")).collect();
    assert!(ids.len() >= 28);
    for id in ids {
        // re-select the background for destructive ones
        let bg = s.active().unwrap().doc.layers[0].id;
        s.select_layer(bg).unwrap();
        s.execute(id, json!({})).unwrap_or_else(|e| panic!("{id}: {e}"));
    }
}

#[test]
fn marquee_dragged_past_the_canvas_stops_at_its_edge() {
    let mut s = session_with_doc(); // 64 × 48
    let bounds = |s: &mut Session| s.execute("document.inspect", json!({})).unwrap()["selectionBounds"].clone();
    s.execute("select.rect", json!({"x": -20, "y": 10, "width": 200, "height": 100})).unwrap();
    assert_eq!(bounds(&mut s), json!([0, 10, 64, 38]));
    s.execute("select.rect", json!({"x": -30, "y": -30, "width": 200, "height": 200, "ellipse": true})).unwrap();
    assert_eq!(bounds(&mut s), json!([0, 0, 64, 48]));
    // Entirely off the canvas: nothing is selected.
    s.execute("select.rect", json!({"x": 100, "y": 100, "width": 20, "height": 20})).unwrap();
    assert_eq!(bounds(&mut s), Value::Null);
}

#[test]
fn subtract_clears_selection_when_only_disjoint_off_canvas_pixels_remain() {
    use photocraft_geom::Rect;
    use photocraft_raster::Surface;
    let mut s = session_with_doc(); // 64 × 48
    let mut selection = Surface::new(photocraft_color::PixelFormat::GRAY8);
    // Simulate a moved sparse selection: one remnant on either side of the canvas and one
    // in-canvas region that the subtract marquee will remove. The off-canvas bounds straddle
    // the canvas, so testing only their bounding-box intersection would incorrectly keep it.
    selection.fill_rect(Rect::new(-4, 10, 0, 14), &[1.0]);
    selection.fill_rect(Rect::new(20, 10, 24, 14), &[1.0]);
    selection.fill_rect(Rect::new(64, 10, 68, 14), &[1.0]);
    Arc::make_mut(s.active_mut().unwrap().doc_mut()).selection = Some(selection);

    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 64, "height": 48, "mode": "subtract"})).unwrap();

    assert!(s.active().unwrap().doc.selection.is_none());
}

#[test]
fn subtract_clears_selection_with_nonzero_default_when_canvas_is_empty() {
    use photocraft_raster::Surface;
    let mut s = session_with_doc();
    Arc::make_mut(s.active_mut().unwrap().doc_mut()).selection = Some(Surface::with_default(photocraft_color::PixelFormat::GRAY8, &[1.0]));
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 64, "height": 48, "mode": "subtract"})).unwrap();
    assert!(s.active().unwrap().doc.selection.is_none());
}

#[test]
fn marquee_steps_are_named_after_their_tool() {
    // #513: the elliptical marquee shares `select.rect` but records its own step name.
    let mut s = session_with_doc();
    let last = |s: &Session| s.active().unwrap().history.undo_label().map(str::to_string);
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 20, "height": 10, "ellipse": true})).unwrap();
    assert_eq!(last(&s).as_deref(), Some("Elliptical Marquee"));
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 20, "height": 10})).unwrap();
    assert_eq!(last(&s).as_deref(), Some("Rectangular Marquee"));
    // #3031: the Single Row / Single Column Marquee name theirs; an unknown `line` is an error.
    s.execute("select.rect", json!({"x": 0, "y": 3, "width": 64, "height": 1, "line": "row"})).unwrap();
    assert_eq!(last(&s).as_deref(), Some("Single Row Marquee"));
    s.execute("select.rect", json!({"x": 3, "y": 0, "width": 1, "height": 48, "line": "column"})).unwrap();
    assert_eq!(last(&s).as_deref(), Some("Single Column Marquee"));
    assert!(s.execute("select.rect", json!({"x": 0, "y": 0, "width": 1, "height": 1, "line": "diagonal"})).is_err());
}

#[test]
fn selection_inverse_preserves_coverage_history_and_empty_selection() {
    for depth in [8, 16, 32] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 530, "height": 270, "depth": depth})).unwrap();
        s.execute("select.rect", json!({"x": 250, "y": 10, "width": 30, "height": 30, "ellipse": true})).unwrap();
        let before = s.active().unwrap().doc.clone();
        let area = before.bounds();
        let original = before.selection.as_ref().unwrap().to_interleaved(area);
        s.execute("select.inverse", json!({})).unwrap();
        let after = s.active().unwrap();
        let inverted = after.doc.selection.as_ref().unwrap();
        assert_eq!(inverted.to_interleaved(area), original.iter().map(|b| 255 - b).collect::<Vec<_>>());
        assert_eq!(inverted.sample_channel(530, 269, 0), 0.0);
        assert_eq!(inverted.sample_channel(529, 270, 0), 0.0);
        assert_eq!(after.last_damage, Some(photocraft_geom::Rect::EMPTY));
        assert_eq!(before.selection.as_ref().unwrap().to_interleaved(area), original);
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(area), original);
        assert!(s.redo());
        s.execute("select.inverse", json!({})).unwrap();
        assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(area), original);

        s.execute("select.all", json!({})).unwrap();
        s.execute("select.inverse", json!({})).unwrap();
        let empty = s.active().unwrap().doc.selection.as_ref().unwrap();
        assert_eq!(empty.tile_count(), 0);
        // Keep Some(empty), as before: the next Inverse selects the whole canvas again.
        s.execute("select.inverse", json!({})).unwrap();
        assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds(), area);
    }
    let mut s = crate::session();
    assert!(s.execute("select.inverse", json!({})).is_err());
}

#[test]
fn selection_modes() {
    let mut s = session_with_doc();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 10, "height": 10})).unwrap();
    s.execute("select.rect", json!({"x": 20, "y": 0, "width": 10, "height": 10, "mode": "add"})).unwrap();
    let b = s.execute("document.inspect", json!({})).unwrap()["selectionBounds"].clone();
    assert_eq!(b, json!([0, 0, 30, 10]));
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 10, "height": 10, "mode": "subtract"})).unwrap();
    assert_eq!(s.execute("document.inspect", json!({})).unwrap()["selectionBounds"], json!([20, 0, 10, 10]));
    s.execute("select.inverse", json!({})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    assert_eq!(s.execute("document.inspect", json!({})).unwrap()["selectionBounds"], json!([0, 0, 64, 48]));
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 20, "height": 20, "ellipse": true})).unwrap();
}

#[test]
fn clipping_masks_apply_to_every_selected_layer() {
    // #1248: with several layers selected, Create Clipping Mask clips all but the lowest (the
    // base) and Release releases them all, each as one history step.
    let mut s = session_with_doc();
    let ids: Vec<u64> = ["A", "B", "C"].iter().map(|n| s.execute("layer.new.layer", json!({"name": n})).unwrap()["layer"].as_u64().unwrap()).collect();
    s.execute("layer.select", json!({"layer": ids[0]})).unwrap();
    for id in &ids[1..] {
        s.execute("layer.select", json!({"layer": id, "mode": "add"})).unwrap();
    }
    let clipped = |s: &Session| ids.iter().map(|id| s.active().unwrap().doc.layer(LayerId(*id)).unwrap().clipped).collect::<Vec<_>>();
    let steps = s.active().unwrap().history.past_len();
    let r = s.execute("layer.createClippingMask", json!({})).unwrap();
    assert_eq!(r["layers"], json!([ids[1], ids[2]]));
    assert_eq!(clipped(&s), [false, true, true], "the lowest selected layer is the base");
    assert_eq!(s.active().unwrap().history.past_len(), steps + 1);
    s.execute("layer.releaseClippingMask", json!({})).unwrap();
    assert_eq!(clipped(&s), [false, false, false]);
    s.undo();
    assert_eq!(clipped(&s), [false, true, true], "release is one step");
    // A `layer` param still acts on that layer alone.
    s.execute("layer.releaseClippingMask", json!({"layer": ids[2]})).unwrap();
    assert_eq!(clipped(&s), [false, true, false]);
    assert!(s.execute("layer.createClippingMask", json!({"layer": u64::MAX})).is_err());
}

#[test]
fn arrange_and_group() {
    let mut s = session_with_doc();
    let a = s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.new.layer", json!({"name": "B"})).unwrap();
    s.execute("layer.select", json!({"layer": a})).unwrap();
    s.execute("layer.arrange.bringToFront", json!({})).unwrap();
    let names: Vec<String> = s.active().unwrap().doc.layers.iter().map(|l| l.name.clone()).collect();
    assert_eq!(names, ["Background", "B", "A"]);
    assert!(s.execute("layer.arrange.bringForward", json!({})).is_err());
    // Bring to Front of the front layer does nothing: no error (an action plays it), no step.
    let steps = s.active().unwrap().history.past_len();
    assert_eq!(s.execute("layer.arrange.bringToFront", json!({})).unwrap(), json!({"moved": false}));
    assert_eq!(s.active().unwrap().history.past_len(), steps);
    s.execute("layer.groupLayers", json!({})).unwrap();
    let doc = s.execute("document.inspect", json!({})).unwrap();
    assert_eq!(doc["layers"][0]["kind"], "Group");
    assert_eq!(doc["layers"][0]["children"][0]["name"], "A");
}

#[test]
fn image_rotation_rotates_every_layer_not_just_the_active_one() {
    // Issue #1: Image Rotation must rotate the whole canvas, not only the selected layer.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 10, "background": "white"})).unwrap();
    // A second (lower) layer with a red dot at the top-left; keep a third layer active.
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("dot", |doc, a| {
        doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(2, 2, 4, 4), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    let dotted = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.new.layer", json!({})).unwrap(); // a different, empty active layer
    assert_ne!(s.active().unwrap().active_layer.unwrap(), dotted, "active layer is not the dotted one");

    s.execute("image.imageRotation.180", json!({})).unwrap();

    // The non-active layer's content rotated too: (2,2)..(4,4) in 20x10 → (16,6)..(18,8).
    let st = s.active().unwrap();
    let surf = st.doc.layer(dotted).unwrap().surface().unwrap();
    assert_eq!(surf.rgba(17, 6), [1.0, 0.0, 0.0, 1.0], "dot moved to the opposite corner");
    assert_eq!(surf.rgba(3, 3)[3], 0.0, "original spot is now empty");
    // The Background layer rotated as well (still fully opaque white everywhere).
    assert_eq!(st.doc.layers[0].surface().unwrap().rgba(1, 1), [1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn fill_layers_and_colors() {
    let mut s = session_with_doc();
    s.execute("tools.setColors", json!({"foreground": "#112233"})).unwrap();
    s.execute("tools.swapColors", json!({})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 1.0, 1.0, 1.0]);
    s.execute("tools.defaultColors", json!({})).unwrap();
    s.execute("layer.newFillLayer.solidColor", json!({"color": "#ff00ff"})).unwrap();
    assert_eq!(px(&mut s, 1, 1), vec![1.0, 0.0, 1.0, 1.0]);
    s.execute("layer.newFillLayer.gradient", json!({"from": "#000000", "to": "#ffffff", "angle": 0})).unwrap();
    let l = px(&mut s, 0, 10)[0];
    let r = px(&mut s, 63, 10)[0];
    assert!(l < r);
}

#[test]
fn gradient_fill_layer_angles_are_finite_and_normalised() {
    // `angle` 1e39 overflowed f32 to infinity: the render went NaN and .pcraft refused to save.
    let mut s = session_with_doc();
    let angle = |s: &Session| {
        let st = s.active().unwrap();
        match &st.doc.layer(st.active_layer.unwrap()).unwrap().content {
            photocraft_doc::LayerContent::Fill(photocraft_doc::Fill::Gradient { angle, .. }) => *angle,
            _ => panic!("not a gradient fill"),
        }
    };
    for cmd in ["layer.newFillLayer.gradient", "gradient.presets.apply"] {
        let layers = s.active().unwrap().doc.layers.len();
        for bad in [json!(1e39), json!(-1e300), json!("90")] {
            assert!(s.execute(cmd, json!({"angle": bad})).is_err(), "{cmd} {bad}");
        }
        assert_eq!(s.active().unwrap().doc.layers.len(), layers, "{cmd}: nothing added");
        // Normalised to (-180, 180] like gradient.fill.set.
        for (a, want) in [(450.0, 90.0), (-90.0, -90.0), (-180.0, 180.0)] {
            s.execute(cmd, json!({"angle": a})).unwrap();
            assert_eq!(angle(&s), want, "{cmd} {a}");
        }
        s.execute(cmd, json!({})).unwrap();
        assert_eq!(angle(&s), 90.0, "{cmd}: default");
    }
}

#[test]
fn default_colors_with_mask_targeted_resets_to_mask_colors() {
    let mut s = crate::session();
    s.tools.foreground = [0.2, 0.4, 0.6, 1.0];
    s.tools.background = [0.8, 0.6, 0.4, 1.0];
    s.tools.target_mask(true);
    s.execute("tools.setColors", json!({"foreground": "#112233", "background": "#445566"})).unwrap();
    s.execute("tools.defaultColors", json!({})).unwrap();
    assert_eq!(s.tools.foreground, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(s.tools.background, [0.0, 0.0, 0.0, 1.0]);
    s.tools.target_mask(false);
    assert_eq!(s.tools.foreground, [0.2, 0.4, 0.6, 1.0]);
    assert_eq!(s.tools.background, [0.8, 0.6, 0.4, 1.0]);
    s.execute("tools.defaultColors", json!({})).unwrap();
    assert_eq!(s.tools.foreground, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(s.tools.background, [1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn fill_layer_pixel_rewrites_refresh_the_effect_maps() {
    // A pixel-only rewrite of a fill layer's cache (what Image › Transform and friends do)
    // leaves the Fill spec alone; the CPU effect maps must follow the cache surface, or the
    // composite keeps the pre-rewrite drop shadow. Warm render vs. purged render must agree.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    s.execute("layer.newFillLayer.gradient", json!({"from": "#000000", "to": "#ffffff", "angle": 0})).unwrap();
    s.edit("shadow", |doc, active| {
        doc.layer_mut(active.unwrap()).unwrap().effects.items.push(photocraft_doc::Effect::default_drop_shadow());
        Ok(())
    })
    .unwrap();
    let render = |s: &Session| {
        let d = &s.active().unwrap().doc;
        photocraft_compose::render(d, d.bounds()).into_px()
    };
    // Give the layer the cached-pixels state a PSD import produces (the cache is what Image
    // › Transform & friends rewrite in place, without touching the Fill spec).
    s.edit("cache", |doc, active| {
        let fmt = doc.pixel_format();
        let l = doc.layer_mut(active.unwrap()).unwrap();
        let photocraft_doc::LayerContent::Fill(f) = &l.content else { return Err(EngineError::Other("not a fill layer".into())) };
        let fill = f.clone();
        let mut surface = photocraft_raster::Surface::new(fmt);
        surface.fill_rect(photocraft_geom::Rect::new(8, 8, 30, 40), &[0.0, 0.0, 1.0, 1.0]);
        l.fill_cache = Some(photocraft_doc::FillCache { fill, surface });
        Ok(())
    })
    .unwrap();
    let warm = render(&s); // populate the effect-map cache
    let warm2 = render(&s);
    assert_eq!(warm, warm2, "a warm cache does not change the composite");
    // Rewrite the cached pixels in place, without touching the Fill spec.
    s.edit("shift", |doc, active| {
        let l = doc.layer_mut(active.unwrap()).unwrap();
        let fc = l.fill_cache.as_mut().unwrap();
        let moved = photocraft_algo::resample::translate_surface(&fc.surface, 12, 0);
        fc.surface = moved;
        Ok(())
    })
    .unwrap();
    let after = render(&s);
    assert_ne!(after, warm, "the rewritten cache changes the composite");
    photocraft_compose::purge_effect_cache();
    let fresh = render(&s);
    assert_eq!(after, fresh, "the effect maps track the cache surface, not the Fill spec alone");
}

#[test]
fn growing_the_canvas_re_renders_a_cached_fill_layer() {
    // A PSD fill layer keeps its stored pixels as a fill cache covering only the old canvas.
    // Canvas Size, an extending Crop and Reveal All must re-render the fill over the new area,
    // as Photoshop does, instead of leaving the added bands transparent (#7362).
    let grow: [(&str, Value); 2] = [
        ("image.canvasSize", json!({"width": 100, "anchor": "left"})),
        ("image.crop", json!({"x": 0, "y": 0, "width": 100, "height": 48, "deleteCroppedPixels": false})),
    ];
    for (cmd, params) in grow {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 64, "height": 48, "background": "transparent"})).unwrap();
        s.execute("layer.newFillLayer.solidColor", json!({"color": "#ff0000"})).unwrap();
        s.edit("cache", |doc, active| {
            let fmt = doc.pixel_format();
            let l = doc.layer_mut(active.unwrap()).unwrap();
            let photocraft_doc::LayerContent::Fill(f) = &l.content else { return Err(EngineError::Other("not a fill layer".into())) };
            let fill = f.clone();
            let mut surface = photocraft_raster::Surface::new(fmt);
            surface.fill_rect(photocraft_geom::Rect::new(0, 0, 64, 48), &[1.0, 0.0, 0.0, 1.0]);
            l.fill_cache = Some(photocraft_doc::FillCache { fill, surface });
            Ok(())
        })
        .unwrap();
        s.execute(cmd, params).unwrap();
        let d = &s.active().unwrap().doc;
        assert_eq!(d.size.width, 100, "{cmd} grows the canvas");
        let px = photocraft_compose::render(d, d.bounds()).get(90, 20);
        assert!(px[3] > 0.99 && px[0] > 0.99 && px[1] < 0.01, "{cmd}: the fill covers the added area, got {px:?}");
    }
}

#[test]
fn journal_records_mutations_only() {
    let mut s = session_with_doc();
    s.execute("document.inspect", json!({})).unwrap();
    s.execute("layer.new.layer", json!({"name": "x"})).unwrap();
    let ids: Vec<&str> = s.journal.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["file.new", "layer.new.layer"]);
    // replaying the journal reproduces the document
    let mut replay = crate::session();
    for (id, p) in s.journal.clone() {
        replay.execute(&id, p).unwrap();
    }
    assert_eq!(replay.active().unwrap().doc.layer_count(), s.active().unwrap().doc.layer_count());
}

#[test]
fn command_list_reports_enablement() {
    let mut s = crate::session();
    let list = s.execute("command.list", json!({})).unwrap();
    let find = |id: &str| list.as_array().unwrap().iter().find(|c| c["id"] == id).unwrap().clone();
    assert_eq!(find("file.new")["enabled"], true);
    assert_eq!(find("layer.new.layer")["enabled"], false);
}

/// The Elliptical and Single Row/Column Marquee are `select.rect` options: a command-list filter
/// for "ellipse" or "marquee" finds it through its keywords (#5060).
#[test]
fn command_list_filter_finds_the_marquees_by_keyword() {
    let mut s = crate::session();
    let list = s.execute("command.list", json!({})).unwrap();
    let rows = list.as_array().unwrap();
    let found = |needle: &str| -> Vec<String> {
        rows.iter().filter(|c| crate::commands::list_entry_matches(c, needle)).map(|c| c["id"].as_str().unwrap().to_string()).collect()
    };
    for needle in ["ellipse", "Elliptical Marquee", "marquee", "single row", "SELECT.RECT"] {
        assert!(found(needle).contains(&"select.rect".to_string()), "{needle}: {:?}", found(needle));
    }
    let rect = rows.iter().find(|c| c["id"] == "select.rect").unwrap();
    assert!(rect["keywords"].as_str().is_some_and(|k| k.contains("Elliptical Marquee")), "{rect}");
    // Commands without keywords don't get an empty field, and the filter still reads id and label.
    assert!(rows.iter().find(|c| c["id"] == "file.new").unwrap().get("keywords").is_none());
    assert_eq!(found("gaussian blur"), ["filter.blur.gaussianBlur"]);
    assert!(found("no command is called this").is_empty());
}

/// The rename to "RAW Develop" is display only: the filter and RAW Defaults are still found by
/// Photoshop's "Camera Raw" name, which their keywords carry (#12403).
#[test]
fn command_list_filter_finds_the_raw_commands_by_their_photoshop_name() {
    let mut s = crate::session();
    let list = s.execute("command.list", json!({})).unwrap();
    let rows = list.as_array().unwrap();
    let found = |needle: &str| -> Vec<String> {
        rows.iter().filter(|c| crate::commands::list_entry_matches(c, needle)).map(|c| c["id"].as_str().unwrap().to_string()).collect()
    };
    for needle in ["camera raw", "Camera Raw", "CAMERA RAW"] {
        let ids = found(needle);
        assert!(ids.contains(&"filter.cameraRaw".to_string()), "{needle}: {ids:?}");
        assert!(ids.contains(&"edit.preferences.rawDefaults".to_string()), "{needle}: {ids:?}");
    }
    // What the menus show is the new name, and the keywords are not a label.
    let label = |id: &str| rows.iter().find(|c| c["id"] == id).unwrap()["label"].as_str().unwrap().to_string();
    assert_eq!(label("filter.cameraRaw"), "RAW Develop Filter…");
    assert_eq!(label("edit.preferences.rawDefaults"), "RAW Defaults…");
}

/// Every keyword entry names a real command, so a renamed id can't leave one behind.
#[test]
fn search_keywords_name_real_commands() {
    crate::install().unwrap();
    for (id, words) in crate::registry::SEARCH_KEYWORDS {
        assert!(crate::commands::find(id).is_some(), "keywords for unknown command {id}");
        assert!(!words.trim().is_empty(), "{id}");
    }
    assert!(crate::commands::search_keywords("select.rect").is_some());
    assert!(crate::commands::search_keywords("no.such.command").is_none());
}

#[test]
fn integer_params_accept_json_floats() {
    // UIs send coordinates as floats (e.g. 12.0); every integer parameter must accept them.
    let mut s = session_with_doc();
    s.execute("select.rect", json!({"x": 1.0, "y": 2.0, "width": 10.0, "height": 5.4})).unwrap();
    assert_eq!(s.execute("document.inspect", json!({})).unwrap()["selectionBounds"], json!([1, 2, 10, 5]));
    let px: Vec<f32> = serde_json::from_value(s.execute("document.pixel", json!({"x": 3.0, "y": 3.0})).unwrap()).unwrap();
    assert_eq!(px, vec![1.0, 1.0, 1.0, 1.0]);
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.translate", json!({"dx": 2.0, "dy": -1.0})).unwrap();
}

#[test]
fn move_to_refuses_to_nest_past_the_group_depth_cap() {
    let mut s = session_with_doc();
    let deep = s.execute("layer.new.layer", json!({"name": "Deep"})).unwrap()["layer"].as_u64().unwrap();
    for _ in 0..photocraft_doc::MAX_GROUP_DEPTH - 1 {
        s.execute("layer.groupLayers", json!({"layer": deep})).unwrap();
    }
    // Group Layers starts open with one layer; close the top group so `Leaf` lands at the root.
    let top = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.setExpanded", json!({"layer": top.0, "expanded": false})).unwrap();
    // `Deep` sits inside MAX - 1 groups. Moving a two-level group (G2 > G1 > Leaf) beside it
    // would put `Leaf` at MAX + 1.
    let path = s.active().unwrap().doc.path_of(photocraft_doc::LayerId(deep)).unwrap();
    assert_eq!(path.len() - 1, photocraft_doc::MAX_GROUP_DEPTH - 1);
    let leaf = s.execute("layer.new.layer", json!({"name": "Leaf"})).unwrap()["layer"].as_u64().unwrap();
    let g1 = s.execute("layer.groupLayers", json!({"layer": leaf})).unwrap()["layer"].as_u64().unwrap();
    let g = s.execute("layer.groupLayers", json!({"layer": g1})).unwrap()["layer"].as_u64().unwrap();
    let past = s.active().unwrap().history.past_len();
    let err = s.execute("layer.moveTo", json!({"layer": g, "target": deep, "position": "above"})).unwrap_err();
    assert!(err.to_string().contains("deeper than"), "{err}");
    assert!(s.active().unwrap().doc.max_group_depth() <= photocraft_doc::MAX_GROUP_DEPTH);
    assert_eq!(s.active().unwrap().history.past_len(), past, "no history step recorded");
    // A plain layer beside the deepest one still fits.
    s.execute("layer.moveTo", json!({"layer": leaf, "target": deep, "position": "above"})).unwrap();
    assert_eq!(s.active().unwrap().doc.max_group_depth(), photocraft_doc::MAX_GROUP_DEPTH - 1);
}

#[test]
fn artboard_from_layers_refuses_to_nest_past_the_group_depth_cap() {
    let mut s = session_with_doc();
    let leaf = s.execute("layer.new.layer", json!({"name": "Leaf"})).unwrap()["layer"].as_u64().unwrap();
    let mut top = leaf;
    for _ in 0..photocraft_doc::MAX_GROUP_DEPTH {
        top = s.execute("layer.groupLayers", json!({"layer": top})).unwrap()["layer"].as_u64().unwrap();
    }
    assert_eq!(s.active().unwrap().doc.max_group_depth(), photocraft_doc::MAX_GROUP_DEPTH);
    s.execute("layer.select", json!({"layer": top})).unwrap();
    let past = s.active().unwrap().history.past_len();
    let err = s.execute("layer.new.artboardFromLayers", json!({})).unwrap_err();
    assert!(err.to_string().contains("deeper than"), "{err}");
    assert_eq!(s.active().unwrap().doc.max_group_depth(), photocraft_doc::MAX_GROUP_DEPTH);
    assert_eq!(s.active().unwrap().history.past_len(), past, "no history step recorded");
}

#[test]
fn move_to_reorders_and_nests() {
    let mut s = session_with_doc();
    let a = s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("layer.new.layer", json!({"name": "B"})).unwrap()["layer"].as_u64().unwrap();
    let g = s.execute("layer.new.group", json!({"name": "G"})).unwrap()["layer"].as_u64().unwrap();
    let names = |s: &Session| s.active().unwrap().doc.layers.iter().map(|l| l.name.clone()).collect::<Vec<_>>();
    // bottom->top: Background, A, B, G ; move A above B
    s.execute("layer.moveTo", json!({"layer": a, "target": b, "position": "above"})).unwrap();
    assert_eq!(names(&s), ["Background", "B", "A", "G"]);
    s.execute("layer.moveTo", json!({"layer": a, "target": g, "position": "into"})).unwrap();
    assert_eq!(names(&s), ["Background", "B", "G"]);
    assert_eq!(s.execute("document.inspect", json!({})).unwrap()["layers"][0]["children"][0]["name"], "A");
    // groups can't go into themselves
    assert!(s.execute("layer.moveTo", json!({"layer": g, "target": a, "position": "into"})).is_err());
    // one undo step
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(names(&s), ["Background", "B", "A", "G"]);
}

#[test]
fn move_to_copy_rejects_bad_params() {
    let mut s = session_with_doc();
    let a = s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap();
    let past = s.active().unwrap().history.past_len();
    for p in [
        json!({"layer": a, "copy": true}),
        json!({"layer": a, "target": "x", "copy": true}),
        json!({"layer": a, "target": u64::MAX, "copy": true}),
        json!({"layer": u64::MAX, "target": a, "copy": true}),
        json!({"layer": a, "target": a, "position": "into", "copy": true}),
    ] {
        assert!(s.execute("layer.moveTo", p.clone()).is_err(), "{p}");
    }
    assert_eq!(s.active().unwrap().history.past_len(), past, "no history step recorded");
    assert_eq!(s.active().unwrap().doc.layers.len(), 2);
}

#[test]
fn move_selected_layers_into_existing_group_preserves_order_selection_and_one_undo() {
    let mut s = session_with_doc();
    let a = s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("layer.new.layer", json!({"name": "B"})).unwrap()["layer"].as_u64().unwrap();
    let c = s.execute("layer.new.layer", json!({"name": "C"})).unwrap()["layer"].as_u64().unwrap();
    let g = s.execute("layer.new.group", json!({"name": "Existing Group"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": a})).unwrap();
    s.execute("layer.select", json!({"layer": c, "mode": "add"})).unwrap();

    let past = s.active().unwrap().history.past_len();
    // Pass reversed IDs deliberately. The document order (A below C) must win.
    let r = s.execute("layer.moveTo", json!({"layers": [c, a], "target": g, "position": "into"})).unwrap();
    assert_eq!(r["moved"], 2);
    let st = s.active().unwrap();
    let root: Vec<_> = st.doc.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(root, ["Background", "B", "Existing Group"]);
    let names: Vec<_> = st.doc.layer(LayerId(g)).unwrap().children().unwrap().iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, ["A", "C"]);
    assert_eq!(st.history.past_len(), past + 1, "one drag = one undo step");
    assert_eq!(st.active_layer, Some(LayerId(c)), "preserve the active member");
    assert!(st.selected_layers().contains(&LayerId(a)));
    assert!(st.selected_layers().contains(&LayerId(c)));

    s.execute("edit.undo", json!({})).unwrap();
    let root: Vec<_> = s.active().unwrap().doc.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(root, ["Background", "A", "B", "C", "Existing Group"]);
    assert!(s.active().unwrap().doc.layer(LayerId(g)).unwrap().children().unwrap().is_empty());
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer(LayerId(g)).unwrap().children().unwrap().len(), 2);
    assert_eq!(b, s.active().unwrap().doc.layers[1].id.0);
}

#[test]
fn move_selected_layers_keeps_selected_group_children_and_supports_above_below() {
    let mut s = session_with_doc();
    let a = s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("layer.new.layer", json!({"name": "B"})).unwrap()["layer"].as_u64().unwrap();
    let c = s.execute("layer.new.layer", json!({"name": "C"})).unwrap()["layer"].as_u64().unwrap();
    let group = s.execute("layer.new.group", json!({"name": "G"})).unwrap()["layer"].as_u64().unwrap();
    // Made from C, not from G: like Photoshop a new group goes inside an open active group.
    s.execute("layer.select", json!({"layer": c})).unwrap();
    let target = s.execute("layer.new.group", json!({"name": "Target"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.moveTo", json!({"layer": b, "target": group, "position": "into"})).unwrap();

    let r = s.execute("layer.moveTo", json!({"layers": [b, group, a], "target": target, "position": "into"})).unwrap();
    assert_eq!(r["moved"], 2, "moving a group already carries its selected child");
    let target_children = s.active().unwrap().doc.layer(LayerId(target)).unwrap().children().unwrap();
    assert_eq!(target_children.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["A", "G"]);
    assert_eq!(target_children[1].children().unwrap()[0].id.0, b);
    assert!(s.active().unwrap().selected_layers().contains(&LayerId(b)), "nested selected child is still selected");

    s.execute("layer.moveTo", json!({"layers": [group, a], "target": c, "position": "above"})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["Background", "C", "A", "G", "Target"]);
    s.execute("layer.moveTo", json!({"layers": [group, a], "target": c, "position": "below"})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["Background", "A", "G", "C", "Target"]);
}

#[test]
fn move_selected_layers_invalid_targets_leave_document_and_history_unchanged() {
    let mut s = session_with_doc();
    let a = s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap();
    let g = s.execute("layer.new.group", json!({"name": "G"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.moveTo", json!({"layer": a, "target": g, "position": "into"})).unwrap();
    let outside = s.execute("layer.new.layer", json!({"name": "Outside"})).unwrap()["layer"].as_u64().unwrap();
    let root = s.active().unwrap().doc.layers.clone();
    let past = s.active().unwrap().history.past_len();
    for params in [
        json!({"layers": [g, a], "target": a, "position": "into"}),
        json!({"layers": [g], "target": g, "position": "above"}),
        json!({"layers": [g, outside], "target": g, "position": "into"}),
        json!({"layers": [g, outside], "target": a, "position": "below"}),
        json!({"layers": [a], "target": outside, "position": "into"}),
        json!({"layers": [a, a], "target": outside}),
        json!({"layers": [a, "bogus"], "target": outside}),
        json!({"layers": [], "target": outside}),
        json!({"layers": [u64::MAX], "target": outside}),
        json!({"layers": [a], "target": outside, "position": "sideways"}),
    ] {
        assert!(s.execute("layer.moveTo", params.clone()).is_err(), "{params}");
        assert_eq!(s.active().unwrap().history.past_len(), past, "{params}: no history step");
        assert_eq!(s.active().unwrap().doc.layers, root, "{params}: layers unchanged");
    }
}

#[test]
fn selecting_a_layer_does_not_dirty_the_document() {
    let mut s = session_with_doc();
    let bg = s.active().unwrap().doc.layers[0].id;
    assert!(!s.active().unwrap().is_dirty());
    s.execute("layer.select", json!({"layer": bg.0})).unwrap();
    assert!(!s.active().unwrap().is_dirty());
    s.execute("layer.new.layer", json!({})).unwrap();
    assert!(s.active().unwrap().is_dirty());
}

#[test]
fn selection_tools_do_not_dirty_the_document() {
    // #6865: marquee, lasso, Select All / Inverse / Deselect and their undo and redo are
    // history steps, but not edits, so a clean document stays clean.
    for depth in [8, 16, 32] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 64, "height": 48, "depth": depth})).unwrap();
        let past = s.active().unwrap().history.past_len();
        s.execute("select.rect", json!({"x": 2, "y": 2, "width": 20, "height": 10})).unwrap();
        s.execute("select.rect", json!({"x": 30, "y": 20, "width": 8, "height": 8, "ellipse": true, "mode": "add"})).unwrap();
        s.execute("select.lasso", json!({"points": [[0, 0], [40, 0], [20, 30]], "mode": "subtract"})).unwrap();
        s.execute("select.inverse", json!({})).unwrap();
        s.execute("select.all", json!({})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        assert!(s.active().unwrap().history.past_len() > past, "selections are still history steps");
        assert!(!s.active().unwrap().is_dirty(), "depth {depth}: selecting is not an edit");
        assert!(s.undo() && s.undo());
        assert!(s.redo());
        assert!(!s.active().unwrap().is_dirty(), "depth {depth}: undoing a selection is not an edit");
        s.execute("history.selectState", json!({"state": past})).unwrap();
        assert!(!s.active().unwrap().is_dirty(), "depth {depth}: stepping back over selections is not an edit");
        // A real edit still dirties, with or without a selection, and a selection can't clean it.
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        assert!(s.active().unwrap().is_dirty());
        s.execute("select.deselect", json!({})).unwrap();
        assert!(s.active().unwrap().is_dirty());
        assert!(s.undo());
        assert!(s.active().unwrap().is_dirty(), "the new layer is still unsaved");
    }
}

#[test]
fn selections_keep_a_document_with_a_video_layer_clean() {
    // #6865: video frames compare by tile pointer, so selecting in a document with a video
    // layer doesn't mark it modified either; changing the frames still does.
    let mut s = session_with_doc();
    s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
    let st = s.active_mut().unwrap();
    st.saved_revision = st.revision;
    s.execute("select.rect", json!({"x": 1, "y": 1, "width": 4, "height": 4})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    assert!(!s.active().unwrap().is_dirty(), "selecting is not an edit");
    assert!(s.undo());
    assert!(!s.active().unwrap().is_dirty(), "undoing a selection is not an edit");
    s.execute("layer.videoLayers.insertBlankFrame", json!({})).unwrap();
    assert!(s.active().unwrap().is_dirty(), "a new frame is an edit");
}

#[test]
fn coalesced_edits_share_one_history_step() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 20})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let steps = |s: &Session| s.active().unwrap().history.entries().len();
    let base = steps(&s);
    for o in [10, 20, 30] {
        s.execute("layer.setProps", json!({"opacity": o as f64 / 100.0, "coalesce": "drag-1"})).unwrap();
    }
    assert_eq!(steps(&s), base + 1, "three coalesced edits = one step");
    // A different key starts a new step; an uncoalesced edit breaks the chain.
    s.execute("layer.setProps", json!({"opacity": 0.4, "coalesce": "drag-2"})).unwrap();
    s.execute("layer.setProps", json!({"opacity": 0.5})).unwrap();
    s.execute("layer.setProps", json!({"opacity": 0.6, "coalesce": "drag-2"})).unwrap();
    assert_eq!(steps(&s), base + 4);
    // Undo returns to the state before the whole coalesced run.
    s.undo();
    s.undo();
    s.undo();
    s.undo();
    let st = s.active().unwrap();
    let l = st.doc.layer(st.active_layer.unwrap()).unwrap().opacity;
    assert!((l - 1.0).abs() < 1e-6, "{l}");
}

#[test]
fn type_edit_rerenders_cache_to_new_text() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 400})).unwrap();
    let r = s.execute("type.create", json!({"x": 50, "y": 200, "text": "Lorem Ipsum", "size": 48, "coalesce": "k"})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    let width = |s: &Session| {
        let st = s.active().unwrap();
        st.doc.layer(photocraft_doc::LayerId(id)).unwrap().surface().unwrap().content_bounds().width()
    };
    let w0 = width(&s);
    s.execute("type.edit", json!({"layer": id, "replace": {"start": 0, "end": 11, "text": "Photocraft"}, "coalesce": "k"})).unwrap();
    let w1 = width(&s);
    assert!(w0 > 150 && w1 > 150, "cache widths {w0} → {w1}");
}

#[test]
fn levels_and_curves_params_cover_output_and_channels() {
    use photocraft_doc::Adjustment;
    let a = crate::commands::adjustment_from_params("levels", &json!({"inBlack": 10, "outWhite": 200, "green": {"gamma": 1.5}}));
    let Adjustment::Levels { master, per_channel, .. } = a else { panic!() };
    assert!((master.in_black - 10.0 / 255.0).abs() < 1e-6 && (master.out_white - 200.0 / 255.0).abs() < 1e-6);
    assert_eq!(per_channel[1].gamma, 1.5);
    assert_eq!(per_channel[0].gamma, 1.0);
    let c = crate::commands::adjustment_from_params("curves", &json!({"points": [[0, 0], [128, 160], [255, 255]], "blue": [[0, 20], [255, 235]]}));
    let Adjustment::Curves { master, per_channel, .. } = c else { panic!() };
    assert_eq!(master.len(), 3);
    assert!((per_channel[2][0].output - 20.0 / 255.0).abs() < 1e-6);
    assert_eq!(per_channel[0].len(), 2);
}

#[test]
fn moving_a_layer_moves_its_effects_reference_point() {
    let mut s = session_with_doc();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("ref", |doc, active| {
        doc.layer_mut(active.unwrap()).unwrap().effects.reference = Some((-201.0, 9.0));
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 10, "dy": 5})).unwrap();
    let d = s.active().unwrap();
    let l = d.doc.layer(d.active_layer.unwrap()).unwrap();
    assert_eq!(l.effects.reference, Some((-191.0, 14.0)));
}

#[test]
fn marquee_feather_and_anti_aliased_ellipse() {
    let sel_at = |s: &Session, x: i32, y: i32| {
        let mut v = [0.0f32];
        if let Some(m) = s.active().unwrap().doc.selection.as_ref() {
            m.read_pixel(x, y, &mut v);
        }
        v[0]
    };
    // Hard rectangle: fully in or out.
    let mut s = session_with_doc();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    assert_eq!(sel_at(&s, 10, 20), 1.0);
    assert_eq!(sel_at(&s, 9, 20), 0.0);
    // Feather softens only the new shape's edge: partial coverage across the boundary.
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20, "feather": 3})).unwrap();
    let (inside, edge, outside) = (sel_at(&s, 20, 20), sel_at(&s, 10, 20), sel_at(&s, 8, 20));
    assert!(inside > 0.95 && edge > 0.2 && edge < 0.8 && outside > 0.0 && outside < edge, "{inside} {edge} {outside}");
    // Anti-aliased ellipse edges have partial coverage; aliased ones don't.
    let partial = |s: &Session| (0..48).flat_map(|y| (0..64).map(move |x| (x, y))).filter(|&(x, y)| (0.01..0.99).contains(&sel_at(s, x, y))).count();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 40, "height": 30, "ellipse": true})).unwrap();
    assert!(partial(&s) > 20);
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 40, "height": 30, "ellipse": true, "antiAlias": false})).unwrap();
    assert_eq!(partial(&s), 0);
}

#[test]
fn file_new_resolution_and_background_color() {
    let mut s = crate::session();
    s.tools.background = [1.0, 0.0, 0.0, 1.0];
    s.execute("file.new", json!({"width": 8, "height": 8, "resolution": 300, "background": "backgroundColor"})).unwrap();
    assert_eq!(s.active().unwrap().doc.resolution_dpi, 300.0);
    let p = px(&mut s, 2, 2);
    assert!(p[0] > 0.99 && p[1] < 0.01, "{p:?}");
}

#[test]
fn duplicating_the_background_unlocks_the_copy() {
    let mut s = session_with_doc();
    s.execute("layer.duplicate", json!({})).unwrap();
    let st = s.active().unwrap();
    let copy = st.doc.layer(st.active_layer.unwrap()).unwrap();
    assert_eq!(copy.name, "Background copy");
    assert_eq!(copy.locks, photocraft_doc::Locks::default());
    assert!(st.doc.layers[0].locks.transparency);
}

#[test]
fn advanced_blending_channels() {
    let mut s = session_with_doc();
    let r = s.execute("layer.new.layer", json!({})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    s.execute("layer.setProps", json!({"channels": [true, true, false]})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer(LayerId(id)).unwrap().excluded_channels, 0b100);
    let ins = crate::inspect::layer(s.active().unwrap().doc.layer(LayerId(id)).unwrap());
    assert_eq!(ins["channels"], json!([true, true, false, true]));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer(LayerId(id)).unwrap().excluded_channels, 0);
}

#[test]
fn move_document_reorders_tabs_and_keeps_the_active_one() {
    let mut s = crate::session();
    for name in ["a", "b", "c"] {
        s.execute("file.new", json!({"width": 4, "height": 4, "name": name})).unwrap();
    }
    let names = |s: &Session| s.documents().iter().map(|d| d.doc.name.clone()).collect::<Vec<_>>();
    let first = names(&s);
    s.set_active(0);
    assert_eq!(s.move_document(2, 0), Some(0));
    assert_eq!(names(&s), [first[2].clone(), first[0].clone(), first[1].clone()]);
    assert_eq!(s.active_index(), Some(1), "the active document follows its tab");
    // `to` past the end moves to the last tab; `from` out of range does nothing.
    assert_eq!(s.move_document(0, 99), Some(2));
    assert_eq!(names(&s), first);
    assert_eq!(s.move_document(3, 0), None);
    let mut v = vec![1, 2];
    assert_eq!(move_item(&mut v, 2, 0), None, "out of range: no panic, nothing moves");
    assert_eq!(v, [1, 2]);
    assert_eq!(names(&s), first);
    assert_eq!(s.active_index(), Some(0));
    // The command (for the UI, agents and scripts) moves the active document by default.
    assert_eq!(s.execute("document.move", json!({"to": 2})).unwrap(), json!({"document": 2}));
    assert_eq!(names(&s), [first[1].clone(), first[2].clone(), first[0].clone()]);
    assert_eq!(s.execute("document.move", json!({"document": 2, "to": 0})).unwrap(), json!({"document": 0}));
    assert_eq!(names(&s), first);
    for bad in [json!({}), json!({"to": -1}), json!({"to": "1"}), json!({"document": 3, "to": 0}), json!({"document": 1.5, "to": 0})] {
        assert!(s.execute("document.move", bad.clone()).is_err(), "{bad}");
    }
    assert_eq!(names(&s), first);
}

#[test]
fn adjustment_layer_disabled_diagnostics_use_grammatical_article() {
    let mut s = session_with_doc();
    s.execute("layer.newAdjustmentLayer.curves", json!({})).unwrap();

    let err_blur = s.execute("filter.blur.gaussianBlur", json!({"radius": 2})).unwrap_err().to_string();
    assert!(err_blur.contains("an Adjustment layer"), "expected 'an Adjustment layer', got: {err_blur}");
    assert!(!err_blur.contains("a Adjustment layer"), "found 'a Adjustment layer': {err_blur}");

    let err_equalize = s.execute("image.adjustments.equalize", json!({})).unwrap_err().to_string();
    assert!(err_equalize.contains("an Adjustment layer"), "expected 'an Adjustment layer', got: {err_equalize}");
    assert!(!err_equalize.contains("a Adjustment layer"), "found 'a Adjustment layer': {err_equalize}");

    let err_clear = s.execute("edit.clear", json!({})).unwrap_err().to_string();
    assert!(err_clear.contains("an Adjustment layer"), "expected 'an Adjustment layer', got: {err_clear}");
    assert!(!err_clear.contains("a Adjustment layer"), "found 'a Adjustment layer': {err_clear}");
}

#[test]
fn document_inspect_and_activate_invalid_index() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 2, "height": 2, "name": "first"})).unwrap();
    s.execute("file.new", json!({"width": 2, "height": 2, "name": "second"})).unwrap();

    assert!(s.execute("document.inspect", json!({})).is_ok());
    assert!(s.execute("document.inspect", json!({"document": 0})).is_ok());

    let err = s.execute("document.inspect", json!({"document": 9})).unwrap_err();
    assert_eq!(err.to_string(), "no document at index 9");

    let err_act = s.execute("document.activate", json!({"document": 9})).unwrap_err();
    assert_eq!(err_act.to_string(), "no document at index 9");
}

/// #7103: Photoshop's Select Document by offset (previous is -1, next +1) walks opening order
/// from the active document, wrapping at both ends. Bad params preserve the active document.
#[test]
fn document_activate_by_offset_walks_opening_order() {
    let mut s = crate::session();
    for name in ["a", "b", "c"] {
        s.execute("file.new", json!({"width": 2, "height": 2, "name": name})).unwrap();
    }
    let active = |s: &Session| s.active().unwrap().doc.name.clone();
    assert_eq!(active(&s), "c");
    assert_eq!(s.execute("document.activate", json!({"offset": -2})).unwrap(), json!({"document": 0}));
    assert_eq!(active(&s), "a");
    assert_eq!(s.execute("document.activate", json!({"offset": 1})).unwrap(), json!({"document": 1}));
    assert_eq!(active(&s), "b");
    s.execute("document.activate", json!({"offset": 0})).unwrap();
    assert_eq!(active(&s), "b");
    assert_eq!(s.execute("document.activate", json!({"document": 2})).unwrap(), json!({"document": 2}));
    // A null key counts as omitted.
    s.execute("document.activate", json!({"document": null, "offset": -1})).unwrap();
    assert_eq!(active(&s), "b");

    for (offset, name) in [(2, "a"), (-2, "c"), (i64::MAX, "c"), (i64::MIN, "c")] {
        s.execute("document.activate", json!({"document":1})).unwrap();
        s.execute("document.activate", json!({"offset":offset})).unwrap();
        assert_eq!(active(&s), name, "{offset}");
    }
    s.execute("document.activate", json!({"document":1})).unwrap();
    for (params, typo) in [(json!({"document": 0, "ofset": 1}), "ofset"), (json!({"offset": 1, "documnt": 0}), "documnt")] {
        let err = s.execute("document.activate", params).unwrap_err().to_string();
        assert!(err.contains(&format!("unknown parameter `{typo}`")), "{err}");
        assert_eq!(active(&s), "b", "the rejected command must not switch documents");
    }
    for bad in [
        json!({}),
        json!({"offset": null}),
        json!({"offset": 1.5}),
        json!({"offset": "1"}),
        json!({"offset": u64::MAX}),
        json!({"document": 0, "offset": 1}),
        json!({"document": -1}),
    ] {
        assert!(s.execute("document.activate", bad.clone()).is_err(), "{bad}");
        assert_eq!(active(&s), "b", "{bad}");
    }
    // Dragging "c" first changes tab indices, not the opening order a, b, c.
    s.execute("document.move", json!({"document": 2, "to": 0})).unwrap();
    assert_eq!(active(&s), "b");
    assert_eq!(s.execute("document.activate", json!({"offset":-2})).unwrap(), json!({"document":0}));
    assert_eq!(active(&s), "c", "wrapping follows opening order, not tab position");
    s.execute("document.activate", json!({"document":2})).unwrap();
    assert_eq!(s.execute("document.activate", json!({"offset": -1})).unwrap(), json!({"document": 1}));
    assert_eq!(active(&s), "a");
    assert_eq!(s.execute("document.activate", json!({"offset": 2})).unwrap(), json!({"document": 0}));
    assert_eq!(active(&s), "c");
    // Absolute indices and the returned document index remain in visual-tab order.
    s.execute("document.activate", json!({"document": 2})).unwrap();
    assert_eq!(active(&s), "b");
    assert_eq!(s.execute("document.activate", json!({"offset": 0})).unwrap(), json!({"document": 2}));
    s.execute("document.activate", json!({"document": 0})).unwrap();
    assert_eq!(active(&s), "c");
}

#[test]
fn document_activate_opening_order_survives_close_and_reopen_with_persisted_ids() {
    let mut s = crate::session();
    // Persisted IDs can be non-monotonic or duplicated: opening order cannot be sorted by ID.
    for (name, id) in [("a", 300), ("b", 100), ("c", 300)] {
        let mut doc = Document::new(name, photocraft_geom::Size::new(2, 2), photocraft_doc::ColorMode::Rgb, photocraft_color::SampleType::U8);
        doc.id = photocraft_doc::DocId(id);
        s.add_document(doc, None);
    }
    let a = s.documents()[0].doc.id;
    let b = s.documents()[1].doc.id;
    let c = s.documents()[2].doc.id;
    assert_ne!(a, c, "admission replaces an already-open persisted ID");
    s.move_document(2, 0).unwrap(); // Visual tabs c, a, b; opening order a, b, c.
    assert_eq!(s.execute("document.activate", json!({"offset": -1})).unwrap(), json!({"document": 2}));
    assert_eq!(s.active().unwrap().doc.id, b);
    let closed = s.close(2).unwrap(); // Closing the middle opening leaves a, c.
    assert_eq!(closed.doc.id, b);
    s.set_active(0); // c is visually first, but a is still its predecessor.
    assert_eq!(s.execute("document.activate", json!({"offset": -1})).unwrap(), json!({"document": 1}));
    assert_eq!(s.active().unwrap().doc.id, a);
    s.add_document((*closed.doc).clone(), None); // Reopened b goes last, even with the same ID.
    assert_eq!(s.active().unwrap().doc.id, b);
    assert_eq!(s.execute("document.activate", json!({"offset": -1})).unwrap(), json!({"document": 0}));
    assert_eq!(s.active().unwrap().doc.id, c);
    assert!(s.close(99).is_none(), "invalid close must leave both orders alone");
    assert_eq!(s.execute("document.activate", json!({"offset": 1})).unwrap(), json!({"document": 2}));
    assert_eq!(s.active().unwrap().doc.id, b);
    while !s.documents().is_empty() {
        s.close(0).unwrap();
    }
    s.execute("file.new", json!({"width": 2, "height": 2, "name": "fresh"})).unwrap();
    assert_eq!(s.execute("document.activate", json!({"offset": 0})).unwrap(), json!({"document": 0}));
    assert_eq!(s.execute("document.activate", json!({"offset": -1})).unwrap(), json!({"document": 0}));
    assert_eq!(s.execute("document.activate", json!({"offset": 1})).unwrap(), json!({"document": 0}));
    assert_eq!(s.active().unwrap().doc.name, "fresh");
}

/// #2166, measured in Photoshop 25.1: a layer mask and the layer pixels keep separate
/// foreground/background pairs, swapped when the edit target changes.
#[test]
fn mask_and_pixels_keep_their_own_colour_pair() {
    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
    const GRAY: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
    let [white, black] = ToolState::MASK_COLORS;
    let mut s = session_with_doc();
    s.execute("tools.setColors", json!({"foreground": "#ff0000", "background": "#0000ff"})).unwrap();
    let pair = |s: &Session| (s.tools.foreground, s.tools.background);
    assert!(!s.tools.target_mask(false), "already on the pixels: nothing changes");
    assert_eq!(pair(&s), (RED, BLUE));
    assert!(s.tools.target_mask(true));
    assert_eq!(pair(&s), (white, black), "a mask starts at white/black");
    assert!(!s.tools.target_mask(true), "targeting it again changes nothing");
    assert_eq!(pair(&s), (white, black));
    s.tools.target_mask(false);
    assert_eq!(pair(&s), (RED, BLUE), "the pixels get their colours back");
    s.execute("tools.setColors", json!({"foreground": "#00ff00"})).unwrap();
    s.tools.target_mask(true);
    assert_eq!(pair(&s), (white, black));
    s.tools.target_mask(false);
    assert_eq!(pair(&s), (GREEN, BLUE), "a colour picked on the pixels is remembered");
    // A colour picked while the mask is targeted is remembered for masks.
    s.tools.target_mask(true);
    s.execute("tools.setColors", json!({"foreground": "#808080"})).unwrap();
    let mask_fg = s.tools.foreground;
    assert!((mask_fg[0] - GRAY[0]).abs() < 0.01);
    s.tools.target_mask(false);
    assert_eq!(pair(&s), (GREEN, BLUE));
    s.tools.target_mask(true);
    assert_eq!(pair(&s), (mask_fg, black));
}

#[test]
fn delete_layer_selects_neighbour_and_undo_restores_layer() {
    for deleted_index in 0..3 {
        let mut s = session_with_doc();
        let ids = ["bottom", "middle", "top"].map(|name| LayerId(s.execute("layer.new.layer", json!({"name":name})).unwrap()["layer"].as_u64().unwrap()));
        if deleted_index == 0 {
            let background = s.active().unwrap().doc.layers[0].id;
            s.execute("layer.delete", json!({"layer":background.0})).unwrap();
        }
        s.execute("layer.select", json!({"layer":ids[deleted_index].0})).unwrap();
        s.execute("layer.delete", json!({})).unwrap();
        let neighbour = if deleted_index == 0 { ids[1] } else { ids[deleted_index - 1] };
        assert_eq!(s.active().unwrap().active_layer, Some(neighbour));
        assert_eq!(s.active().unwrap().selected_layers, vec![neighbour]);
        assert!(s.active().unwrap().doc.layer(ids[deleted_index]).is_none());
        s.undo();
        assert!(s.active().unwrap().doc.layer(ids[deleted_index]).is_some());
        assert!(s.active().unwrap().active_layer.is_some_and(|id| s.active().unwrap().doc.layer(id).is_some()));
        s.redo();
        assert_eq!(s.active().unwrap().active_layer, Some(neighbour));
    }
}

#[test]
fn delete_multiple_layers_selects_next_survivor() {
    let mut s = session_with_doc();
    let ids = ["bottom", "middle", "top"].map(|name| LayerId(s.execute("layer.new.layer", json!({"name":name})).unwrap()["layer"].as_u64().unwrap()));
    s.execute("layer.select", json!({"layer":ids[1].0})).unwrap();
    s.execute("layer.select", json!({"layer":ids[2].0,"mode":"add"})).unwrap();
    s.execute("layer.delete", json!({})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(ids[0]));
    assert!(s.active().unwrap().doc.layer(ids[1]).is_none());
    assert!(s.active().unwrap().doc.layer(ids[2]).is_none());
    s.undo();
    assert_eq!(s.active().unwrap().active_layer, Some(ids[2]));
}

#[test]
fn delete_layer_neighbours_follow_group_row_order() {
    let mut s = session_with_doc();
    let background = s.active().unwrap().active_layer.unwrap();
    let lower = LayerId(s.execute("layer.new.layer", json!({"name":"Below group"})).unwrap()["layer"].as_u64().unwrap());
    let child = LayerId(s.execute("layer.new.layer", json!({"name":"Child"})).unwrap()["layer"].as_u64().unwrap());
    let group = LayerId(s.execute("layer.groupLayers", json!({"name":"Group"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer":child.0})).unwrap();
    s.execute("layer.delete", json!({})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(lower), "the next row below a group's final child is outside the group");
    s.undo();
    s.execute("layer.delete", json!({"layer":background.0})).unwrap();
    s.execute("layer.setExpanded", json!({"layer":group.0,"expanded":false})).unwrap();
    s.execute("layer.select", json!({"layer":lower.0})).unwrap();
    s.execute("layer.delete", json!({})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(group), "fallback above uses the collapsed group header, not its hidden child");
}

#[test]
fn delete_layer_preserves_an_unaffected_active_layer_and_last_layer_guard() {
    let mut s = session_with_doc();
    let background = s.active().unwrap().active_layer.unwrap();
    let other = LayerId(s.execute("layer.new.layer", json!({"name":"Other"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.delete", json!({"layer":background.0})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(other));
    let before = s.active().unwrap().history.past_len();
    assert!(s.execute("layer.delete", json!({})).is_err());
    assert_eq!(s.active().unwrap().doc.layer_count(), 1);
    assert_eq!(s.active().unwrap().active_layer, Some(other));
    assert_eq!(s.active().unwrap().history.past_len(), before);
}

/// `restore_layer_selection` puts a multi-layer selection back, drops gone layers, keeps a clean
/// document clean, and refuses a gone active layer without changing anything.
#[test]
fn restore_layer_selection_puts_back_what_still_exists() {
    let mut s = session_with_doc();
    let id = |v: Value| LayerId(v["layer"].as_u64().unwrap());
    let a = id(s.execute("layer.new.layer", json!({})).unwrap());
    let b = id(s.execute("layer.new.layer", json!({})).unwrap());
    let gone = LayerId(u64::MAX);
    s.active_mut().unwrap().saved_revision = s.active().unwrap().revision;
    s.restore_layer_selection(Some(b), &[a, gone, b], Some(a)).unwrap();
    let st = s.active().unwrap();
    assert_eq!((st.active_layer, st.selected_layers().to_vec(), st.layer_anchor), (Some(b), vec![a, b], Some(a)));
    assert_eq!(st.saved_revision, st.revision, "selection is not an edit");
    let snap = |s: &Session| {
        let st = s.active().unwrap();
        (st.active_layer, st.selected_layers().to_vec(), st.layer_anchor, st.revision, st.saved_revision)
    };
    let before = snap(&s);
    assert!(matches!(s.restore_layer_selection(Some(gone), &[gone], None), Err(EngineError::NoLayer(_))));
    assert_eq!(snap(&s), before, "an error changes nothing");
    s.restore_layer_selection(None, &[a], Some(a)).unwrap();
    let st = s.active().unwrap();
    assert_eq!((st.active_layer, st.selected_layers().to_vec(), st.layer_anchor), (None, vec![], None), "no layer selected");
    assert!(crate::session().restore_layer_selection(None, &[], None).is_err(), "no document");
}

/// #4535: every edit snapshots the document into history. The large payloads it carries (the
/// XMP packet, Duotone's PSD data, an unsupported adjustment's bytes) are shared between the
/// snapshot and the document, not copied per state.
#[test]
fn history_states_share_large_document_payloads() {
    use photocraft_doc::{Adjustment, Duotone, DuotoneInk, Layer, LayerContent};
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    let raw_id = {
        let st = s.active_mut().unwrap();
        let doc = std::sync::Arc::make_mut(st.doc_mut());
        doc.metadata.xmp = Some("x".repeat(1 << 20).into());
        doc.duotone = Some(Duotone { inks: vec![DuotoneInk::new("Black", [0.0; 3])], psd_raw: Some(vec![7u8; 1 << 16].into()) });
        let layer = Layer::new("kept", LayerContent::Adjustment(Adjustment::Unsupported { psd_key: "abcd".into(), raw: vec![9u8; 1 << 16].into() }));
        let id = layer.id;
        doc.layers.push(layer);
        id
    };
    s.execute("layer.new.layer", json!({})).unwrap();
    let st = s.active().unwrap();
    let before = st.history.state(st.history.past_len() - 1).unwrap();
    let (now, then) = (&st.doc, &before);
    assert!(!std::sync::Arc::ptr_eq(now, then), "the edit made a new document");
    let xmp = |d: &Document| d.metadata.xmp.clone().unwrap();
    assert!(std::sync::Arc::ptr_eq(&xmp(now), &xmp(then)), "the XMP packet is shared");
    let duotone = |d: &Document| d.duotone.as_ref().and_then(|d| d.psd_raw.clone()).unwrap();
    assert!(std::sync::Arc::ptr_eq(&duotone(now), &duotone(then)), "the Duotone data is shared");
    let raw = |d: &Document| match &d.layer(raw_id).unwrap().content {
        LayerContent::Adjustment(Adjustment::Unsupported { raw, .. }) => raw.clone(),
        other => panic!("{other:?}"),
    };
    assert!(std::sync::Arc::ptr_eq(&raw(now), &raw(then)), "the adjustment's bytes are shared");
}

#[test]
fn the_document_activation_generation_bumps_on_switch_and_back() {
    let mut s = session_with_doc();
    let first = s.active().unwrap().doc.id;
    let g1 = s.active_generation();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    let second = s.active().unwrap().doc.id;
    assert_ne!(second, first);
    let g2 = s.active_generation();
    assert!(g2 > g1, "opening a document activates it");
    let i = s.documents().iter().position(|d| d.doc.id == first).expect("the first document");
    assert!(s.set_active(i));
    let g3 = s.active_generation();
    assert!(g3 > g2, "switching back is a new activation");
    // Re-selecting the already-active document is not a switch; neither is an edit.
    assert!(s.set_active(i));
    assert_eq!(s.active_generation(), g3);
    s.execute("layer.new.layer", json!({})).unwrap();
    assert_eq!(s.active_generation(), g3);
    assert_eq!(s.active().unwrap().doc.id, first);
}

#[test]
fn the_active_layer_change_count_moves_only_when_a_command_changes_the_active_layer() {
    let mut s = session_with_doc();
    s.execute("layer.new.layer", json!({})).unwrap();
    let a = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let b = s.active().unwrap().active_layer.unwrap();
    let n = s.active_layer_changes();
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    assert_eq!(s.active_layer_changes(), n, "selecting the active layer again changes nothing");
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    assert!(s.active_layer_changes() > n);
    let m = s.active_layer_changes();
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    assert!(s.active_layer_changes() >= m + 2, "a round trip back to the same layer still counts");
}

#[test]
fn direct_selection_calls_count_active_layer_changes_only_when_the_layer_changes() {
    let mut s = session_with_doc();
    s.execute("layer.new.layer", json!({})).unwrap();
    let a = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let b = s.active().unwrap().active_layer.unwrap();
    let count = |s: &Session| s.active_layer_changes();
    let n = count(&s);
    s.select_layer(b).unwrap();
    assert_eq!(count(&s), n, "select_layer of the active layer");
    s.select_layer(a).unwrap();
    assert_eq!(count(&s), n + 1, "select_layer of another layer");
    s.restore_layer_selection(Some(a), &[a], Some(a)).unwrap();
    assert_eq!(count(&s), n + 1, "restore_layer_selection of the same active layer");
    s.restore_layer_selection(Some(b), &[b], Some(b)).unwrap();
    assert_eq!(count(&s), n + 2, "restore_layer_selection of another layer");
    layer_multi_cmds::set_selection(&mut s, vec![b], Some(b), Some(b)).unwrap();
    assert_eq!(count(&s), n + 2, "set_selection of the same active layer");
    layer_multi_cmds::set_selection(&mut s, vec![a], Some(a), Some(a)).unwrap();
    assert_eq!(count(&s), n + 3, "set_selection of another layer");
    s.set_active_layer(Some(a));
    assert_eq!(count(&s), n + 3, "set_active_layer of the same layer");
    s.set_active_layer(Some(b));
    assert_eq!(count(&s), n + 4, "set_active_layer of another layer");
}

#[test]
fn the_active_layer_marker_advances_for_a_new_document_and_not_for_a_same_layer_select() {
    let mut s = session_with_doc();
    let before = s.active_layer_changes();
    let id = s.active().unwrap().active_layer.unwrap();
    s.select_layer(id).unwrap();
    assert_eq!(s.active_layer_changes(), before, "re-selecting the active layer leaves the marker alone");
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    assert!(s.active_layer_changes() > before, "a new active document advances the marker");
}
