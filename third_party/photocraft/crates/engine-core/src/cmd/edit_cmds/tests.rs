use super::*;

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("paint", |doc, a| {
        doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(10, 10, 50, 30), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s
}

#[test]
fn new_clipboard_document_rejects_an_unrepresentable_origin() {
    let mut s = crate::session();
    let mut surface = Surface::new(PixelFormat::RGBA8);
    surface.write_pixel(i32::MIN, 0, &[1.0, 0.0, 0.0, 1.0]);
    *s.clipboard = Some(Clip {
        svg: None,
        components: None,
        surface,
        bounds: Rect::from_xywh(i32::MIN, 0, 1, 1),
        layers: None,
        resolution: None,
        source: None,
        board: None,
    });
    let result = new_from_clipboard(&mut s);
    assert!(result.unwrap_err().to_string().contains("clipboard origin"));
    assert!(s.execute("file.newFromClipboard", json!({})).is_err());
    assert!(s.documents().is_empty());
    assert_eq!(s.clipboard.as_ref().unwrap().surface.rgba(i32::MIN, 0), [1.0, 0.0, 0.0, 1.0]);
}

/// #8945: pixels copied in one document land in place when pasted back into it, and centred
/// in another, even where their old position would fit (Photoshop's Paste).
#[test]
fn paste_centres_pixels_from_another_document() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]), "back into its own document: in place");
    s.execute("file.new", json!({"width": 100, "height": 80, "background": "white"})).unwrap();
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([30, 25]), "into another document: centred");
    // An image from another app has no source document: centred too.
    *s.clipboard = s.clipboard.take().map(|c| Clip { source: None, ..c });
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([30, 25]));
    // Paste in Place still keeps the position.
    let r = s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]));
}

#[test]
fn ordinary_raster_paste_centers_cross_document_pixels_on_selection_without_a_mask() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 12, "height": 8, "background": "white"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    for (source_is_external, id, params, offset, masked) in [
        (false, "edit.paste", json!({}), [32, 21], false),
        (true, "edit.paste", json!({"center": [70, 60]}), [64, 56], false),
        (true, "edit.pasteSpecial.pasteInto", json!({}), [32, 21], true),
    ] {
        if source_is_external {
            *s.clipboard = s.clipboard.take().map(|clip| Clip { source: None, ..clip });
        }
        s.execute("select.rect", json!({"x": 32, "y": 21, "width": 12, "height": 8})).unwrap();
        let result = s.execute(id, params).unwrap();
        let st = s.active().unwrap();
        let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
        assert_eq!(layer.mask.is_some(), masked, "{id}");
        assert_eq!(layer.surface().unwrap().content_bounds(), Rect::from_xywh(offset[0], offset[1], 12, 8), "{id}: {result}");
    }
}

/// The reference application centres a same-document paste on the active selection too: on a moved
/// selection, and on the copied one when the copied pixels only fill part of it (#21540).
#[test]
fn same_document_paste_centres_on_the_active_selection() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let layer = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.edit("paint", |doc, a| {
        doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::from_xywh(50, 50, 40, 20), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    let paste = |s: &mut Session| {
        s.execute("edit.paste", json!({})).unwrap();
        let st = s.active().unwrap();
        st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().content_bounds()
    };
    let rect = |s: &mut Session, [x, y, w, h]: [i32; 4]| s.execute("select.rect", json!({"x": x, "y": y, "width": w, "height": h})).unwrap();
    for (copy, select, expected) in [
        ([50, 50, 40, 20], Some([200, 150, 60, 40]), Rect::from_xywh(210, 160, 40, 20)),
        ([30, 30, 100, 100], None, Rect::from_xywh(60, 70, 40, 20)),
        ([30, 30, 100, 100], Some([250, 50, 100, 100]), Rect::from_xywh(280, 90, 40, 20)),
    ] {
        s.execute("layer.select", json!({"layer": layer})).unwrap();
        rect(&mut s, copy);
        s.execute("edit.copy", json!({})).unwrap();
        if let Some(select) = select {
            rect(&mut s, select);
        }
        assert_eq!(paste(&mut s), expected, "copied {copy:?}, selected {select:?}");
    }
    // Without a selection a same-document copy that fits keeps its place.
    s.execute("layer.select", json!({"layer": layer})).unwrap();
    rect(&mut s, [50, 50, 40, 20]);
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    assert_eq!(paste(&mut s), Rect::from_xywh(50, 50, 40, 20));
}

#[test]
fn ordinary_raster_paste_centers_on_off_canvas_selection_before_clamping() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 12, "height": 8, "background": "white"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();

    for (points, clamps_at_origin) in [([[200, 200], [-150, 200], [200, -150]], false), ([[100, 100], [-250, 100], [100, -250]], true)] {
        s.execute("select.lasso", json!({"points": points, "polygonal": true})).unwrap();
        let doc = &s.active().unwrap().doc;
        let bounds = doc.selection.as_ref().unwrap().content_bounds();
        assert!(bounds.x0 < 0 && bounds.y0 < 0 && !bounds.intersect(&doc.bounds()).is_empty());

        let left = ((f64::from(bounds.x0) + f64::from(bounds.x1)) / 2.0 - 6.0).round() as i32;
        let top = ((f64::from(bounds.y0) + f64::from(bounds.y1)) / 2.0 - 4.0).round() as i32;
        assert_eq!(left < 0 && top < 0, clamps_at_origin);
        let expected = Rect::from_xywh(left.max(0), top.max(0), 12, 8);

        s.execute("edit.paste", json!({"viewportCenter": [300, 200]})).unwrap();
        let st = s.active().unwrap();
        let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
        assert!(layer.mask.is_none());
        assert_eq!(layer.surface().unwrap().content_bounds(), expected);
    }
}

#[test]
fn paste_centers_clipboard_bounds_near_coordinate_limits() {
    for origin in [i32::MAX - 512, i32::MIN + 512] {
        let clip = Clip {
            svg: None,
            components: None,
            surface: Surface::new(PixelFormat::RGBA8),
            bounds: Rect::from_xywh(origin, origin, 2, 2),
            layers: None,
            resolution: None,
            source: None,
            board: None,
        };
        let (dx, dy) = paste_offset(&clip, DocId(1), Rect::new(0, 0, 20, 20), &json!({}), false);
        assert_eq!(i64::from(origin) + i64::from(dx), 9);
        assert_eq!(i64::from(origin) + i64::from(dy), 9);
        let clip = Clip { bounds: Rect::new(0, 0, 2, 2), ..clip };
        let (dx, dy) = paste_offset(&clip, DocId(1), Rect::from_xywh(origin, origin, 20, 20), &json!({}), false);
        assert_eq!(dx, origin + 9);
        assert_eq!(dy, origin + 9);
    }
}

#[test]
fn injected_clear_buffer_failure_leaves_the_document_unchanged() {
    let mut s = session();
    let st = s.active().unwrap();
    let id = st.active_layer.unwrap();
    let before = st.doc.layer(id).unwrap().surface().unwrap().clone();
    let revision = st.revision;

    crate::allocation::fail_next_for_test();
    let result = s.execute("edit.clear", json!({}));

    assert!(result.as_ref().is_err_and(|e| e.to_string().contains("not enough memory for erasing pixels")));
    let st = s.active().unwrap();
    assert_eq!(st.doc.layer(id).unwrap().surface(), Some(&before));
    assert_eq!(st.revision, revision);
}

#[test]
fn injected_copy_buffer_failure_does_not_change_document_or_clipboard() {
    let mut s = session();
    let st = s.active().unwrap();
    let id = st.active_layer.unwrap();
    let before = st.doc.layer(id).unwrap().surface().unwrap().clone();
    let revision = st.revision;

    crate::allocation::fail_next_for_test();
    let result = s.execute("edit.copy", json!({}));

    assert!(result.as_ref().is_err_and(|e| e.to_string().contains("not enough memory for copying pixels")));
    let st = s.active().unwrap();
    assert_eq!(st.doc.layer(id).unwrap().surface(), Some(&before));
    assert_eq!(st.revision, revision);
    assert!(s.clipboard.is_none());
}

#[test]
fn injected_paste_failure_does_not_change_document_or_clipboard() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 8, "height": 8})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    let before_clip = s.clipboard.as_ref().cloned();
    let st = s.active().unwrap();
    let before_doc = (*st.doc).clone();
    let revision = st.revision;
    let history_len = st.history.past_len();

    crate::allocation::fail_next_for_test();
    let result = s.execute("edit.paste", json!({}));

    assert!(result.as_ref().is_err_and(|e| e.to_string().contains("not enough memory for pasting pixels")));
    let st = s.active().unwrap();
    assert_eq!(*st.doc, before_doc);
    assert_eq!(st.revision, revision);
    assert_eq!(st.history.past_len(), history_len);
    let after_clip = s.clipboard.as_ref().expect("clipboard remains available");
    let before_clip = before_clip.as_ref().expect("clipboard was populated");
    assert_eq!(after_clip.bounds, before_clip.bounds);
    assert_eq!(after_clip.surface, before_clip.surface);
}

#[test]
fn injected_transform_failure_keeps_pixels_and_history() {
    let mut s = session();
    let st = s.active().unwrap();
    let id = st.active_layer.unwrap();
    let before = st.doc.layer(id).unwrap().surface().unwrap().clone();
    let revision = st.revision;
    let history_len = st.history.past_len();

    crate::allocation::fail_next_for_test();
    let result = s.execute("edit.transform", json!({"matrix": [1, 0, 0, 1, 20, 30]}));

    assert!(result.as_ref().is_err_and(|e| e.to_string().contains("not enough memory for transforming pixels")));
    let st = s.active().unwrap();
    assert_eq!(st.doc.layer(id).unwrap().surface(), Some(&before));
    assert_eq!(st.revision, revision);
    assert_eq!(st.history.past_len(), history_len);
}

fn active_bounds(s: &Session) -> Rect {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().content_bounds()
}

/// New from Clipboard takes the copied document's resolution (Photoshop's Clipboard preset),
/// so a later Image Size by resolution scales from the right size.
#[test]
fn new_from_clipboard_keeps_the_source_resolution() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 60, "height": 40, "resolution": 300})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.newFromClipboard", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.resolution_dpi, 300.0);
}

#[test]
fn copy_paste_in_place_and_centred() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(10, 10, 30, 30));
    assert!(s.active().unwrap().doc.selection.is_none());
    s.execute("edit.paste", json!({"center": [70, 70]})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(60, 60, 80, 80));
    assert_eq!(s.active().unwrap().doc.layers.len(), 4);
}

/// A `w`×`h` document with an opaque `cw`×`ch` image from another app on the clipboard.
fn external_clip_session(w: i32, h: i32, cw: i32, ch: i32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": h})).unwrap();
    let mut surface = Surface::new(PixelFormat::RGBA8);
    surface.fill_rect(Rect::new(0, 0, cw, ch), &[1.0, 0.0, 0.0, 1.0]);
    *s.clipboard =
        Some(Clip { svg: None, components: None, surface, bounds: Rect::new(0, 0, cw, ch), layers: None, resolution: None, source: None, board: None });
    s
}

/// #6759: wherever the view is centred, a paste that fits the canvas stays wholly on it.
#[test]
fn paste_that_fits_stays_on_the_canvas() {
    for (w, h, center, want) in [
        (60, 100, [40.0, 45.0], Rect::new(0, 0, 60, 100)),
        (60, 100, [-500.0, 900.0], Rect::new(0, 0, 60, 100)),
        (100, 100, [10.0, 80.0], Rect::new(0, 0, 60, 100)),
        (100, 100, [95.0, 50.0], Rect::new(40, 0, 100, 100)),
        (100, 120, [50.0, 60.0], Rect::new(20, 10, 80, 110)),
    ] {
        let mut s = external_clip_session(w, h, 60, 100);
        s.execute("edit.paste", json!({ "center": center })).unwrap();
        assert_eq!(active_bounds(&s), want, "{w}x{h} canvas, view centre {center:?}");
    }
}

/// #6759: a paste larger than the canvas starts at its top-left corner, wherever the view is.
#[test]
fn paste_larger_than_the_canvas_starts_at_its_top_left() {
    for center in [[0.0, 0.0], [25.0, 20.0], [1000.0, 1000.0], [-1000.0, 30.0]] {
        let mut s = external_clip_session(50, 40, 60, 100);
        s.execute("edit.paste", json!({ "center": center })).unwrap();
        assert_eq!(active_bounds(&s), Rect::new(0, 0, 60, 100), "view centre {center:?}");
    }
    // Wider but not taller: at the left edge, and wholly inside vertically.
    for (center, want) in
        [([500.0, 500.0], Rect::new(0, 100, 60, 200)), ([-500.0, -500.0], Rect::new(0, 0, 60, 100)), ([25.0, 120.0], Rect::new(0, 70, 60, 170))]
    {
        let mut s = external_clip_session(50, 200, 60, 100);
        s.execute("edit.paste", json!({ "center": center })).unwrap();
        assert_eq!(active_bounds(&s), want, "view centre {center:?}");
    }
}

/// Paste Into centres on the selection even where that runs off the canvas.
#[test]
fn paste_into_is_not_clamped_to_the_canvas() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 40, "height": 20})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("select.rect", json!({"x": 90, "y": 90, "width": 10, "height": 10})).unwrap();
    s.execute("edit.pasteSpecial.pasteInto", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(75, 85, 115, 105));
}

/// The clamp never overflows or panics: NaN, infinite and `i32`-limit shifts saturate (Rule 9).
#[test]
fn paste_offset_clamp_survives_extreme_coordinates() {
    assert_eq!(clamp_shift(f64::NAN, 0, 10, 0, 100), 0);
    assert_eq!(clamp_shift(f64::INFINITY, 0, 10, 0, 100), 90);
    assert_eq!(clamp_shift(f64::NEG_INFINITY, i32::MIN, i32::MAX, 0, 1), i32::MAX);
    assert_eq!(clamp_shift(1e30, i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX), i32::MAX);
    let clip = Clip {
        svg: None,
        components: None,
        surface: Surface::new(PixelFormat::RGBA8),
        bounds: Rect::new(i32::MAX - 2, i32::MAX - 2, i32::MAX, i32::MAX),
        layers: None,
        resolution: None,
        source: None,
        board: None,
    };
    let (dx, dy) = paste_offset(&clip, DocId(1), Rect::new(i32::MIN, i32::MIN, i32::MIN + 4, i32::MIN + 4), &json!({}), false);
    assert_eq!((dx, dy), (i32::MIN, i32::MIN), "an unrepresentable shift saturates instead of wrapping");
}

#[test]
fn paste_with_malformed_center_does_not_panic() {
    // A short/empty `center` array must not panic (Rule 9) — it falls back to the canvas centre.
    let mut s = session();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    for center in [json!([5]), json!([]), json!("nope"), json!([1, 2, 3])] {
        // Fresh clipboard each time is unnecessary; copy persists. Must return Ok, never panic.
        assert!(s.execute("edit.paste", json!({ "center": center })).is_ok(), "center={center}");
    }
}

#[test]
fn copy_paste_between_documents() {
    // Copy in one tab, paste into another: the clipboard is shared across documents.
    let mut s = session(); // doc A (100x100): red rect at (10,10)-(50,30)
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 40, "height": 20})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    // Open a second document (a new tab), which becomes active.
    s.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    assert_eq!(s.active_index().unwrap(), 1, "the new document is the active tab");
    let before = s.active().unwrap().doc.layers.len();
    s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(s.active_index().unwrap(), 1, "paste stays in the second tab");
    let d = &s.active().unwrap().doc;
    assert_eq!(d.layers.len(), before + 1, "pasted layer added to the second document");
    let pasted = d.layers.last().unwrap().surface().unwrap();
    let cb = pasted.content_bounds();
    let (cx, cy) = (cb.x0 + cb.width() as i32 / 2, cb.y0 + cb.height() as i32 / 2);
    let mut px = [[0.0f32; 4]; 1];
    pasted.read_rgba_into(Rect::new(cx, cy, cx + 1, cy + 1), &mut px);
    assert!(px[0][0] > 0.9 && px[0][1] < 0.1 && px[0][2] < 0.1, "pasted content is red: {:?}", px[0]);
}

/// The luminosity of `src`'s pixel at (`x`, `y`): what a paste into a mask writes there.
fn luminosity(s: &Session, src: LayerId, x: i32, y: i32) -> f32 {
    let p = s.active().unwrap().doc.layer(src).unwrap().surface().unwrap().rgba(x, y);
    photocraft_color::convert::rgb_to_gray([p[0], p[1], p[2]])
}

fn mask_at(s: &Session, id: LayerId, x: i32, y: i32) -> f32 {
    s.active().unwrap().doc.layer(id).unwrap().mask.as_ref().unwrap().value(x, y)
}

#[test]
fn mask_copy_needs_a_mask_and_fails_gracefully() {
    let mut s = crate::session();
    assert!(s.execute("edit.copy", json!({"target": "mask"})).is_err(), "no document");
    s.execute("file.new", json!({"width": 20, "height": 20})).unwrap();
    assert!(s.execute("edit.copy", json!({"target": "mask"})).is_err(), "the layer has no mask");
    assert!(s.clipboard.is_none(), "a refused copy leaves the clipboard alone");
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    assert!(s.execute("edit.copy", json!({"target": "mask"})).is_ok());
    // An adjustment layer has no pixels of its own: Copy takes the layer whole (#2344), and
    // its mask while that is targeted (#2928).
    s.execute("file.new", json!({"width": 20, "height": 20})).unwrap();
    let a = s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": a})).unwrap();
    assert!(s.is_enabled("edit.copy"), "the layer itself can be copied");
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    assert!(s.is_enabled_with("edit.copy", &json!({"target": "mask"})), "the mask can be copied");
}

#[test]
fn paste_between_different_color_modes() {
    // Copy from an RGB document, paste into a Grayscale one: the clipboard converts to the
    // target document's format (a realistic between-tabs case that must not panic).
    let mut s = session(); // RGB, red rect
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 40, "height": 20})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.new", json!({"width": 120, "height": 120, "mode": "gray"})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!(d.mode, photocraft_doc::ColorMode::Grayscale);
    let pasted = d.layers.last().unwrap().surface().unwrap();
    assert_eq!(pasted.format().mode, photocraft_color::ColorMode::Grayscale, "pasted layer is grayscale");
    assert!(!pasted.content_bounds().is_empty(), "pasted content exists");
}

#[test]
fn transform_scale_grows_content() {
    let mut s = session(); // red rect (10,10)-(50,30): 40x20
    s.execute("edit.transform", json!({"matrix": [2, 0, 0, 2, 0, 0]})).unwrap();
    let d = &s.active().unwrap().doc;
    let cb = d.layers.last().unwrap().surface().unwrap().content_bounds();
    // Scaled ~2x about the origin (≈ 80x40 at ≈ (20,20)); allow ~1px bilinear edge bleed.
    assert!((cb.x0 - 20).abs() <= 2 && (cb.y0 - 20).abs() <= 2, "origin ~ (20,20): {cb:?}");
    assert!((cb.width() as i32 - 80).abs() <= 3 && (cb.height() as i32 - 40).abs() <= 3, "size ~ 80x40: {cb:?}");
}

#[test]
fn cut_and_clear_on_the_background_fill_with_the_background_colour() {
    // The Background keeps its transparency lock: cutting fills with the background colour.
    let fresh = || {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 40, "height": 30})).unwrap();
        s.tools.background = [1.0, 0.0, 0.0, 1.0];
        s.execute("select.rect", json!({"x": 5, "y": 5, "width": 10, "height": 10})).unwrap();
        s
    };
    let px = |s: &Session, i: usize, x: i32, y: i32| s.active().unwrap().doc.layers[i].surface().unwrap().pixel(x, y);
    for cmd in ["edit.cut", "edit.clear", "layer.new.layerViaCut"] {
        let mut s = fresh();
        s.execute(cmd, json!({})).unwrap();
        let d = &s.active().unwrap().doc;
        assert!(d.is_background(d.layers[0].id), "{cmd}: still the Background");
        assert_eq!(px(&s, 0, 8, 8), vec![1.0, 0.0, 0.0, 1.0], "{cmd}: cut area is the background colour");
        assert_eq!(px(&s, 0, 30, 20), vec![1.0, 1.0, 1.0, 1.0], "{cmd}: outside untouched");
    }
    // Layer via Cut still lifts the original pixels onto the new layer.
    let mut s = fresh();
    s.execute("layer.new.layerViaCut", json!({})).unwrap();
    assert_eq!(px(&s, 1, 8, 8), vec![1.0, 1.0, 1.0, 1.0]);
    // Once it's a normal layer, cutting makes transparency again.
    let mut s = fresh();
    s.execute("layer.new.layerFromBackground", json!({})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(px(&s, 0, 8, 8)[3], 0.0);
}

#[test]
fn layer_via_copy_of_a_background_keeps_colour_and_partial_selection() {
    // #668: lift reads only the selected area now; the result must be what converting the
    // whole layer gave: the colour, with the selection's coverage as alpha.
    for depth in [8, 16, 32] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 40, "height": 30, "depth": depth, "background": "#336699"})).unwrap();
        s.edit("partial selection", |doc, _| {
            let mut m = photocraft_raster::Surface::new(PixelFormat::GRAY8);
            m.fill_rect(Rect::new(5, 5, 15, 15), &[1.0]);
            m.fill_rect(Rect::new(15, 5, 20, 15), &[0.5]);
            doc.selection = Some(m);
            Ok(())
        })
        .unwrap();
        let id = s.execute("layer.new.layerViaCopy", json!({})).unwrap()["layer"].as_u64().unwrap();
        let d = s.active().unwrap();
        let surf = d.doc.layer(LayerId(id)).unwrap().surface().unwrap();
        assert!(surf.format().alpha, "@{depth}");
        let full = surf.read_region(Rect::new(6, 6, 7, 7));
        let half = surf.read_region(Rect::new(16, 6, 17, 7));
        for (got, want) in full.iter().zip([0.2, 0.4, 0.6, 1.0]) {
            assert!((got - want).abs() < 0.01, "@{depth}: {full:?}");
        }
        assert!((half[3] - 0.5).abs() < 0.01 && (half[0] - 0.2).abs() < 0.01, "@{depth}: {half:?}");
        assert_eq!(surf.content_bounds(), Rect::new(5, 5, 20, 15), "@{depth}");
    }
}

#[test]
fn cut_clears_and_layer_via_copy_cut() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 10, "height": 20})).unwrap();
    s.execute("edit.cut", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(20, 10, 50, 30));
    let mut s = session();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 10, "height": 20})).unwrap();
    s.execute("layer.new.layerViaCut", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(10, 10, 20, 30));
    let d = &s.active().unwrap().doc;
    assert_eq!(d.layers[1].surface().unwrap().content_bounds(), Rect::new(20, 10, 50, 30));
    // Without a selection ⌘J duplicates the layer.
    let mut s = session();
    s.execute("layer.new.layerViaCopy", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!(d.layers.len(), 3);
    assert!(d.layers[2].name.ends_with("copy"));
}

/// #1096: Layer via Copy and Cut deselect, as Photoshop does, so a following Free Transform
/// moves the whole new layer; one undo brings back both the selection and the old layers.
#[test]
fn layer_via_copy_and_cut_deselect_in_one_step() {
    for cmd in ["layer.new.layerViaCopy", "layer.new.layerViaCut"] {
        let mut s = session();
        s.execute("select.rect", json!({"x": 10, "y": 10, "width": 10, "height": 20})).unwrap();
        let (layers, steps) = (s.active().unwrap().doc.layers.len(), s.active().unwrap().history.past_len());
        s.execute(cmd, json!({})).unwrap();
        let st = s.active().unwrap();
        assert!(st.doc.selection.is_none(), "{cmd}: deselected");
        assert_eq!((st.doc.layers.len(), st.history.past_len()), (layers + 1, steps + 1), "{cmd}");
        assert!(s.undo());
        let st = s.active().unwrap();
        assert_eq!(st.doc.layers.len(), layers, "{cmd}: undo removes the layer");
        assert!(st.doc.selection.is_some(), "{cmd}: and restores the selection");
    }
}

/// #2777: with several layers selected and no pixel selection, Layer via Copy (Cmd+J) copies
/// every selected layer in one step, the copies stacked above the topmost selected original in
/// the originals' order (#11915), and the copies selected. With a pixel selection it still copies
/// the active layer's selected pixels only.
#[test]
fn layer_via_copy_duplicates_every_selected_layer() {
    let mut s = session();
    let a = s.active().unwrap().active_layer.unwrap();
    let b = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": b.0, "mode": "toggle"})).unwrap();
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.new.layerViaCopy", json!({})).unwrap();
    let st = s.active().unwrap();
    let ids: Vec<LayerId> = st.doc.layers.iter().map(|l| l.id).collect();
    assert_eq!(ids.len(), 5, "background, a, b, a copy, b copy");
    assert_eq!((ids[1], ids[2]), (a, b), "the originals keep their order");
    assert_eq!(st.selected_layers(), vec![ids[3], ids[4]], "the copies become the selection, in document order");
    let surface = |id: LayerId| st.doc.layer(id).unwrap().surface().unwrap();
    assert_eq!(surface(ids[3]), surface(a), "the first copy came from a");
    assert_eq!(surface(ids[4]), surface(b), "the second copy came from b");
    assert_eq!(st.history.past_len(), steps + 1, "one undo step");
    assert!(s.undo());
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    s.execute("layer.select", json!({"layer": a.0, "mode": "toggle"})).unwrap();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 10, "height": 10})).unwrap();
    s.execute("layer.new.layerViaCopy", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.len(), 4, "a pixel selection copies one layer's pixels");
}

fn active_content(s: &Session) -> LayerContent {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().content.clone()
}

/// #541, #2428: with no selection, Copy takes a smart object whole and Paste makes a smart
/// object again, with contents of its own; with a selection, the selected pixels paste as
/// pixels. Cut edits pixels, so it's refused; Layer via Copy and Duplicate Layer copy the layer.
#[test]
fn copy_a_smart_object_layer() {
    let mut s = session();
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let LayerContent::Smart(original) = active_content(&s) else { panic!("smart object") };
    assert!(s.is_enabled("edit.copy"));
    assert_eq!(s.execute("edit.copy", json!({})).unwrap()["bounds"], json!([10, 10, 40, 20]), "no selection: the whole layer");
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    let LayerContent::Smart(pasted) = active_content(&s) else { panic!("the paste is a smart object (#2428)") };
    assert_eq!(pasted.source, original.source, "the same contents");
    assert_ne!(pasted.contents_id, original.contents_id, "but not linked to the copied one");
    assert_eq!(active_bounds(&s), Rect::new(10, 10, 50, 30));
    s.execute("edit.paste", json!({"center": [70, 70]})).unwrap();
    assert!(matches!(active_content(&s), LayerContent::Smart(_)));
    assert_eq!(active_bounds(&s), Rect::new(50, 60, 90, 80), "placed as pasted pixels are");
    s.undo();
    s.undo();
    assert!(matches!(active_content(&s), LayerContent::Smart(_)));
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 20, "height": 20})).unwrap();
    assert_eq!(s.execute("edit.copy", json!({})).unwrap()["bounds"], json!([10, 10, 10, 10]), "only the selected part");
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    assert!(matches!(active_content(&s), LayerContent::Raster(_)), "a selection copies pixels");
    assert_eq!(active_bounds(&s), Rect::new(10, 10, 20, 20));
    s.undo();
    let cut = s.execute("edit.cut", json!({})).unwrap_err().to_string();
    assert!(cut.contains("not directly editable"), "{cut}");
    assert!(matches!(active_content(&s), LayerContent::Smart(_)));
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.new.layerViaCopy", json!({})).unwrap();
    assert!(matches!(active_content(&s), LayerContent::Smart(_)), "⌘J without a selection duplicates the smart object");
    s.execute("layer.duplicate", json!({})).unwrap();
    assert!(matches!(active_content(&s), LayerContent::Smart(_)));
    assert_eq!(s.active().unwrap().doc.layers.len(), 4);
}

/// #2478: with several layers selected and no pixel selection, Copy takes every one of them
/// and Paste recreates them all, in order, as one undo step; with a pixel selection Copy still
/// takes the active layer's selected pixels only.
#[test]
fn copy_and_paste_several_selected_layers() {
    let mut s = session();
    let a = s.active().unwrap().active_layer.unwrap();
    let b = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("paint", |doc, _| {
        doc.layer_mut(b).unwrap().surface_mut().unwrap().fill_rect(Rect::new(60, 60, 80, 90), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": b.0, "mode": "toggle"})).unwrap();
    assert!(s.is_enabled("edit.copy"));
    assert_eq!(s.execute("edit.copy", json!({})).unwrap()["bounds"], json!([10, 10, 70, 80]), "both layers' pixels");
    let before = s.active().unwrap().doc.layers.len();
    let steps = s.active().unwrap().history.past_len();
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.doc.layers.len(), before + 2, "every selected layer is pasted");
    assert_eq!(st.history.past_len(), steps + 1, "one undo step");
    let n = st.doc.layers.len();
    let (pa, pb) = (st.doc.layers[n - 2].surface().unwrap(), st.doc.layers[n - 1].surface().unwrap());
    assert_eq!(pa.content_bounds(), Rect::new(10, 10, 50, 30), "the lower layer first");
    assert_eq!(pb.content_bounds(), Rect::new(60, 60, 80, 90));
    assert!(s.undo());
    assert_eq!(s.active().unwrap().doc.layers.len(), before);

    // A pixel selection takes the active layer's selected pixels, as a single layer.
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 30, "height": 30})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.len(), before + 1);
}

#[test]
fn paste_selects_the_copied_layer_and_group_roots() {
    let mut s = session();
    let layer = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.new.layer", json!({"name": "Spacer"})).unwrap();
    let child = LayerId(s.execute("layer.new.layer", json!({"name": "Folder child"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.groupLayers", json!({})).unwrap();
    let group = s.active().unwrap().active_layer.unwrap();

    s.execute("layer.select", json!({"layer": layer.0, "mode": "toggle"})).unwrap();
    let state = s.active().unwrap();
    assert_eq!(state.selected_layers(), &[layer, group]);
    let original_target = state.layer_target();
    let original_roots: Vec<_> = state.doc.layers.iter().map(|root| root.id).collect();
    let paste_at = original_roots.iter().position(|&id| id == layer).unwrap() + 1;
    let steps = state.history.past_len();

    s.execute("edit.copy", json!({})).unwrap();
    let response = s.execute("edit.paste", json!({})).unwrap();
    let pasted_group = LayerId(response["layer"].as_u64().unwrap());
    let state = s.active().unwrap();
    let roots: Vec<_> = state.doc.layers.iter().map(|root| root.id).collect();
    assert_eq!(roots.len(), original_roots.len() + 2);
    let pasted_layer = roots[paste_at];
    assert!(!original_roots.contains(&pasted_layer) && !original_roots.contains(&pasted_group));
    let mut expected = original_roots.clone();
    drop(expected.splice(paste_at..paste_at, [pasted_layer, pasted_group]));
    assert_eq!(roots, expected, "pasted roots stack together above the original active layer");
    let copied = state.doc.layer(pasted_group).unwrap().children().unwrap();
    assert_eq!(copied.len(), 1);
    assert_ne!(copied[0].id, child);
    assert_eq!(state.active_layer, Some(pasted_group));
    assert_eq!(state.selected_layers(), &[pasted_layer, pasted_group]);
    assert_eq!(state.history.past_len(), steps + 1);

    assert!(s.undo());
    let state = s.active().unwrap();
    assert_eq!(state.layer_target(), original_target);
    assert_eq!(state.doc.layers.iter().map(|root| root.id).collect::<Vec<_>>(), original_roots);
    assert!(s.redo());
    let state = s.active().unwrap();
    assert_eq!(state.active_layer, Some(pasted_group));
    assert_eq!(state.selected_layers(), &[pasted_layer, pasted_group]);

    s.execute("layer.select", json!({"layer": layer.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    let single = LayerId(s.execute("edit.paste", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(s.active().unwrap().selected_layers(), &[single]);
}

/// #2478, #3588: several layers copied in one document paste into another, in that document's
/// bit depth and with their own pixels, in order, as one undo step.
#[test]
fn paste_several_layers_into_another_document() {
    for depth in [16, 32] {
        let mut s = session();
        let a = s.active().unwrap().active_layer.unwrap();
        let b = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.edit("paint", |doc, _| {
            doc.layer_mut(b).unwrap().surface_mut().unwrap().fill_rect(Rect::new(60, 60, 80, 90), &[0.0, 0.0, 1.0, 1.0]);
            Ok(())
        })
        .unwrap();
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        s.execute("layer.select", json!({"layer": b.0, "mode": "toggle"})).unwrap();
        s.execute("edit.copy", json!({})).unwrap();

        s.execute("file.new", json!({"width": 120, "height": 120, "depth": depth})).unwrap();
        assert_eq!(s.active_index().unwrap(), 1, "the new document is the active tab");
        let (before, steps) = (s.active().unwrap().doc.layers.len(), s.active().unwrap().history.past_len());
        s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
        let st = s.active().unwrap();
        assert_eq!(st.doc.layers.len(), before + 2, "{depth}-bit: both layers arrive");
        assert_eq!(st.history.past_len(), steps + 1, "{depth}-bit: one undo step");
        let n = st.doc.layers.len();
        let (pa, pb) = (st.doc.layers[n - 2].surface().unwrap(), st.doc.layers[n - 1].surface().unwrap());
        assert_eq!(pa.format().sample, st.doc.depth, "{depth}-bit: converted to the target depth");
        assert_eq!(pb.format().sample, st.doc.depth, "{depth}-bit: converted to the target depth");
        assert_eq!(pa.content_bounds(), Rect::new(10, 10, 50, 30), "{depth}-bit: the lower layer first");
        assert_eq!(pb.content_bounds(), Rect::new(60, 60, 80, 90));
        let (mut red, mut blue) = ([[0.0f32; 4]; 1], [[0.0f32; 4]; 1]);
        pa.read_rgba_into(Rect::new(20, 20, 21, 21), &mut red);
        pb.read_rgba_into(Rect::new(70, 70, 71, 71), &mut blue);
        assert!(red[0][0] > 0.9 && red[0][1] < 0.1 && red[0][2] < 0.1, "{depth}-bit: red kept: {:?}", red[0]);
        assert!(blue[0][2] > 0.9 && blue[0][0] < 0.1 && blue[0][1] < 0.1, "{depth}-bit: blue kept: {:?}", blue[0]);
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.layers.len(), before, "{depth}-bit: undo removes both");
        assert_eq!(s.documents().len(), 2, "the source document is untouched");
    }
}

/// #9736: a clipped layer copied without its base pastes released, as Photoshop's Copy/Paste does,
/// so it can't clip to an unrelated layer it lands on. Copied with its base, it stays clipped to it.
#[test]
fn a_clipped_layer_copied_without_its_base_pastes_released() {
    let mut s = session();
    let base = s.active().unwrap().active_layer.unwrap();
    let mid = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.execute("type.create", json!({"text": "H", "size": 30, "x": 20, "y": 60})).unwrap();
    let text = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.setProps", json!({"layer": text.0, "clipped": true})).unwrap();
    s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let pasted = |s: &mut Session, ids: &[LayerId]| {
        s.set_active(0);
        s.execute("layer.select", json!({"layer": ids[0].0})).unwrap();
        for id in &ids[1..] {
            s.execute("layer.select", json!({"layer": id.0, "mode": "toggle"})).unwrap();
        }
        s.execute("edit.copy", json!({})).unwrap();
        s.set_active(1);
        s.execute("edit.paste", json!({})).unwrap();
        let st = s.active().unwrap();
        let top = &st.doc.layers[st.doc.layers.len() - ids.len()..];
        let clipped: Vec<bool> = top.iter().map(|l| l.clipped).collect();
        assert!(s.undo());
        clipped
    };
    assert_eq!(pasted(&mut s, &[text]), [false], "alone: released, not clipped to the destination layer");
    assert_eq!(pasted(&mut s, &[mid, text]), [false, true], "with its base: still clipped to it");
    assert_eq!(pasted(&mut s, &[base, text]), [false, false], "its base left behind: not clipped to another copied layer");
    s.set_active(0);
    assert!(s.active().unwrap().doc.layer(text).unwrap().clipped, "the source is untouched");
}

/// #9736: a clipped layer's base is the nearest unclipped layer below it, not the next one, and a
/// clipped group is released like a layer.
#[test]
fn a_clipped_layer_keeps_its_clip_with_its_base_however_far_below() {
    let mut s = session();
    let base = s.active().unwrap().active_layer.unwrap();
    let add = |s: &mut Session| {
        let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.edit("paint", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(20, 20, 40, 40), &[0.0, 0.0, 1.0, 1.0]);
            Ok(())
        })
        .unwrap();
        s.execute("layer.setProps", json!({"layer": id.0, "clipped": true})).unwrap();
        id
    };
    let (c1, c2, inner) = (add(&mut s), add(&mut s), add(&mut s));
    s.execute("layer.groupLayers", json!({})).unwrap();
    let group = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.setProps", json!({"layer": group.0, "clipped": true})).unwrap();
    assert_eq!(crate::clip_group::base_of(&s.active().unwrap().doc, group), Some(base));
    let inner_clipped = s.active().unwrap().doc.layer(inner).unwrap().clipped;
    s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let pasted = |s: &mut Session, ids: &[LayerId]| {
        s.set_active(0);
        s.execute("layer.select", json!({"layer": ids[0].0})).unwrap();
        for id in &ids[1..] {
            s.execute("layer.select", json!({"layer": id.0, "mode": "toggle"})).unwrap();
        }
        s.execute("edit.copy", json!({})).unwrap();
        s.set_active(1);
        s.execute("edit.paste", json!({})).unwrap();
        let st = s.active().unwrap();
        let top = &st.doc.layers[st.doc.layers.len() - ids.len()..];
        let clipped: Vec<bool> = top.iter().map(|l| l.clipped).collect();
        let inner_clipped = top.iter().find_map(|l| match &l.content {
            LayerContent::Group(g) => g.children.first().map(|c| c.clipped),
            _ => None,
        });
        assert!(s.undo());
        (clipped, inner_clipped)
    };
    assert_eq!(pasted(&mut s, &[base, c2]).0, [false, true], "c1 between them left behind: c2 still clips to the base");
    assert_eq!(pasted(&mut s, &[c1, c2]).0, [false, false], "two clipped layers without their base");
    assert_eq!(pasted(&mut s, &[group]), (vec![false], Some(inner_clipped)), "the group is released, its contents untouched");
    assert_eq!(pasted(&mut s, &[base, group]).0, [false, true], "the group with its base");
    s.set_active(0);
    let doc = &s.active().unwrap().doc;
    assert!([c1, c2, group].iter().all(|id| doc.layer(*id).unwrap().clipped), "the source is untouched");
    assert_eq!(doc.layer(inner).unwrap().clipped, inner_clipped);
}

/// #2478: the Background in a multi-layer copy pastes as an ordinary, unlocked layer.
#[test]
fn copying_the_background_with_another_layer_pastes_an_ordinary_layer() {
    let mut s = session();
    let a = s.active().unwrap().active_layer.unwrap();
    let bg = s.active().unwrap().doc.layers[0].id;
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": bg.0, "mode": "toggle"})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.doc.layers.len(), 4);
    let pasted = &st.doc.layers[st.doc.layers.len() - 2];
    assert!(!st.doc.is_background(pasted.id));
    assert_eq!(pasted.locks, Default::default());
    assert!(st.doc.is_background(st.doc.layers[0].id), "the real Background is untouched");
}

/// #2428: a smart object copied in one document pastes into another as a smart object, in
/// that document's bit depth.
#[test]
fn paste_a_smart_object_into_another_document() {
    let mut s = session();
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.new", json!({"width": 60, "height": 40, "depth": 16})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let LayerContent::Smart(sm) = active_content(&s) else { panic!("the paste is a smart object") };
    assert_eq!(sm.cache.map(|c| c.format().sample), Some(s.active().unwrap().doc.depth), "converted to 16 bits");
    assert_eq!(active_bounds(&s), Rect::new(10, 10, 50, 30), "on the canvas: in place");
}

/// #3584: a PSD-embedded linked smart object (its bytes in the document's `lnk2` block, its
/// source a uuid) can still be opened after Copy + Paste into another document.
#[test]
fn paste_keeps_a_psd_embedded_smart_object_openable() {
    use std::sync::Arc;
    let mut s = session();
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let outer = s.active().unwrap().active_layer.unwrap();
    s.edit("embedded linked source", |doc, _| {
        let LayerContent::Smart(sm) = &mut doc.layer_mut(outer).ok_or(EngineError::NoDocument)?.content else {
            return Err(EngineError::Other("not a smart object".into()));
        };
        sm.source = photocraft_doc::SmartSource::Linked { path: "uuid-1".into() };
        let linked = photocraft_io::linked::LinkedFile { uuid: "uuid-1".into(), file_name: "in.png".into(), bytes: vec![1, 2, 3, 4] };
        doc.metadata.psd_global_blocks.push((*b"8BIM", *b"lnk2", Arc::new(photocraft_io::linked::encode_linked_file(&linked))));
        Ok(())
    })
    .unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.new", json!({"width": 40, "height": 30})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let LayerContent::Smart(sm) = active_content(&s) else { panic!("the paste is a smart object") };
    assert!(
        crate::smart_cmds::source_bytes(&s.active().unwrap().doc.metadata, &sm.source).is_some(),
        "the pasted PSD-embedded linked source must resolve (#3584)"
    );
}

/// Type and shape layers copy their rendered pixels too; groups and adjustments have none.
#[test]
fn copy_reads_any_layer_that_shows_pixels() {
    let mut s = session();
    s.execute("type.create", json!({"text": "Hi", "size": 30, "x": 20, "y": 60})).unwrap();
    assert!(!s.is_enabled("edit.cut"));
    assert!(s.execute("edit.copy", json!({})).is_ok());
    s.execute("layer.groupLayers", json!({})).unwrap();
    assert!(s.is_enabled("edit.copy"), "no selection: the group is copied whole (#2670)");
    s.execute("select.all", json!({})).unwrap();
    assert!(!s.is_enabled("edit.copy"));
}

/// #2670: with no selection, Copy takes a type layer, a shape layer or a group whole and
/// Paste recreates it, into another document too (with fresh ids, in its bit depth); with a
/// selection, Copy takes pixels.
#[test]
fn copy_paste_keeps_type_shape_and_group_layers() {
    let mut s = session();
    s.execute("type.create", json!({"text": "Hi", "size": 30, "x": 20, "y": 60})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    let LayerContent::Text(t) = active_content(&s) else { panic!("the paste is a type layer") };
    assert_eq!(t.text, "Hi");
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 100})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    assert!(matches!(active_content(&s), LayerContent::Raster(_)), "a selection copies pixels");
    s.execute("shape.create", json!({"kind": "rect", "rect": [10, 10, 40, 20], "fill": "#ff0000"})).unwrap();
    s.execute("layer.groupLayers", json!({})).unwrap();
    let LayerContent::Group(src) = active_content(&s) else { panic!("a group") };
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("file.new", json!({"width": 60, "height": 40, "depth": 16})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let LayerContent::Group(g) = active_content(&s) else { panic!("the paste is a group") };
    let [shape] = g.children.as_slice() else { panic!("one child") };
    assert!(matches!(shape.content, LayerContent::Shape(_)), "the shape stays a shape");
    assert_ne!(shape.id, src.children[0].id, "fresh ids");
    assert_eq!(shape.surface().map(|c| c.format().sample), Some(s.active().unwrap().doc.depth), "converted to 16 bits");
}

#[test]
fn cross_document_group_paste_renders_shapes_on_destination_canvas() {
    for (copy_to_document, depth) in [(false, 8), (true, 16)] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width":100,"height":100})).unwrap();
        let mut ids = Vec::new();
        for x in [10, 50] {
            s.execute("shape.create", json!({"kind":"rect","rect":[x,20,20,30],"fill":"#ff0000"})).unwrap();
            s.execute("layer.layerStyle.dropShadow", json!({"size":4,"distance":3})).unwrap();
            ids.push(s.active().unwrap().active_layer.unwrap());
        }
        *s.active_mut().unwrap().selection_mut() = ids;
        s.execute("layer.groupLayers", json!({})).unwrap();
        s.execute("edit.copy", json!({})).unwrap();
        s.execute("file.new", json!({"width":800,"height":600,"depth":depth})).unwrap();
        if copy_to_document {
            s.execute("layer.copyToDocument", json!({"source":0,"document":1,"center":true})).unwrap();
        } else {
            s.execute("edit.paste", json!({"center":[400,300]})).unwrap();
        }
        let st = s.active().unwrap();
        let group = st.doc.layer(st.active_layer.unwrap()).unwrap();
        assert!(!crate::transform_cmds::transform_bounds(&st.doc, group).is_empty());
        assert_eq!(group.children().unwrap().len(), 2);
        for child in group.children().unwrap() {
            let LayerContent::Shape(shape) = &child.content else { panic!("shape") };
            let cache = shape.cache.as_ref().unwrap();
            assert_eq!(cache.format().sample, st.doc.depth);
            assert!(!cache.content_bounds().is_empty(), "destination cache must not be clipped to source canvas");
            assert!(cache.content_bounds().x0 > 100);
            let fresh = photocraft_vector::render_shape(shape, st.doc.pixel_format(), st.doc.bounds());
            assert_eq!(cache, &fresh);
        }
        let before = st.doc.clone();
        s.execute("layer.translate", json!({"dx":10,"dy":10})).unwrap();
        assert_ne!(s.active().unwrap().doc, before);
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc, before);
    }
}

#[test]
fn paste_repairs_uncached_shapes_before_transform_and_effect_rendering() {
    let mut s = session();
    s.execute("shape.create", json!({"kind":"rect","rect":[10,10,40,20],"fill":"#ff0000"})).unwrap();
    s.execute("layer.layerStyle.dropShadow", json!({"size":4,"distance":3})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    let layers = s.clipboard.as_mut().unwrap().layers.as_mut().unwrap();
    let LayerContent::Shape(sh) = &mut layers.layers[0].content else { panic!("shape") };
    sh.cache = None;
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    let st = s.active().unwrap();
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    let LayerContent::Shape(sh) = &layer.content else { panic!("shape") };
    assert!(sh.cache.is_some());
    assert!(!crate::transform_cmds::transform_bounds(&st.doc, layer).is_empty());
    let expected = photocraft_vector::render_shape(sh, st.doc.pixel_format(), st.doc.bounds());
    assert_eq!(sh.cache.as_ref().unwrap(), &expected);
    let rendered = photocraft_compose::render_layer_in(&st.doc, layer, st.doc.bounds());
    let mut fresh_doc = (*st.doc).clone();
    let snapshot = fresh_doc.clone();
    if let LayerContent::Shape(shape) = &mut fresh_doc.layer_mut(layer.id).unwrap().content {
        crate::vector_cmds::refresh_shape(&snapshot, shape);
    }
    let fresh = photocraft_compose::render_layer_in(&fresh_doc, fresh_doc.layer(layer.id).unwrap(), fresh_doc.bounds());
    assert_eq!(rendered.px, fresh.px, "pasted effects match a freshly rebuilt shape");
    assert!(s.undo());
    assert!(s.redo());
    let st = s.active().unwrap();
    assert!(st.doc.layer(st.active_layer.unwrap()).unwrap().surface().is_some());
}

/// #2344: fill and adjustment layers have no pixels of their own, so with no selection Copy
/// takes them whole and Paste recreates them, in the same or another document, in one step.
#[test]
fn copy_paste_keeps_fill_and_adjustment_layers() {
    for (depth, other) in [(8, 16), (16, 32), (32, 8)] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 60, "height": 40, "depth": depth})).unwrap();
        s.execute("layer.newFillLayer.gradient", json!({"from": "#000000", "to": "#ffffff", "angle": 0})).unwrap();
        let LayerContent::Fill(fill) = active_content(&s) else { panic!("a fill layer") };
        let src = s.active().unwrap().active_layer.unwrap();
        assert!(s.is_enabled("edit.copy"), "{depth}-bit: a fill layer can be copied");
        assert_eq!(s.execute("edit.copy", json!({})).unwrap()["bounds"], json!([0, 0, 60, 40]), "{depth}-bit: what it shows");
        let clip = s.clipboard.as_ref().cloned().unwrap();
        assert!(clip.surface.rgba(59, 20)[0] > clip.surface.rgba(0, 20)[0], "{depth}-bit: the clip holds the gradient's pixels");
        let steps = s.active().unwrap().history.past_len();
        s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{depth}-bit: one history step");
        assert_eq!(active_content(&s), LayerContent::Fill(fill.clone()), "{depth}-bit: the paste is the same fill layer");
        assert_ne!(s.active().unwrap().active_layer, Some(src), "{depth}-bit: a new layer");
        s.undo();
        assert_eq!(s.active().unwrap().active_layer, Some(src), "{depth}-bit: undo removes the paste");
        s.redo();
        assert!(matches!(active_content(&s), LayerContent::Fill(_)), "{depth}-bit: redo brings it back");

        s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
        let LayerContent::Adjustment(levels) = active_content(&s) else { panic!("an adjustment layer") };
        assert_eq!(s.execute("edit.copy", json!({})).unwrap()["bounds"], json!([0, 0, 60, 40]), "{depth}-bit: it applies to the canvas");
        s.execute("file.new", json!({"width": 30, "height": 30, "depth": other})).unwrap();
        s.execute("edit.paste", json!({})).unwrap();
        assert_eq!(active_content(&s), LayerContent::Adjustment(levels), "{depth}-bit: the same Levels layer in the {other}-bit document");
        assert_eq!(s.active().unwrap().doc.layers.len(), 2, "{depth}-bit: pasted above the Background");
    }
}

/// #2344: several adjustment layers, which show nothing alone, still copy and paste together.
#[test]
fn several_adjustment_layers_copy_together() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40})).unwrap();
    let a = s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": a})).unwrap();
    s.execute("layer.select", json!({"layer": b, "mode": "toggle"})).unwrap();
    assert_eq!(s.execute("edit.copy", json!({})).unwrap()["bounds"], json!([0, 0, 40, 40]));
    s.execute("edit.pasteSpecial.pasteInPlace", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!(d.layers.len(), 5, "both are pasted");
    assert!(d.layers[3..].iter().all(|l| matches!(l.content, LayerContent::Adjustment(_))));
}

#[test]
fn merge_visible_keeps_hidden_layers() {
    let mut s = session();
    s.execute("layer.new.layer", json!({})).unwrap();
    let hidden = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.setProps", json!({"layer": hidden.0, "visible": false})).unwrap();
    let state = |s: &Session| {
        let active = s.active().unwrap();
        (active.doc.clone(), active.active_layer, active.revision, active.history.past_len())
    };
    let before = state(&s);
    let error = s.execute("layer.mergeVisible", json!({"duplicate": true})).unwrap_err().to_string();
    assert!(error.contains("unknown parameter `duplicate`"), "{error}");
    assert_eq!(state(&s), before, "a rejected merge leaves the stack and History intact");
    s.execute("layer.mergeVisible", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!(d.layers.len(), 2);
    assert_eq!(d.layers[0].name, "Background");
    assert_eq!(d.layers[1].id, hidden);
    assert_eq!(d.layers[0].surface().unwrap().pixel(20, 20)[..3], [1.0, 0.0, 0.0]);
}

#[test]
fn auto_tone_stretches_a_low_contrast_layer() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
    s.edit("grey ramp", |doc, _| {
        let surf = doc.layers[0].surface_mut().unwrap();
        for x in 0..64 {
            let v = 0.3 + 0.4 * x as f32 / 63.0;
            surf.fill_rect(Rect::new(x, 0, x + 1, 64), &[v, v * 0.9, v * 0.8, 1.0]);
        }
        Ok(())
    })
    .unwrap();
    for cmd in ["image.autoTone", "image.autoContrast", "image.autoColor"] {
        s.execute(cmd, json!({})).unwrap();
        let d = &s.active().unwrap().doc;
        let (a, b) = (d.layers[0].surface().unwrap().pixel(0, 0), d.layers[0].surface().unwrap().pixel(63, 0));
        // Auto Contrast keeps colour (shared points): only the extreme channels reach 0 and 1.
        let (lo, hi) = if cmd == "image.autoContrast" { (a[2], b[0]) } else { (a[0], b[0]) };
        assert!(lo < 0.05 && hi > 0.95, "{cmd}: {a:?} {b:?}");
        s.undo();
    }
}

/// #352: ⌥⇧⌘T steps and repeats: each press adds a copy one transform further on, and each
/// is one undo step.
#[test]
fn transform_again_on_a_copy_steps_and_repeats() {
    let mut s = session();
    assert!(s.execute("edit.transform.againCopy", json!({})).is_err(), "nothing to repeat yet");
    assert_eq!(s.active().unwrap().doc.layers.len(), 2, "a refusal leaves no copy");
    s.execute("edit.transform", json!({"matrix": [1, 0, 0, 1, 10, 0]})).unwrap();
    let steps = s.active().unwrap().history.past_len();
    for (i, x) in [30, 40].into_iter().enumerate() {
        s.execute("edit.transform.againCopy", json!({})).unwrap();
        let d = &s.active().unwrap().doc;
        assert_eq!(d.layers.len(), 3 + i);
        assert_eq!(active_bounds(&s), Rect::new(x, 10, x + 40, 30), "the copy moved one step further");
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1 + i, "one history step per press");
    }
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Transform Again"));
    // The original and the first copy stay where they were.
    let d = &s.active().unwrap().doc;
    let b = |i: usize| d.layers[i].surface().unwrap().content_bounds();
    assert_eq!((b(1), b(2)), (Rect::new(20, 10, 60, 30), Rect::new(30, 10, 70, 30)));
    // Undo removes the copy and its move together.
    s.undo();
    assert_eq!(s.active().unwrap().doc.layers.len(), 3);
    assert_eq!(active_bounds(&s), Rect::new(30, 10, 70, 30));
    // A copy that can't move (position locked) is taken back.
    let id = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.setProps", json!({"layer": id.0, "locks": {"position": true}})).unwrap();
    let layers = s.active().unwrap().doc.layers.len();
    assert!(s.execute("edit.transform.againCopy", json!({})).unwrap_err().to_string().contains("locked"));
    assert_eq!(s.active().unwrap().doc.layers.len(), layers);
    assert!(!s.active().unwrap().history.can_redo(), "nothing to redo");
}

/// History Options › Allow Non-Linear History: the Duplicate step of a refused Transform
/// Again on a copy moved the later states in front of it; taking it back must restore the
/// document before the command and the History list as it was, not land on a later state.
#[test]
fn a_refused_transform_again_on_a_copy_rolls_back_exactly_in_non_linear_history() {
    let mut s = session();
    s.execute("history.options", json!({"allowNonLinearHistory": true})).unwrap();
    s.execute("edit.transform", json!({"matrix": [1, 0, 0, 1, 10, 0]})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.setProps", json!({"layer": id.0, "locks": {"position": true}})).unwrap();
    s.execute("layer.setProps", json!({"layer": id.0, "opacity": 0.5})).unwrap();
    s.execute("layer.setProps", json!({"layer": id.0, "opacity": 0.25})).unwrap();
    s.undo();
    s.undo();
    let st = s.active().unwrap();
    let (doc, entries) = (st.doc.clone(), st.history.entries());
    let redo: Vec<String> = st.history.redo_labels().map(str::to_string).collect();
    assert_eq!(redo.len(), 2);
    assert!(s.execute("edit.transform.againCopy", json!({})).unwrap_err().to_string().contains("locked"));
    let st = s.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&st.doc, &doc), "the document before the command");
    assert_eq!(st.history.entries(), entries);
    assert_eq!(st.history.redo_labels().map(str::to_string).collect::<Vec<_>>(), redo);
}

#[test]
fn toggle_last_state_and_transform_again() {
    let mut s = session();
    s.execute("edit.transform", json!({"matrix": [1, 0, 0, 1, 10, 0]})).unwrap();
    s.execute("edit.transform.again", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(30, 10, 70, 30));
    s.execute("edit.toggleLastState", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(20, 10, 60, 30));
    s.execute("edit.toggleLastState", json!({})).unwrap();
    assert_eq!(active_bounds(&s), Rect::new(30, 10, 70, 30));
}

#[test]
fn guides_are_undoable() {
    let mut s = session();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 40})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "horizontal", "position": 12.5})).unwrap();
    s.execute("view.moveGuide", json!({"orientation": "vertical", "index": 0, "position": 60})).unwrap();
    let g = &s.active().unwrap().doc.guides;
    assert_eq!((g.vertical.clone(), g.horizontal.clone()), (vec![60.0], vec![12.5]));
    s.execute("view.deleteGuide", json!({"orientation": "horizontal", "index": 0})).unwrap();
    s.undo();
    assert_eq!(s.active().unwrap().doc.guides.horizontal, vec![12.5]);
    s.execute("view.clearGuides", json!({})).unwrap();
    assert!(s.active().unwrap().doc.guides.vertical.is_empty());
    assert!(s.execute("view.moveGuide", json!({"orientation": "vertical", "index": 3, "position": 1})).is_err());
}

/// #5034: Move Guide turns a guide with `toOrientation` (⌥ while dragging it), in one undo
/// step, taking its colour along; a % position is of the new axis.
#[test]
fn move_guide_turns_a_guide() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 100})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "horizontal", "position": 30, "color": "magenta"})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "horizontal", "position": 70})).unwrap();
    s.execute("view.moveGuide", json!({"orientation": "horizontal", "index": 0, "position": "50%", "toOrientation": "vertical"})).unwrap();
    let g = &s.active().unwrap().doc.guides;
    assert_eq!((g.horizontal.clone(), g.vertical.clone()), (vec![70.0], vec![100.0]), "50% of the width");
    assert_eq!(g.color(true, 100.0), Some([255, 0, 255]), "the colour moves with the guide");
    assert_eq!(g.color(false, 30.0), None);
    // The same orientation is a plain move.
    s.execute("view.moveGuide", json!({"orientation": "vertical", "index": 0, "position": 20, "toOrientation": "vertical"})).unwrap();
    assert_eq!(s.active().unwrap().doc.guides.vertical, vec![20.0]);
    s.undo();
    s.undo();
    let g = &s.active().unwrap().doc.guides;
    assert_eq!((g.horizontal.clone(), g.vertical.clone()), (vec![30.0, 70.0], vec![]), "one undo step per move");
    // Bad params are refused and leave the guides alone.
    assert!(s.execute("view.moveGuide", json!({"orientation": "horizontal", "index": 0, "position": 5, "toOrientation": "diagonal"})).is_err());
    assert!(s.execute("view.moveGuide", json!({"orientation": "horizontal", "index": 0, "position": 5, "toOrientation": 1})).is_err());
    assert!(s.execute("view.newGuide", json!({"orientation": "horizontal", "position": 5, "toOrientation": "vertical"})).is_err());
    assert!(s.execute("view.moveGuide", json!({"orientation": "horizontal", "index": 9, "position": 5, "toOrientation": "vertical"})).is_err());
    let g = &s.active().unwrap().doc.guides;
    assert_eq!((g.horizontal.clone(), g.vertical.clone()), (vec![30.0, 70.0], vec![]));
}

/// #2955: the rulers' zero point is set and reset by command, and bad params are refused without
/// touching the document. Neither adds a history step (#19589).
#[test]
fn ruler_origin_is_set_reset_and_refuses_bad_params() {
    let mut s = session();
    assert_eq!(s.active().unwrap().doc.ruler_origin, [0.0, 0.0]);
    assert_eq!(s.execute("view.setRulerOrigin", json!({"x": 40, "y": 12.5})).unwrap(), json!({"x": 40.0, "y": 12.5}));
    assert_eq!(s.active().unwrap().doc.ruler_origin, [40.0, 12.5]);
    s.execute("view.resetRulerOrigin", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.ruler_origin, [0.0, 0.0]);
    s.execute("view.setRulerOrigin", json!({"x": 40, "y": 12.5})).unwrap();
    for bad in [json!({}), json!({"x": 1}), json!({"x": "a", "y": 2}), json!({"x": 1e300, "y": 0}), json!({"x": -2e7, "y": 0}), json!(null), json!([1, 2])] {
        assert!(s.execute("view.setRulerOrigin", bad.clone()).is_err(), "{bad} is refused");
    }
    assert_eq!(s.active().unwrap().doc.ruler_origin, [40.0, 12.5]);
    let mut empty = crate::session();
    assert!(empty.execute("view.setRulerOrigin", json!({"x": 1, "y": 2})).is_err());
    assert!(empty.execute("view.resetRulerOrigin", json!({})).is_err());
}

/// The last guide added in `orientation` for `position`.
fn new_guide(s: &mut Session, orientation: &str, position: Value) -> f64 {
    s.execute("view.newGuide", json!({"orientation": orientation, "position": position})).unwrap();
    let g = &s.active().unwrap().doc.guides;
    *if orientation == "vertical" { &g.vertical } else { &g.horizontal }.last().unwrap()
}

#[test]
fn guide_positions_take_photoshop_units() {
    let mut s = crate::session();
    // 4 × 2 inches at 100 ppi.
    s.execute("file.new", json!({"width": 400, "height": 200, "resolution": 100})).unwrap();
    // Percent follows the guide's own axis: the width for a vertical guide, the height for a horizontal one.
    assert_eq!(new_guide(&mut s, "vertical", json!("50%")), 200.0);
    assert_eq!(new_guide(&mut s, "horizontal", json!("50%")), 100.0);
    for one_inch in ["1in", "1 in", "2.54cm", "25.4 mm", "72pt", "6pc", "100px", "100", "1,0 inch"] {
        assert!((new_guide(&mut s, "vertical", json!(one_inch)) - 100.0).abs() < 1e-3, "{one_inch}");
    }
    // Fractional and negative positions are kept; a plain number is pixels, as before.
    assert_eq!(new_guide(&mut s, "horizontal", json!("12.5px")), 12.5);
    assert_eq!(new_guide(&mut s, "vertical", json!("-10px")), -10.0);
    assert_eq!(new_guide(&mut s, "vertical", json!(40)), 40.0);
    // Points and picas follow Units & Rulers › Point Size.
    s.execute("prefs.set", json!({"path": "unitsAndRulers.pointSize", "value": "traditional"})).unwrap();
    assert!((new_guide(&mut s, "vertical", json!("72.27pt")) - 100.0).abs() < 1e-3);
    // A guide moved with a unit lands where a new one would.
    s.execute("view.moveGuide", json!({"orientation": "horizontal", "index": 0, "position": "25%"})).unwrap();
    assert_eq!(s.active().unwrap().doc.guides.horizontal[0], 50.0);
}

/// #10440: the position takes arithmetic as Photoshop's New Guide field does. Measured in
/// Photoshop 2025 on a 600 × 400, 72 ppi document: "100% / 3" → 200, "100% - 50px" → 550,
/// "300 / 2" → 150 (pixels), "1in + 10" → 792 (the bare 10 is in the first operand's unit).
#[test]
fn guide_positions_take_arithmetic() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "resolution": 72})).unwrap();
    for (text, px) in [
        ("100% / 3", 200.0),
        ("100% - 50px", 550.0),
        ("300 / 2", 150.0),
        ("1in + 10", 792.0),
        ("2 * 50 px", 100.0),
        ("10 + 2 * 3", 16.0),
        ("-50px + 100", 50.0),
    ] {
        assert!((new_guide(&mut s, "vertical", json!(text)) - px).abs() < 1e-6, "{text}");
    }
    // Horizontal guides take percent of the height.
    assert!((new_guide(&mut s, "horizontal", json!("50% + 10px")) - 210.0).abs() < 1e-6);
    for bad in ["100% /", "1in * 2in", "10 / 0", "10 / 2px", "5 ^ 2", "+", "50% 3"] {
        let err = s.execute("view.newGuide", json!({"orientation": "vertical", "position": bad})).unwrap_err();
        assert!(err.to_string().contains("not a length"), "{bad}: {err}");
    }
}

/// The Unicode minus (U+2212, what some keyboards and pasted text give) is a minus, as in the
/// numeric fields' own evaluator.
#[test]
fn guide_position_arithmetic_takes_the_unicode_minus() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "resolution": 72})).unwrap();
    for (text, px) in [("100% − 50px", 550.0), ("−50px + 100", 50.0), ("1in − −10", 792.0), ("−100", -100.0)] {
        assert!((new_guide(&mut s, "vertical", json!(text)) - px).abs() < 1e-6, "{text}");
    }
}

/// Text longer than the numeric fields' 1024-byte cap is refused before it is tokenised.
#[test]
fn guide_position_arithmetic_is_capped_at_1024_bytes() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400, "resolution": 72})).unwrap();
    let fits = format!("{}100", "0 + ".repeat(255));
    assert_eq!(fits.len(), 1023);
    assert_eq!(new_guide(&mut s, "vertical", json!(fits)), 100.0);
    let long = format!("{}100", "0 + ".repeat(256));
    let err = s.execute("view.newGuide", json!({"orientation": "vertical", "position": long})).unwrap_err();
    assert!(err.to_string().contains("not a length"), "{err}");
}

#[test]
fn new_guides_keep_their_own_colour_through_moves_deletes_and_undo() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200})).unwrap();
    let color = |s: &Session, vertical: bool, p: f64| s.active().unwrap().doc.guides.color(vertical, p);
    // Without a colour a guide uses the preference colour, as ruler-drag guides always did.
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 10})).unwrap();
    assert_eq!(color(&s, true, 10.0), None);
    assert!(s.active().unwrap().doc.guides.colors.is_empty());
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 20, "color": "magenta"})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "horizontal", "position": 20, "color": "#123456"})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 30, "color": "LightBlue"})).unwrap();
    assert_eq!(color(&s, true, 20.0), Some([0xff, 0x00, 0xff]));
    assert_eq!(color(&s, false, 20.0), Some([0x12, 0x34, 0x56]), "the same position across is a different guide");
    assert_eq!(color(&s, true, 30.0), Some([0x33, 0x66, 0xff]), "names are case-insensitive");
    // Moving takes the colour along.
    s.execute("view.moveGuide", json!({"orientation": "vertical", "index": 1, "position": 25})).unwrap();
    assert_eq!((color(&s, true, 20.0), color(&s, true, 25.0)), (None, Some([0xff, 0x00, 0xff])));
    // Undo restores it where it was.
    s.undo();
    assert_eq!((color(&s, true, 20.0), color(&s, true, 25.0)), (Some([0xff, 0x00, 0xff]), None));
    // Deleting drops it; clearing drops them all.
    s.execute("view.deleteGuide", json!({"orientation": "vertical", "index": 2})).unwrap();
    assert_eq!(color(&s, true, 30.0), None);
    assert_eq!(s.active().unwrap().doc.guides.colors.len(), 2);
    s.execute("view.clearGuides", json!({})).unwrap();
    assert!(s.active().unwrap().doc.guides.colors.is_empty());
}

#[test]
fn moving_one_of_two_coloured_guides_at_one_position_leaves_the_other_its_colour() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200})).unwrap();
    for _ in 0..2 {
        s.execute("view.newGuide", json!({"orientation": "vertical", "position": 50, "color": "green"})).unwrap();
    }
    s.execute("view.moveGuide", json!({"orientation": "vertical", "index": 0, "position": 60})).unwrap();
    let g = &s.active().unwrap().doc.guides;
    assert_eq!((g.color(true, 50.0), g.color(true, 60.0)), (Some([0x33, 0xff, 0x33]), Some([0x33, 0xff, 0x33])));
}

#[test]
fn cyan_is_the_default_guide_colour_so_ruler_guides_read_as_cyan() {
    let default = crate::prefs::Preferences::default().guides_grid_and_slices.guide_color;
    let cyan = GUIDE_COLORS.iter().find(|(name, ..)| *name == "cyan").map(|(.., rgb)| *rgb);
    assert_eq!(cyan, crate::prefs::parse_hex(&default));
}

#[test]
fn bad_guide_colours_are_refused_without_a_guide() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200})).unwrap();
    let undo_before = s.active().unwrap().history.can_undo();
    for bad in [json!("puce"), json!("#12345"), json!("#gggggg"), json!(""), json!(7), json!(null), json!(["cyan"])] {
        assert!(s.execute("view.newGuide", json!({"orientation": "vertical", "position": 10, "color": bad.clone()})).is_err(), "{bad}");
    }
    let g = &s.active().unwrap().doc.guides;
    assert!(g.vertical.is_empty() && g.colors.is_empty());
    assert_eq!(s.active().unwrap().history.can_undo(), undo_before);
}

#[test]
fn editing_a_guide_changes_what_is_given_in_one_undoable_step() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 10})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 20, "color": "magenta"})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 30})).unwrap();
    let guides = |s: &Session| s.active().unwrap().doc.guides.clone();
    // Position only: the guide keeps its index and its own colour.
    s.execute("view.editGuide", json!({"orientation": "vertical", "index": 1, "position": "50%"})).unwrap();
    let g = guides(&s);
    assert_eq!(g.vertical, vec![10.0, 200.0, 30.0]);
    assert_eq!((g.color(true, 20.0), g.color(true, 200.0)), (None, Some([0xff, 0x00, 0xff])));
    // Colour only: an uncoloured guide gets one; the position stays.
    s.execute("view.editGuide", json!({"orientation": "vertical", "index": 0, "color": "#123456"})).unwrap();
    assert_eq!(guides(&s).color(true, 10.0), Some([0x12, 0x34, 0x56]));
    // Turning it: % is of the new orientation's extent, and the colour goes along.
    s.execute("view.editGuide", json!({"orientation": "vertical", "index": 1, "newOrientation": "horizontal", "position": "25%"})).unwrap();
    let g = guides(&s);
    assert_eq!((g.vertical.clone(), g.horizontal.clone()), (vec![10.0, 30.0], vec![50.0]));
    assert_eq!((g.color(true, 200.0), g.color(false, 50.0)), (None, Some([0xff, 0x00, 0xff])));
    // One step each: undo restores the vertical guide with its colour.
    s.undo();
    let g = guides(&s);
    assert_eq!((g.vertical.clone(), g.horizontal.is_empty()), (vec![10.0, 200.0, 30.0], true));
    assert_eq!(g.color(true, 200.0), Some([0xff, 0x00, 0xff]));
}

/// #10440: Edit Selected Guides reads its position as New Guide does, arithmetic included; % is of
/// the new orientation's extent.
#[test]
fn editing_a_guide_takes_arithmetic_in_its_position() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200, "resolution": 100})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 10})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 20})).unwrap();
    s.execute("view.editGuide", json!({"orientation": "vertical", "index": 0, "position": "100% / 4"})).unwrap();
    s.execute("view.editGuide", json!({"orientation": "vertical", "index": 1, "position": "1in + 1"})).unwrap();
    assert_eq!(s.active().unwrap().doc.guides.vertical, vec![100.0, 200.0]);
    s.execute("view.editGuide", json!({"orientation": "vertical", "index": 0, "newOrientation": "horizontal", "position": "50% − 10px"})).unwrap();
    let g = &s.active().unwrap().doc.guides;
    assert_eq!((g.vertical.clone(), g.horizontal.clone()), (vec![200.0], vec![90.0]));
    let before = g.clone();
    let err = s.execute("view.editGuide", json!({"orientation": "vertical", "index": 0, "position": "1in * 2in"})).unwrap_err();
    assert!(err.to_string().contains("not a length"), "{err}");
    assert_eq!(s.active().unwrap().doc.guides, before);
}

#[test]
fn bad_guide_edits_are_refused_without_a_history_step() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 10, "color": "green"})).unwrap();
    let before = s.active().unwrap().doc.guides.clone();
    for bad in [
        json!({}),
        json!({"orientation": "vertical"}),
        json!({"orientation": "vertical", "index": 1}),
        json!({"orientation": "horizontal", "index": 0}),
        json!({"orientation": "vertical", "index": -1}),
        json!({"orientation": "vertical", "index": "0"}),
        json!({"orientation": "vertical", "index": u64::MAX}),
        json!({"orientation": "diagonal", "index": 0}),
        json!({"orientation": "vertical", "index": 0, "newOrientation": 3}),
        json!({"orientation": "vertical", "index": 0, "position": "far"}),
        json!({"orientation": "vertical", "index": 0, "position": 1e12}),
        json!({"orientation": "vertical", "index": 0, "color": "puce"}),
    ] {
        assert!(s.execute("view.editGuide", bad.clone()).is_err(), "{bad}");
    }
    assert_eq!(s.active().unwrap().doc.guides, before);
    assert_eq!(s.active().unwrap().history.undo_label(), Some("New Guide"));
}

#[test]
fn bad_guide_positions_are_refused_without_a_guide() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200, "resolution": 100})).unwrap();
    let undo_before = s.active().unwrap().history.can_undo();
    for bad in [
        json!("abc"),
        json!("50 furlongs"),
        json!(""),
        json!("%"),
        json!("NaN"),
        json!("inf"),
        json!("1e400"),
        json!("2000000px"),
        json!(1e300),
        json!(true),
        json!([1]),
    ] {
        assert!(s.execute("view.newGuide", json!({"orientation": "vertical", "position": bad.clone()})).is_err(), "{bad}");
    }
    assert!(s.execute("view.newGuide", json!({"orientation": "vertical"})).is_err(), "no position");
    let g = &s.active().unwrap().doc.guides;
    assert!(g.vertical.is_empty() && g.horizontal.is_empty());
    assert_eq!(s.active().unwrap().history.can_undo(), undo_before, "a refused guide records no history step");
}

/// Guides keep their exact place (#2918): 1 cm at 300 ppi through New Guide and .pcraft, and
/// a 1/32 px PSD position past 2^19 px, where f32 has no 1/32 steps left.
#[test]
fn guides_keep_sub_pixel_positions_through_pcraft_and_psd() {
    let (cm, far) = (300.0 / 2.54, 600_000.031_25);
    let mut s = session();
    s.execute("view.newGuide", json!({"orientation": "horizontal", "position": cm})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": far})).unwrap();
    fn wide(v: impl Into<f64>) -> f64 {
        v.into()
    }
    let exact = |g: &photocraft_doc::Guides| (wide(g.horizontal[0]), wide(g.vertical[0]));
    let doc = &s.active().unwrap().doc;
    assert_eq!(exact(&doc.guides), (cm, far));
    let pcraft = photocraft_format::save_to_bytes(doc, &Default::default()).unwrap();
    assert_eq!(exact(&photocraft_format::load_from_bytes(&pcraft).unwrap().guides), (cm, far));
    let psd = photocraft_io::export(doc, "psd", &Default::default()).unwrap().bytes;
    let back = photocraft_io::import("g.psd", &psd).unwrap().document.guides;
    assert_eq!(wide(back.vertical[0]), far, "1032 stores 1/32 px");
}

/// `lift` as it was before #4516: the whole area through one `f32` buffer. The oracle for
/// the tiled version.
fn lift_reference(src: &Surface, sel: Option<&Surface>, canvas: Rect) -> Clip {
    let fmt = src.format();
    let with_alpha = PixelFormat::new(fmt.mode, fmt.sample, true);
    let area = match sel {
        Some(m) => m.content_bounds().intersect(&canvas),
        None => src.content_bounds().intersect(&canvas),
    };
    let mut out = Surface::new(with_alpha);
    if area.is_empty() {
        return Clip { svg: None, components: None, surface: out, bounds: Rect::EMPTY, layers: None, resolution: None, source: None, board: None };
    }
    let px = lift_region(src, sel, area, with_alpha.channels()).unwrap();
    out.try_write_region(area, &px).unwrap();
    out.prune();
    let bounds = out.content_bounds();
    Clip { svg: None, components: None, surface: out, bounds, layers: None, resolution: None, source: None, board: None }
}

fn noise(fmt: PixelFormat, r: Rect, seed: u32) -> Surface {
    let mut s = Surface::new(fmt);
    let n = r.width() as usize * r.height() as usize * fmt.channels();
    let data: Vec<f32> = (0..n as u32)
        .map(|i| {
            let mut h = seed.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b);
            h ^= h >> 13;
            h = h.wrapping_mul(0xc2b2_ae35);
            (h >> 16) as f32 / 65535.0
        })
        .collect();
    s.write_region(r, &data);
    s
}

fn assert_same_clip(a: &Clip, b: &Clip, what: &str) {
    assert_eq!(a.bounds, b.bounds, "{what}: bounds");
    assert_eq!(a.surface.format(), b.surface.format(), "{what}: format");
    let r = a.bounds.union(&b.bounds);
    if !r.is_empty() {
        let (pa, pb) = (a.surface.read_region(r), b.surface.read_region(r));
        assert!(pa.iter().zip(&pb).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: pixels differ");
    }
}

/// The tiled `lift` gives exactly the old result (#4516): with and without alpha, at every
/// depth, with no selection, Select All, a partial feathered selection and a selection off
/// the tile grid, and for content reaching past the canvas.
#[test]
fn tiled_lift_matches_the_whole_area_lift() {
    use photocraft_color::{ColorMode, SampleType};
    let canvas = Rect::new(0, 0, 700, 600);
    for sample in [SampleType::U8, SampleType::U16, SampleType::F32] {
        for alpha in [true, false] {
            let fmt = PixelFormat::new(ColorMode::Rgb, sample, alpha);
            let src = noise(fmt, Rect::new(-40, -30, 760, 640), 7);
            let mut all = Surface::new(PixelFormat::GRAY8);
            all.fill_rect(canvas, &[1.0]);
            let mut partial = Surface::new(PixelFormat::GRAY8);
            partial.fill_rect(Rect::new(100, 50, 600, 550), &[1.0]);
            partial.write_region(Rect::new(90, 40, 610, 50), &vec![0.5; 520 * 10]);
            let off_grid = noise(PixelFormat::GRAY8, Rect::new(13, 270, 333, 290), 9);
            for (name, sel) in [("no selection", None), ("select all", Some(&all)), ("partial", Some(&partial)), ("off grid", Some(&off_grid))] {
                let what = format!("{sample:?} alpha {alpha} {name}");
                let new = lift(&src, sel, canvas).unwrap();
                assert_same_clip(&new, &lift_reference(&src, sel, canvas), &what);
            }
        }
    }
}

/// `lift` skips the tiles a layer doesn't store when its default pixel is all zero bytes, and
/// still gives the old result: for a sparse layer with and without alpha, and for a float layer
/// whose default is `-0.0` (equal to zero, but not stored as the clip's default).
#[test]
fn lift_over_untiled_areas_matches_the_whole_area_lift() {
    use photocraft_color::{ColorMode, SampleType};
    let canvas = Rect::new(0, 0, 700, 600);
    let mut all = Surface::new(PixelFormat::GRAY8);
    all.fill_rect(canvas, &[1.0]);
    // Feathered at the top, so no tile is taken whole and every tile in the gap is looked at.
    let mut partial = Surface::new(PixelFormat::GRAY8);
    partial.fill_rect(Rect::new(10, 20, 690, 590), &[1.0]);
    partial.write_region(Rect::new(10, 10, 690, 20), &vec![0.5; 680 * 10]);
    for sample in [SampleType::U8, SampleType::F32] {
        for alpha in [true, false] {
            for negative_zero in [false, true] {
                if negative_zero && sample != SampleType::F32 {
                    continue;
                }
                let fmt = PixelFormat::new(ColorMode::Rgb, sample, alpha);
                let mut src = if negative_zero { Surface::with_default(fmt, &vec![-0.0; fmt.channels()]) } else { Surface::new(fmt) };
                // Content in two tiles far apart: the tiles between them are not stored.
                for (r, seed) in [(Rect::new(5, 5, 60, 70), 3), (Rect::new(600, 500, 680, 590), 4)] {
                    src.write_region(r, &noise(fmt, r, seed).read_region(r));
                }
                assert!(!src.has_tiles_in(Rect::new(300, 0, 500, 600)), "the gap is untiled");
                for (name, sel) in [("no selection", None), ("select all", Some(&all)), ("partial", Some(&partial))] {
                    let what = format!("{sample:?} alpha {alpha} -0.0 default {negative_zero} {name}");
                    let new = lift(&src, sel, canvas).unwrap();
                    assert_same_clip(&new, &lift_reference(&src, sel, canvas), &what);
                }
            }
        }
    }
}

/// Copy shares the layer's whole tiles instead of copying them.
#[test]
fn copy_shares_whole_tiles_with_the_layer() {
    let src = noise(PixelFormat::RGBA8, Rect::new(0, 0, 1024, 768), 3);
    let canvas = Rect::new(0, 0, 1024, 768);
    let mut all = Surface::new(PixelFormat::GRAY8);
    all.fill_rect(canvas, &[1.0]);
    for sel in [None, Some(&all)] {
        let clip = lift(&src, sel, canvas).unwrap();
        let shared = src.tiles().filter(|(c, t)| clip.surface.tile(**c).is_some_and(|o| std::sync::Arc::ptr_eq(o, t))).count();
        assert_eq!(shared, src.tile_count(), "every tile is shared");
    }
}

/// Board "A" at (10, 10, 50, 50) holding a red square at (10..30)², and an empty board "B" at
/// (200, 20, 240, 60), B active.
fn two_boards() -> (Session, LayerId, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    let red = s.execute("layer.new.layer", json!({"name": "Red"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.edit("paint", |doc, _| {
        doc.layer_mut(red).unwrap().surface_mut().unwrap().fill_rect(Rect::new(10, 10, 30, 30), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    let a = s.execute("layer.new.artboardFromLayers", json!({"name": "A"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.artboard.set", json!({"width": 40, "height": 40})).unwrap();
    let b = s.execute("layer.new.artboard", json!({"rect": [200, 20, 40, 40], "name": "B"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    (s, red, a, b)
}

fn board_of_active(s: &Session) -> Option<LayerId> {
    let st = s.active().unwrap();
    st.doc.artboard_of(st.active_layer.unwrap())
}

/// #8788: pixels copied on one artboard and pasted with another board (or a layer on it) selected
/// land at the same spot on that board, inside it, instead of at their old spot on the first board
/// (where the second board hid them) or in the middle of the view. Paste and Paste in Place alike.
#[test]
fn paste_into_another_artboard_keeps_the_place_on_the_board() {
    for (cmd, params) in [("edit.paste", json!({})), ("edit.paste", json!({"center": [500.0, 500.0]})), ("edit.pasteSpecial.pasteInPlace", json!({}))] {
        let (mut s, red, a, b) = two_boards();
        s.execute("layer.select", json!({"layer": red.0})).unwrap();
        s.execute("edit.copy", json!({})).unwrap();
        s.execute("layer.select", json!({"layer": b.0})).unwrap();
        let r = s.execute(cmd, params.clone()).unwrap();
        assert_eq!(r["offset"], json!([190, 10]), "{cmd} {params}: moved by B's origin minus A's");
        assert_eq!(board_of_active(&s), Some(b), "{cmd} {params}: the pasted layer is on board B");
        assert_eq!(active_bounds(&s), Rect::new(200, 20, 220, 40), "{cmd} {params}: the same spot on B");
        // The original stays on A.
        assert_eq!(s.active().unwrap().doc.artboard_of(red), Some(a));
    }
}

/// Paste within the same board, or with no board on the paste side, behaves as before; so does
/// Paste Into, which centres on the selection.
#[test]
fn paste_on_the_same_artboard_or_off_the_boards_is_unchanged() {
    let (mut s, red, a, _b) = two_boards();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    // Same board: in place.
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]));
    assert_eq!(board_of_active(&s), Some(a));
    // The Background is on no board: the usual rules (in place, here).
    let bg = s.active().unwrap().doc.layers[0].id;
    s.execute("layer.select", json!({"layer": bg.0})).unwrap();
    assert_eq!(s.execute("edit.paste", json!({})).unwrap()["offset"], json!([0, 0]));
    // Paste Into's `clampToCanvas: false` keeps its own centring.
    let clip = s.clipboard.as_ref().cloned().unwrap();
    let doc = &s.active().unwrap().doc;
    let on_b = doc.artboards().iter().find(|x| x.1 == "B").map(|x| x.0);
    let inside = doc.layer(on_b.unwrap()).unwrap().id;
    assert!(board_shift(&clip, doc, Some(inside), &json!({"clampToCanvas": false}), true).is_none());
    assert!(board_shift(&clip, doc, Some(inside), &json!({}), true).is_some());
}

/// A copied layer taken whole (a group here) is moved onto the other board the same way.
#[test]
fn a_whole_layer_pasted_into_another_artboard_keeps_its_place() {
    let (mut s, red, _a, b) = two_boards();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    let g = s.execute("layer.groupLayers", json!({"name": "G"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.select", json!({"layer": g.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    assert!(s.clipboard.as_ref().unwrap().layers.is_some(), "a group is copied whole");
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let st = s.active().unwrap();
    let pasted = st.active_layer.unwrap();
    assert_eq!(st.doc.artboard_of(pasted), Some(b));
    let inner = st.doc.layer(pasted).unwrap().children().unwrap()[0].surface().unwrap().content_bounds();
    assert_eq!(inner, Rect::new(200, 20, 220, 40));
}

/// Copy Merged takes the board under the middle of the copied area; a copied board itself, or a
/// selection of layers on two boards, has no source board.
#[test]
fn the_source_board_of_merged_board_and_mixed_copies() {
    let (mut s, red, a, b) = two_boards();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    s.execute("edit.copyMerged", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board.map(|x| x.0), Some(a));
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board, None, "a copied board");
    let on_b = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.moveTo", json!({"layer": on_b.0, "target": b.0, "position": "into"})).unwrap();
    s.edit("paint", |doc, _| {
        doc.layer_mut(on_b).unwrap().surface_mut().unwrap().fill_rect(Rect::new(205, 25, 210, 30), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("layer.select", json!({"layer": on_b.0, "mode": "add"})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board, None, "layers on two boards");
}

/// With a pixel selection, Copy takes the active layer only, even with several layers selected,
/// so its source board is the active layer's (#10538 review): other selected layers on another
/// board don't cancel it.
#[test]
fn a_selection_copy_takes_the_active_layers_board_whatever_else_is_selected() {
    let (mut s, red, a, b) = two_boards();
    let on_b = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.moveTo", json!({"layer": on_b.0, "target": b.0, "position": "into"})).unwrap();
    s.execute("layer.select", json!({"layer": on_b.0})).unwrap();
    s.execute("layer.select", json!({"layer": red.0, "mode": "add"})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(red));
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board.map(|x| x.0), Some(a), "the active layer's board");
}

/// Copy Merged finds the board under the true middle of the copied area: two boards meeting at
/// x = 10, and an area 9..11 wide whose middle (10) is on the right one (#10538 review).
#[test]
fn copy_merged_uses_the_true_middle_of_the_area() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20})).unwrap();
    let left = s.execute("layer.new.artboard", json!({"rect": [0, 0, 10, 20], "name": "L"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    let right = s.execute("layer.new.artboard", json!({"rect": [10, 0, 10, 20], "name": "R"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    assert_ne!(left, right);
    s.execute("select.rect", json!({"x": 9, "y": 5, "width": 2, "height": 2})).unwrap();
    s.execute("edit.copyMerged", json!({})).unwrap();
    let clip = s.clipboard.as_ref().unwrap();
    assert_eq!((clip.bounds.x0, clip.bounds.x1), (9, 11));
    assert_eq!(clip.board.map(|x| x.0), Some(right), "the middle, x = 10, is on R");
}

/// With a locked board itself selected, a paste goes above the board rather than into it, so it
/// isn't moved to the board's spot either (#10538 review): it keeps the usual paste placement.
#[test]
fn paste_with_a_locked_artboard_selected_is_not_moved_onto_it() {
    let (mut s, red, _a, b) = two_boards();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    s.execute("layer.lockLayers", json!({"all": true})).unwrap();
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]), "not moved by the boards' offset");
    assert_eq!(board_of_active(&s), None, "above the locked board, not in it");
}

/// A merged clip whose middle is on its source board lands inside the destination board after
/// the shift too: both use the true middle of the area (#10538 review). Boards R (10..20) and D
/// (30..40); the clip spans 9..11 (middle 10, on R) and moves by 20 to 29..31 (middle 30, on D).
#[test]
fn a_shifted_merged_clip_is_placed_inside_the_destination_board() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 50, "height": 20})).unwrap();
    s.execute("layer.new.artboard", json!({"rect": [0, 0, 10, 20], "name": "L"})).unwrap();
    let r = s.execute("layer.new.artboard", json!({"rect": [10, 0, 10, 20], "name": "R"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    let d = s.execute("layer.new.artboard", json!({"rect": [30, 0, 10, 20], "name": "D"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("select.rect", json!({"x": 9, "y": 5, "width": 2, "height": 2})).unwrap();
    s.execute("edit.copyMerged", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board.map(|x| x.0), Some(r));
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": d.0})).unwrap();
    let out = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(out["offset"], json!([20, 0]));
    assert_eq!(board_of_active(&s), Some(d), "inside board D");
}

/// A pasted layer centred just left of a board stays off it (#10538 review): the placement
/// middle rounds down, so content spanning -4..3 (middle -0.5) is left of a board starting at
/// x = 0. Truncating toward zero put it at 0, and the board took it in and clipped it.
#[test]
fn content_centred_just_left_of_a_board_is_not_placed_in_it() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20})).unwrap();
    let b = s.execute("layer.new.artboard", json!({"rect": [0, 0, 20, 20], "name": "B"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    let place = |s: &mut Session, r: Rect| {
        s.edit("place", |doc, active| {
            let fmt = doc.pixel_format();
            let mut l = Layer::raster("L", fmt);
            l.surface_mut().unwrap().fill_rect(r, &[1.0, 0.0, 0.0, 1.0]);
            let id = crate::layer_place::insert_new(doc, Some(b), l, crate::layer_place::Place::Auto);
            *active = Some(id);
            Ok(doc.artboard_of(id))
        })
        .unwrap()
    };
    assert_eq!(place(&mut s, Rect::new(-4, 5, 3, 10)), None, "middle -0.5: left of B");
    assert_eq!(place(&mut s, Rect::new(-3, 5, 4, 10)), Some(b), "middle 0.5: on B");
    assert_eq!(crate::layer_place::centre(Rect::new(-4, -4, 3, 3)), (-1, -1));
    assert_eq!(crate::layer_place::centre(Rect::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX)), (-1, -1));
}

/// In a document without artboards nothing changes (#10538 review): Paste in the same document
/// keeps the canvas position, and the clip has no source board.
#[test]
fn paste_in_a_document_without_artboards_keeps_the_canvas_position() {
    let mut s = session();
    s.execute("edit.copy", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board, None);
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]));
    assert_eq!(active_bounds(&s), Rect::new(10, 10, 50, 30));
}

/// Pasting onto a smaller board keeps the same offset from the board's origin; what falls past
/// the smaller board's edge is clipped by it, as anything on a board is (#10538 review).
#[test]
fn paste_onto_a_smaller_artboard_keeps_the_offset_and_the_board_clips_the_rest() {
    let (mut s, red, _a, _b) = two_boards();
    // Board S at (300, 20), 10×10: smaller than the 20×20 red square.
    let small = s.execute("layer.new.artboard", json!({"rect": [300, 20, 10, 10], "name": "S"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": small.0})).unwrap();
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([290, 10]), "S's origin minus A's");
    assert_eq!(board_of_active(&s), Some(small));
    assert_eq!(active_bounds(&s), Rect::new(300, 20, 320, 40), "the layer keeps all its pixels");
    let px = |x: i32, y: i32| photocraft_compose::render(&s.active().unwrap().doc, Rect::new(x, y, x + 1, y + 1)).px[0];
    assert!(px(305, 25)[0] > 0.99 && px(305, 25)[1] < 0.01, "shown inside S");
    assert!(!(px(315, 35)[0] > 0.99 && px(315, 35)[1] < 0.01), "clipped past S's edge");
}

/// A clipped group copied without its base is released, including when it joins a board that
/// already holds a layer (#9736, #9833): Copy drops the clip so the paste does not attach to
/// whatever it lands on. #10538 used to keep the clip when the destination board already had a
/// layer; that no longer applies once the base is left behind.
#[test]
fn a_clipped_paste_joining_a_board_stays_clipped_only_over_a_layer() {
    let (mut s, red, a, _b) = two_boards();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    let g = s.execute("layer.groupLayers", json!({"name": "G"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    let base = s.execute("layer.new.layer", json!({"name": "Base"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.moveTo", json!({"layer": base.0, "target": g.0, "position": "below"})).unwrap();
    s.edit("clip", |doc, _| {
        doc.layer_mut(g).unwrap().clipped = true;
        Ok(())
    })
    .unwrap();
    assert_eq!(s.active().unwrap().doc.artboard_of(g), Some(a));
    let small = |s: &mut Session, x: i32, name: &str| {
        s.execute("layer.new.artboard", json!({"rect": [x, 20, 10, 10], "name": name})).unwrap()["layer"].as_u64().map(LayerId).unwrap()
    };
    let (sb, eb) = (small(&mut s, 300, "S"), small(&mut s, 400, "E"));
    let held = s.execute("layer.new.layer", json!({"name": "Held"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.moveTo", json!({"layer": held.0, "target": sb.0, "position": "into"})).unwrap();
    s.execute("layer.select", json!({"layer": g.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    assert!(s.clipboard.as_ref().unwrap().layers.is_some(), "the group is copied whole");
    let paste_on = |s: &mut Session, board: LayerId| {
        s.execute("layer.select", json!({"layer": board.0})).unwrap();
        s.execute("edit.paste", json!({})).unwrap();
        let st = s.active().unwrap();
        let id = st.active_layer.unwrap();
        (st.doc.artboard_of(id), st.doc.layer(id).unwrap().clipped)
    };
    assert_eq!(paste_on(&mut s, sb), (Some(sb), false), "released even though S holds a layer");
    assert_eq!(paste_on(&mut s, eb), (Some(eb), false), "E is empty");
}

/// A layer copied off every board and pasted with a layer on board B selected goes above B, at
/// the top level, where it shows (#10538 follow-up): the clip has no source board, so it isn't
/// moved onto B, and inside B, beside the selected layer, B hid it. Content centred on B (pasted
/// at the view centre there) still goes inside B, by the rule a paste with B itself selected
/// follows.
#[test]
fn a_paste_from_off_the_boards_beside_a_layer_on_a_board_stays_visible() {
    let (mut s, _red, _a, b) = two_boards();
    s.execute("select.deselectLayers", json!({})).unwrap();
    let loose = s.execute("layer.new.layer", json!({"name": "Loose"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.edit("paint", |doc, _| {
        doc.layer_mut(loose).unwrap().surface_mut().unwrap().fill_rect(Rect::new(60, 60, 70, 70), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    assert_eq!(s.active().unwrap().doc.artboard_of(loose), None);
    let on_b = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.moveTo", json!({"layer": on_b.0, "target": b.0, "position": "into"})).unwrap();
    s.execute("layer.select", json!({"layer": loose.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    assert_eq!(s.clipboard.as_ref().unwrap().board, None, "copied off every board");
    // Hidden, so only the paste can show at its spot.
    s.execute("layer.setProps", json!({"layer": loose.0, "visible": false})).unwrap();
    s.execute("layer.select", json!({"layer": on_b.0})).unwrap();
    let r = s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]));
    assert_eq!(board_of_active(&s), None, "not inside B, which would hide it");
    let st = s.active().unwrap();
    let top: Vec<LayerId> = st.doc.layers.iter().map(|l| l.id).collect();
    let at = |id: LayerId| top.iter().position(|x| *x == id);
    assert_eq!(at(st.active_layer.unwrap()), at(b).map(|i| i + 1), "directly above B");
    let px = photocraft_compose::render(&st.doc, Rect::new(65, 65, 66, 66)).px[0];
    assert!(px[0] > 0.99 && px[1] < 0.01, "the paste shows");
    // Centred on B, it lands inside B, beside the selected layer.
    s.execute("layer.select", json!({"layer": on_b.0})).unwrap();
    s.execute("edit.paste", json!({"center": [220.0, 40.0]})).unwrap();
    assert_eq!(board_of_active(&s), Some(b));
    assert_eq!(active_bounds(&s), Rect::new(215, 35, 225, 45));
}

/// Paste into a mask on another artboard lands where a layer paste does (#10538 follow-up): at
/// the same spot on the board, moved by the offset between the boards' origins, for Paste and
/// Paste in Place alike. `paste_offset` alone left it at the old spot on board A (in place) or in
/// the middle of the view.
#[test]
fn paste_into_a_mask_on_another_artboard_keeps_the_place_on_the_board() {
    for (cmd, params) in [
        ("edit.paste", json!({"target": "mask"})),
        ("edit.paste", json!({"target": "mask", "center": [500.0, 500.0]})),
        ("edit.pasteSpecial.pasteInPlace", json!({"target": "mask"})),
    ] {
        let (mut s, red, _a, b) = two_boards();
        s.execute("layer.select", json!({"layer": red.0})).unwrap();
        s.execute("edit.copy", json!({})).unwrap();
        let lum = luminosity(&s, red, 15, 15);
        let m = s.execute("layer.new.layer", json!({"name": "m"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
        s.execute("layer.moveTo", json!({"layer": m.0, "target": b.0, "position": "into"})).unwrap();
        s.execute("layer.select", json!({"layer": m.0})).unwrap();
        s.execute("layer.layerMask.hideAll", json!({})).unwrap();
        let r = s.execute(cmd, params.clone()).unwrap();
        assert_eq!(r["offset"], json!([190, 10]), "{cmd} {params}: moved by B's origin minus A's");
        assert!((mask_at(&s, m, 205, 25) - lum).abs() < 2.0 / 255.0, "{cmd} {params}: the same spot on B");
        assert_eq!(mask_at(&s, m, 15, 15), 0.0, "{cmd} {params}: not at the old spot on A");
    }
}

/// Paste in Place into an alpha channel with a layer on another artboard selected keeps the
/// document position (#11441 review): the channel covers the whole document and belongs to no
/// board, so the selected layer's board doesn't shift it.
#[test]
fn paste_in_place_into_an_alpha_channel_ignores_the_selected_layers_board() {
    let (mut s, red, _a, b) = two_boards();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    let lum = luminosity(&s, red, 15, 15);
    let m = s.execute("layer.new.layer", json!({"name": "m"})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.execute("layer.moveTo", json!({"layer": m.0, "target": b.0, "position": "into"})).unwrap();
    s.execute("layer.select", json!({"layer": m.0})).unwrap();
    s.execute("channel.new", json!({})).unwrap();
    let r = s.execute("edit.pasteSpecial.pasteInPlace", json!({"target": {"channel": 0}})).unwrap();
    assert_eq!(r["offset"], json!([0, 0]), "not moved to B");
    let c = &s.active().unwrap().doc.channels[0].surface;
    assert!((c.sample_channel(15, 15, 0) - lum).abs() < 2.0 / 255.0, "at the copied spot");
}

/// Paste into the mask of a position-locked artboard itself takes the board's shift too
/// (#11441 review): the lock keeps a new layer off the board, but a mask paste adds no layer and
/// mask edits don't check position locks, so it lands at the same spot on the board, not at the
/// old spot on board A.
#[test]
fn paste_into_a_position_locked_artboards_own_mask_keeps_the_place_on_the_board() {
    let (mut s, red, _a, b) = two_boards();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    let lum = luminosity(&s, red, 15, 15);
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    s.execute("layer.layerMask.hideAll", json!({})).unwrap();
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    let r = s.execute("edit.paste", json!({"target": "mask"})).unwrap();
    assert_eq!(r["offset"], json!([190, 10]), "moved by B's origin minus A's");
    assert!((mask_at(&s, b, 205, 25) - lum).abs() < 2.0 / 255.0, "the same spot on B");
}
