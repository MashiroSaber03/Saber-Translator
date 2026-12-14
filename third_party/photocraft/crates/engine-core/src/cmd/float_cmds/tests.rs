use photocraft_geom::Rect;
use serde_json::json;

use super::*;

/// An 80×60 transparent document whose layer is painted red over (10..30)²; (10..30)² selected.
fn session() -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 60, "background": "transparent"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(10, 10, 30, 30), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    (s, id)
}

fn alpha(d: &Document, id: LayerId, x: i32, y: i32) -> f32 {
    d.layer(id).unwrap().surface().unwrap().rgba(x, y)[3]
}

#[test]
fn float_moves_a_cut_piece_without_touching_the_document_until_dropped() {
    let (mut s, id) = session();
    let steps = s.active().unwrap().history.past_len();
    assert_eq!(s.execute("select.float", json!({"dx": 15, "dy": 0})).unwrap()["offset"], json!([15, 0]));
    // Moving it again doesn't cut anything new.
    s.execute("select.float", json!({"dx": 0, "dy": 10})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(floating(st).unwrap().offset, (15, 10));
    assert_eq!(alpha(&st.doc, id, 12, 12), 1.0, "the document is untouched while floating");
    assert_eq!(st.history.past_len(), steps);
    let shown = displayed(st, (0, 0)).unwrap();
    assert!(alpha(&shown, id, 12, 12) == 0.0 && alpha(&shown, id, 27, 22) == 1.0, "shown cut and moved");
    // Drop: one history step, pixels and selection where they were shown.
    s.execute("select.drop", json!({})).unwrap();
    let st = s.active().unwrap();
    assert!(floating(st).is_none());
    assert_eq!(st.history.past_len(), steps + 1);
    for (x, y) in [(12, 12), (27, 22), (44, 39), (40, 40)] {
        assert_eq!(alpha(&st.doc, id, x, y), alpha(&shown, id, x, y), "dropped as shown at ({x}, {y})");
    }
    assert_eq!(st.doc.selection.as_ref().unwrap().content_bounds(), Rect::new(25, 20, 45, 40));
    // Undo takes the whole move back.
    s.undo();
    assert_eq!(alpha(&s.active().unwrap().doc, id, 12, 12), 1.0);
}

#[test]
fn any_other_command_drops_it_and_undo_puts_it_back() {
    let (mut s, id) = session();
    let steps = s.active().unwrap().history.past_len();
    s.execute("select.float", json!({"dx": 20, "dy": 0})).unwrap();
    // Undo while floating: the piece goes back; nothing in the document or history changed.
    assert_eq!(s.execute("edit.undo", json!({})).unwrap()["floating"], json!("returned"));
    let st = s.active().unwrap();
    assert!(floating(st).is_none() && alpha(&st.doc, id, 12, 12) == 1.0 && st.history.past_len() == steps);
    // Float again, then deselect: dropped first (where it was shown), then deselected.
    s.execute("select.float", json!({"dx": 20, "dy": 0})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    let st = s.active().unwrap();
    assert!(st.doc.selection.is_none() && floating(st).is_none());
    assert!(alpha(&st.doc, id, 12, 12) == 0.0 && alpha(&st.doc, id, 35, 20) == 1.0);
}

/// The History panel's Step Backward / Step Forward treat a floating piece like Edit › Undo /
/// Redo: no Move step is recorded and the redo states survive.
#[test]
fn history_panel_steps_put_the_piece_back_and_keep_the_redo_states() {
    for back in ["edit.undo", "history.stepBackward"] {
        let (mut s, id) = session();
        let steps = s.active().unwrap().history.past_len();
        s.execute("select.float", json!({"dx": 20, "dy": 0})).unwrap();
        assert_eq!(s.execute(back, json!({})).unwrap()["floating"], json!("returned"), "{back}");
        let st = s.active().unwrap();
        assert!(floating(st).is_none() && alpha(&st.doc, id, 12, 12) == 1.0, "{back}: piece back");
        assert_eq!((st.history.past_len(), st.history.can_redo()), (steps, false), "{back}: no Move step");
    }
    for forward in ["edit.redo", "history.stepForward"] {
        let (mut s, id) = session();
        // A redo state (the deselection), then a moved piece over the selection undo restored.
        s.execute("select.deselect", json!({})).unwrap();
        s.undo();
        let steps = s.active().unwrap().history.past_len();
        s.execute("select.float", json!({"dx": 20, "dy": 0})).unwrap();
        s.execute(forward, json!({})).unwrap();
        let st = s.active().unwrap();
        assert!(floating(st).is_none(), "{forward}: piece back");
        assert_eq!(alpha(&st.doc, id, 12, 12), 1.0, "{forward}: the move never reached the document");
        assert!(st.doc.selection.is_none(), "{forward}: stepped forward to the deselection");
        assert_eq!((st.history.past_len(), st.history.can_redo()), (steps + 1, false), "{forward}: no Move step");
        // Nothing to step forward to: refused, and the piece keeps floating.
        let (mut s, _) = session();
        s.execute("select.float", json!({"dx": 20, "dy": 0})).unwrap();
        let steps = s.active().unwrap().history.past_len();
        assert!(s.execute(forward, json!({})).is_err(), "{forward}: nothing to redo");
        let st = s.active().unwrap();
        assert_eq!(floating(st).map(|f| f.offset), Some((20, 0)), "{forward}: still floating");
        assert_eq!(st.history.past_len(), steps);
    }
}

#[test]
fn needs_a_selection_and_an_unlocked_pixel_layer() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 20})).unwrap();
    assert!(!s.is_enabled("select.float"), "no selection");
    s.execute("select.all", json!({})).unwrap();
    assert!(s.is_enabled("select.float"), "the Background's selected pixels move");
    s.execute("layer.new.layer", json!({})).unwrap();
    assert!(s.is_enabled("select.float"));
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    assert!(!s.is_enabled("select.float"), "a position-locked layer");
}

/// On the Background, which can't hold transparency, the hole takes the background colour.
#[test]
fn on_the_background_the_hole_takes_the_background_colour() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40})).unwrap();
    s.tools.background = [0.0, 0.0, 1.0, 1.0];
    let id = s.active().unwrap().active_layer.unwrap();
    s.execute("select.rect", json!({"x": 10, "y": 10, "width": 10, "height": 10})).unwrap();
    s.execute("select.float", json!({"dx": 15, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let px = |x, y| s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().rgba(x, y);
    assert_eq!(px(12, 12), [0.0, 0.0, 1.0, 1.0], "the hole");
    assert_eq!(px(27, 12), [1.0, 1.0, 1.0, 1.0], "the moved pixels");
    assert_eq!(px(5, 5), [1.0, 1.0, 1.0, 1.0], "the rest");
}

/// `cargo test --release -p photocraft-engine float_drag_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn float_drag_bench() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 6000, "height": 4000, "background": "transparent"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("paint", |doc, a| {
        doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(0, 0, 6000, 4000), &[0.2, 0.4, 0.6, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 1000, "y": 1000, "width": 500, "height": 400})).unwrap();
    let t = std::time::Instant::now();
    s.execute("select.float", json!({})).unwrap();
    let cut = t.elapsed();
    let t = std::time::Instant::now();
    for i in 0..20 {
        displayed(s.active().unwrap(), (i * 7, i * 3)).unwrap();
    }
    eprintln!("6000×4000 layer, 500×400 piece: cut {cut:?}, then {:?} per pointer move", t.elapsed() / 20);
}

#[test]
fn copy_floats_a_duplicate_and_leaves_the_original() {
    let (mut s, id) = session();
    s.execute("select.float", json!({"dx": 30, "dy": 0, "copy": true})).unwrap();
    let shown = displayed(s.active().unwrap(), (0, 0)).unwrap();
    assert!(alpha(&shown, id, 12, 12) == 1.0 && alpha(&shown, id, 42, 12) == 1.0, "original kept, copy shown");
    s.execute("select.drop", json!({})).unwrap();
    let doc = &s.active().unwrap().doc;
    assert!(alpha(doc, id, 12, 12) == 1.0 && alpha(doc, id, 42, 12) == 1.0, "dropped: both");
}

#[test]
fn float_with_the_mask_target_moves_the_mask_not_the_layer() {
    let (mut s, id) = session();
    s.edit("mask", |doc, _| {
        let l = doc.layer_mut(id).unwrap();
        let mut m = photocraft_doc::LayerMask::reveal_all();
        m.surface.fill_rect(Rect::new(10, 10, 30, 30), &[0.0]);
        l.mask = Some(m);
        Ok(())
    })
    .unwrap();
    let mask_at = |s: &Session, x, y| s.active().unwrap().doc.layer(id).unwrap().mask.as_ref().unwrap().surface.sample_channel(x, y, 0);
    s.execute("select.float", json!({"dx": 25, "dy": 0, "copy": true, "target": "mask"})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    assert_eq!(mask_at(&s, 12, 12), 0.0, "the copy leaves the mask where it was");
    assert_eq!(mask_at(&s, 37, 12), 0.0, "the mask's selected part moved");
    assert_eq!(mask_at(&s, 60, 12), 1.0);
    assert_eq!(alpha(&s.active().unwrap().doc, id, 37, 12), 0.0, "the layer's pixels did not move");
    assert_eq!(alpha(&s.active().unwrap().doc, id, 12, 12), 1.0);
}

#[test]
fn cutting_an_untouched_part_of_the_mask_moves_it_and_leaves_the_background_colour() {
    let (mut s, id) = session();
    s.edit("mask", |doc, _| {
        let mut m = photocraft_doc::LayerMask::hide_all();
        m.surface.fill_rect(Rect::new(50, 10, 70, 30), &[1.0]);
        doc.layer_mut(id).unwrap().mask = Some(m);
        Ok(())
    })
    .unwrap();
    s.tools.background = [0.5, 0.5, 0.5, 1.0];
    let mask_at = |s: &Session, x, y| s.active().unwrap().doc.layer(id).unwrap().mask.as_ref().unwrap().surface.sample_channel(x, y, 0);
    // (10..30)² is the mask's untouched black; it moves over the white at (50..70, 10..30).
    s.execute("select.float", json!({"dx": 40, "dy": 0, "target": "mask"})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    assert_eq!(mask_at(&s, 55, 12), 0.0, "the untouched black moved");
    assert!((mask_at(&s, 12, 12) - 0.5).abs() < 0.01, "the hole takes the background colour");
    assert_eq!(mask_at(&s, 40, 12), 0.0);
}

/// #7655: a selection loaded from the layer's own transparency lifts its half-transparent pixels
/// whole, leaving nothing behind (Photoshop); a half selection of an opaque pixel still splits it.
#[test]
fn a_layers_own_transparency_floats_its_soft_pixels_whole() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 80, "height": 60, "background": "transparent"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("paint", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        surf.fill_rect(Rect::new(10, 10, 20, 30), &[1.0, 0.0, 0.0, 0.5]);
        surf.fill_rect(Rect::new(20, 10, 30, 30), &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("select.loadSelection", json!({"channel": "transparency"})).unwrap();
    s.execute("select.float", json!({"dx": 0, "dy": 25})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert_eq!(alpha(d, id, 15, 20), 0.0, "no ghost where the soft pixels were");
    assert!((alpha(d, id, 15, 45) - 0.5).abs() < 0.01, "they moved whole: {}", alpha(d, id, 15, 45));
    assert_eq!((alpha(d, id, 25, 20), alpha(d, id, 25, 45)), (0.0, 1.0));

    // A copy (⌥) of them is as solid as they are, as Photoshop's Layer via Copy of the same
    // selection is, and leaves them where they were.
    s.undo();
    s.execute("select.loadSelection", json!({"channel": "transparency"})).unwrap();
    s.execute("select.float", json!({"dx": 0, "dy": 25, "copy": true})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert!((alpha(d, id, 15, 20) - 0.5).abs() < 0.01 && (alpha(d, id, 15, 45) - 0.5).abs() < 0.01, "{} {}", alpha(d, id, 15, 20), alpha(d, id, 15, 45));

    // A half selection of an opaque pixel splits it half and half, as before.
    let (mut s, id) = session();
    s.execute("select.all", json!({})).unwrap();
    s.edit("half", |doc, _| {
        let sel = doc.selection.as_mut().unwrap();
        sel.fill_rect(doc_rect(80, 60), &[0.5]);
        Ok(())
    })
    .unwrap();
    s.execute("select.float", json!({"dx": 40, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let d = &s.active().unwrap().doc;
    assert!((alpha(d, id, 15, 15) - 0.5).abs() < 0.01 && (alpha(d, id, 55, 15) - 0.5).abs() < 0.01);
}

fn doc_rect(w: i32, h: i32) -> Rect {
    Rect::new(0, 0, w, h)
}

#[test]
fn float_shares_interior_tiles_on_cut_and_place() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1024, "height": 1024})).unwrap();
    s.tools.background = [0.2, 0.4, 0.8, 1.0];
    let id = s.active().unwrap().active_layer.unwrap();
    // Paint non-uniform pixels so original tiles are distinct.
    s.edit("pattern", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        for ty in 0..4 {
            for tx in 0..4 {
                surf.write_pixel(tx * 256 + 5, ty * 256 + 5, &[tx as f32 * 0.25, ty as f32 * 0.25, 0.5, 1.0]);
            }
        }
        Ok(())
    })
    .unwrap();
    // Select (100..900)^2, which fully covers interior tiles (1, 1) and (2, 2).
    s.execute("select.rect", json!({"x": 100, "y": 100, "width": 800, "height": 800})).unwrap();
    s.execute("select.float", json!({})).unwrap();
    let st = s.active().unwrap();
    let orig = st.doc.layer(id).unwrap().surface().unwrap();
    let parts = &floating(st).unwrap().parts;
    let tc1 = photocraft_geom::TileCoord { tx: 1, ty: 1 };
    let tc2 = photocraft_geom::TileCoord { tx: 2, ty: 2 };
    // Interior tiles of `piece` share the original layer's Arc<Tile>.
    assert!(Arc::ptr_eq(orig.tile(tc1).unwrap(), parts.piece.tile(tc1).unwrap()));
    assert!(Arc::ptr_eq(orig.tile(tc2).unwrap(), parts.piece.tile(tc2).unwrap()));
    // Interior tiles of the Background hole in `rest` share one solid fill Arc<Tile>.
    assert!(Arc::ptr_eq(parts.rest.tile(tc1).unwrap(), parts.rest.tile(tc2).unwrap()));
    // Moving by a whole tile (256, 0) shares the interior tile directly in the preview document.
    let shown = displayed(st, (256, 0)).unwrap();
    let shown_surf = shown.layer(id).unwrap().surface().unwrap();
    let moved_tc = photocraft_geom::TileCoord { tx: 2, ty: 1 };
    assert!(Arc::ptr_eq(orig.tile(tc1).unwrap(), shown_surf.tile(moved_tc).unwrap()));
}

#[test]
fn float_feathered_selection_preserves_partial_alpha_across_depths() {
    for depth in [8, 16, 32] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 120, "height": 80, "background": "transparent", "depth": depth})).unwrap();
        let id = s.active().unwrap().active_layer.unwrap();
        s.edit("paint", |doc, _| {
            doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(0, 0, 55, 80), &[1.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
        s.execute("select.rect", json!({"x": 20, "y": 20, "width": 30, "height": 30, "feather": 4.0})).unwrap();
        s.execute("select.float", json!({"dx": 40, "dy": 0})).unwrap();
        s.execute("select.drop", json!({})).unwrap();
        let surf = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap();
        // Center of moved piece is opaque red; center of hole is transparent; feathered edge has partial alpha.
        assert!(surf.rgba(75, 35)[3] > 0.95, "{depth}-bit moved center");
        assert!(surf.rgba(35, 35)[3] < 0.05, "{depth}-bit hole center");
        let edge_a = surf.rgba(60, 35)[3];
        assert!(edge_a > 0.1 && edge_a < 0.9, "{depth}-bit feathered edge alpha={edge_a}");
    }
}

/// Coverage of `d`'s selection at (x, y).
fn selected(d: &Document, x: i32, y: i32) -> f32 {
    d.selection.as_ref().map_or(0.0, |s| s.sample_channel(x, y, 0))
}

/// The new selection is what each pixel took with it: the selection, at most the pixel's alpha. A
/// soft selection keeps its soft edge; a half-transparent pixel half selected moves whole.
#[test]
fn the_outline_is_what_the_moved_pixels_took() {
    let (mut s, id) = session();
    s.edit("soften", |doc, _| {
        // Half-transparent red over (30..40, 10..30), beside the opaque (10..30)² square.
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(30, 10, 40, 30), &[1.0, 0.0, 0.0, 0.5]);
        let mut sel = Surface::new(PixelFormat::GRAY8);
        sel.fill_rect(Rect::new(0, 0, 60, 50), &[0.5]);
        sel.fill_rect(Rect::new(10, 10, 20, 30), &[1.0]);
        doc.selection = Some(sel);
        Ok(())
    })
    .unwrap();
    s.execute("select.float", json!({"dx": 10, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let doc = &s.active().unwrap().doc;
    let near = |x: i32, y: i32, want: f32| assert!((selected(doc, x, y) - want).abs() < 0.01, "({x}, {y}): {} for {want}", selected(doc, x, y));
    near(25, 20, 1.0); // fully selected, opaque
    near(35, 20, 0.5); // half selected, opaque: half of it moved
    near(45, 20, 0.5); // half selected, half transparent: all of it moved
    near(5, 5, 0.0); // selected, but nothing there
    assert_eq!(doc.selection.as_ref().unwrap().content_bounds(), Rect::new(20, 10, 50, 30));
}

/// Where the selection is the moved piece already (the Background, which has no transparency)
/// or the piece has no outline (a mask, or only transparent pixels), the selection just moves.
#[test]
fn the_selection_just_moves_without_transparency_to_shrink_to() {
    // The Background.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40})).unwrap();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 10, "height": 10})).unwrap();
    s.execute("select.float", json!({"dx": 15, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds(), Rect::new(20, 5, 30, 15), "the Background");
    // Only transparent pixels selected.
    let (mut s, _) = session();
    s.execute("select.rect", json!({"x": 40, "y": 5, "width": 10, "height": 10})).unwrap();
    s.execute("select.float", json!({"dx": 5, "dy": 0})).unwrap();
    assert!(floating(s.active().unwrap()).unwrap().parts.outline().is_none());
    s.execute("select.drop", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds(), Rect::new(45, 5, 55, 15), "an empty piece");
    // The mask: it has no transparency of its own.
    let (mut s, id) = session();
    s.edit("mask", |doc, _| {
        doc.layer_mut(id).unwrap().mask = Some(photocraft_doc::LayerMask::reveal_all());
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 40, "height": 40})).unwrap();
    s.execute("select.float", json!({"dx": 5, "dy": 0, "target": "mask"})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds(), Rect::new(10, 5, 50, 45), "the mask");
}

/// #7538, measured in Photoshop 2025: after moving a soft-edged shape from a loose marquee, the
/// selection's strength at each edge pixel is that pixel's alpha (its marching ants run along the
/// edge's 50 % line, and Quick Mask shows the edge partly selected), and a feathered selection
/// over opaque pixels still lifts only part of them, leaving the rest behind.
#[test]
fn a_soft_edge_is_as_selected_as_it_is_opaque_and_feathered_moves_leave_the_rest() {
    let (mut s, id) = session();
    s.edit("soft edge", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        for (x, a) in [(30, 0.75), (31, 0.5), (32, 0.25)] {
            surf.fill_rect(Rect::new(x, 10, x + 1, 30), &[1.0, 0.0, 0.0, a]);
        }
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 40, "height": 30})).unwrap();
    s.execute("select.float", json!({"dx": 10, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let doc = &s.active().unwrap().doc;
    for (x, a) in [(39, 1.0), (40, 0.75), (41, 0.5), (42, 0.25), (43, 0.0)] {
        assert!((selected(doc, x, 20) - a).abs() < 0.01, "x {x}: selected {} where alpha {a}", selected(doc, x, 20));
        assert!((alpha(doc, id, x, 20) - a).abs() < 0.01, "x {x}: the pixel moved whole");
    }
    assert!((10..20).all(|x| alpha(doc, id, x, 20) == 0.0), "nothing left where it was");

    // A feathered (half) selection over opaque pixels lifts half of them and leaves half.
    let (mut s, id) = session();
    s.edit("half", |doc, _| {
        let mut sel = Surface::new(PixelFormat::GRAY8);
        sel.fill_rect(Rect::new(10, 10, 30, 30), &[0.5]);
        doc.selection = Some(sel);
        Ok(())
    })
    .unwrap();
    s.execute("select.float", json!({"dx": 30, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let doc = &s.active().unwrap().doc;
    assert!((alpha(doc, id, 15, 20) - 0.5).abs() < 0.01 && (alpha(doc, id, 45, 20) - 0.5).abs() < 0.01, "half left, half moved");
}

/// #10461: after a move the selection is the moved pixels' alpha, and Free Transform then takes
/// each soft edge pixel whole, as moving does. Multiplying the selection in lifted a² and left
/// a × (1 − a) of every edge behind, a grey outline where the shape had been.
#[test]
fn transforming_after_a_move_takes_soft_edges_whole() {
    let (mut s, id) = session();
    s.edit("soft edge", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        for (x, a) in [(30, 0.75), (31, 0.5), (32, 0.25)] {
            surf.fill_rect(Rect::new(x, 10, x + 1, 30), &[1.0, 0.0, 0.0, a]);
        }
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 40, "height": 30})).unwrap();
    s.execute("select.float", json!({"dx": 10, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    assert!((selected(&s.active().unwrap().doc, 41, 20) - 0.5).abs() < 0.01, "the selection is the moved pixels' alpha");
    s.execute("edit.transform", json!({"matrix": [1, 0, 0, 1, 0, 20], "interpolation": "nearest"})).unwrap();
    let doc = &s.active().unwrap().doc;
    for (x, a) in [(39, 1.0), (40, 0.75), (41, 0.5), (42, 0.25)] {
        assert_eq!(alpha(doc, id, x, 15), 0.0, "x {x}: nothing left where it was");
        assert!((alpha(doc, id, x, 45) - a).abs() < 0.01, "x {x}: alpha {} where {a} moved", alpha(doc, id, x, 45));
    }
}

/// #7538: arrow nudges add up to one floating piece, so up then down is back at no offset. The
/// selection is the moved pixels' all the same, as after each of Photoshop's nudges, in one step;
/// a piece that never moved (a click) changes nothing.
#[test]
fn nudging_away_and_back_keeps_the_moved_pixels_selection() {
    let (mut s, _) = session();
    s.execute("select.rect", json!({"x": 2, "y": 2, "width": 40, "height": 40})).unwrap();
    let steps = s.active().unwrap().history.past_len();
    s.execute("select.float", json!({"dx": 0, "dy": -1})).unwrap();
    s.execute("select.float", json!({"dx": 0, "dy": 1})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.doc.selection.as_ref().map(|s| s.content_bounds()), Some(Rect::new(10, 10, 30, 30)), "the moved square's");
    assert_eq!(st.history.past_len(), steps + 1, "one step");
    s.undo();
    assert_eq!(s.active().unwrap().doc.selection.as_ref().map(|s| s.content_bounds()), Some(Rect::new(2, 2, 42, 42)), "undone");

    // A click: cut, never moved, dropped.
    s.execute("select.float", json!({"dx": 0, "dy": 0})).unwrap();
    s.execute("select.drop", json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.doc.selection.as_ref().map(|s| s.content_bounds()), Some(Rect::new(2, 2, 42, 42)), "a click keeps the marquee");
    assert_eq!(st.history.past_len(), steps, "and adds no step");
}

/// The outline is built per piece tile: a fully opaque tile becomes one shared solid tile, a soft
/// tile keeps each pixel's alpha, and a tile with nothing in it is left out (as `prune` did).
#[test]
fn the_outline_shares_solid_tiles_and_keeps_soft_ones_exact() {
    use photocraft_geom::{TILE_SIZE, TileCoord};
    let t = TILE_SIZE;
    let mut piece = Surface::new(PixelFormat::RGBA8);
    piece.fill_rect(Rect::new(0, 0, 2 * t, t), &[1.0, 0.0, 0.0, 1.0]);
    piece.write_pixel(2 * t + 3, 4, &[0.0, 1.0, 0.0, 0.5]);
    piece.fill_rect(Rect::new(0, t, 1, t + 1), &[0.0, 0.0, 0.0, 0.0]);
    let o = piece_outline(&piece, photocraft_color::SampleType::U8).unwrap();
    let (a, b) = (o.tile(TileCoord::new(0, 0)).unwrap(), o.tile(TileCoord::new(1, 0)).unwrap());
    assert!(Arc::ptr_eq(a, b), "opaque tiles share one solid tile");
    assert!((o.pixel(5, 5)[0] - 1.0).abs() < 1e-6);
    assert!((o.pixel(2 * t + 3, 4)[0] - 0.5).abs() < 0.01, "a soft pixel keeps its alpha");
    assert_eq!(o.pixel(2 * t + 4, 4)[0], 0.0);
    assert!(o.tile(TileCoord::new(0, 1)).is_none(), "a transparent tile is left out");
    assert_eq!(o.content_bounds(), Rect::new(0, 0, 2 * t + 4, t));
}

/// #9332: each frame of a floating-mask drag reads the moved piece a tile at a time, with the
/// same result as reading its whole area into one buffer first.
#[test]
fn floating_mask_drag_frame_matches_the_area_buffer() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 700, "height": 520, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    let bounds = Rect::new(0, 0, 700, 520);
    s.edit("mask", |doc, _| {
        let mut m = photocraft_doc::LayerMask::reveal_all();
        let px: Vec<f32> = (0..bounds.size().area() as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as f32 % 1001.0 / 1000.0).collect();
        m.surface.write_region(bounds, &px);
        doc.layer_mut(id).unwrap().mask = Some(m);
        Ok(())
    })
    .unwrap();
    s.execute("select.rect", json!({"x": 45, "y": 30, "width": 500, "height": 400, "feather": 6})).unwrap();
    s.execute("select.float", json!({"dx": 0, "dy": 0, "target": "mask"})).unwrap();
    let st = s.active().unwrap();
    let f = floating(st).unwrap();
    let parts = &f.parts;
    assert!(parts.mask && !parts.piece_bounds.is_empty());
    for (dx, dy) in [(13, 7), (-261, 3), (300, -140)] {
        let shown = displayed(st, (dx, dy)).unwrap();
        let (ox, oy) = (f.offset.0 + dx, f.offset.1 + dy);
        let mut expected = parts.rest.clone();
        let piece = parts.piece.translated(ox, oy, parts.piece_bounds);
        crate::pixel_fill::composite_over_area_buffer(&mut expected, &piece, parts.piece_bounds.translate(ox, oy), None).unwrap();
        let got = &shown.layer(id).unwrap().mask.as_ref().unwrap().surface;
        assert_eq!(got.read_region(bounds), expected.read_region(bounds), "drag by ({dx}, {dy})");
    }
}

/// After a refused command the piece of [`session`], floated 15 px right, still floats: the
/// document, its selection and its History are as they were before the command (#13169).
fn assert_still_floating(s: &Session, id: LayerId, steps: usize, what: &str) {
    let st = s.active().unwrap();
    assert_eq!(floating(st).map(|f| f.offset), Some((15, 0)), "{what}: the piece still floats");
    assert!(alpha(&st.doc, id, 12, 12) == 1.0 && alpha(&st.doc, id, 35, 12) == 0.0, "{what}: nothing dropped");
    assert_eq!(st.doc.selection.as_ref().unwrap().content_bounds(), Rect::new(10, 10, 30, 30), "{what}: the selection did not move");
    assert_eq!(st.history.past_len(), steps, "{what}: no History step");
}

#[test]
fn a_disabled_command_leaves_the_piece_floating() {
    let (mut s, id) = session();
    let steps = s.active().unwrap().history.past_len();
    s.execute("select.float", json!({"dx": 15, "dy": 0})).unwrap();
    let refused = s.execute("layer.ungroupLayers", json!({}));
    assert!(matches!(refused, Err(EngineError::Disabled(..))), "a pixel layer is not a group: {refused:?}");
    assert_still_floating(&s, id, steps, "Ungroup Layers");
    // The piece drops as before once a command may run.
    s.execute("select.drop", json!({})).unwrap();
    let st = s.active().unwrap();
    assert!(floating(st).is_none() && alpha(&st.doc, id, 12, 12) == 0.0 && alpha(&st.doc, id, 35, 12) == 1.0);
    assert_eq!(st.history.past_len(), steps + 1);
}

#[test]
fn a_command_refused_for_the_colour_mode_leaves_the_piece_floating() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40})).unwrap();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none"})).unwrap();
    s.execute("select.rect", json!({"x": 5, "y": 5, "width": 10, "height": 10})).unwrap();
    let steps = s.active().unwrap().history.past_len();
    s.execute("select.float", json!({"dx": 5, "dy": 0})).unwrap();
    let refused = s.execute("filter.other.colorToAlpha", json!({}));
    assert!(matches!(refused, Err(EngineError::Disabled(..))), "no Color to Alpha in Indexed Color: {refused:?}");
    let st = s.active().unwrap();
    assert_eq!(floating(st).map(|f| f.offset), Some((5, 0)), "the piece still floats");
    assert_eq!(st.doc.selection.as_ref().unwrap().content_bounds(), Rect::new(5, 5, 15, 15));
    assert_eq!(st.history.past_len(), steps, "no History step");
}
