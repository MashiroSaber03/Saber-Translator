use photocraft_color::SampleType;

use super::*;
use crate::damage::{align_bounds, shape_pixel_bounds};

#[test]
fn merge_with_background_preserves_background() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 20})).unwrap();
    let bg_id = s.active().unwrap().doc.layers[0].id;
    assert!(s.active().unwrap().doc.is_background(bg_id));
    let l1 = LayerId(s.execute("layer.new.layer", json!({"name": "Generative Fill"})).unwrap()["layer"].as_u64().unwrap());
    set_selection(&mut s, vec![bg_id, l1], Some(l1), Some(bg_id)).unwrap();
    let res = s.execute("layer.mergeLayers", json!({})).unwrap();
    let mid = LayerId(res["layer"].as_u64().unwrap());
    assert_eq!(mid, bg_id);
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.layers.len(), 1);
    assert!(doc.is_background(mid));
    assert_eq!(doc.layers[0].name, "Background");
}

#[test]
fn duplicates_are_numbered_not_stacked() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 20})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Layer 1"})).unwrap();
    let name = |s: &Session| {
        let st = s.active().unwrap();
        st.doc.layer(st.active_layer.unwrap()).unwrap().name.clone()
    };
    s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(name(&s), "Layer 1 copy");
    // Duplicating the copy (the active layer) numbers it rather than adding "copy" again.
    s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(name(&s), "Layer 1 copy 2");
    s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(name(&s), "Layer 1 copy 3");
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.copy_name("Layer 1"), "Layer 1 copy 4");
    // Names that merely contain "copy" keep it.
    assert_eq!(doc.copy_name("Copywriting"), "Copywriting copy");
    assert_eq!(doc.copy_name("A copyedit"), "A copyedit copy");
}

fn session(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": depth})).unwrap();
    s
}

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

/// New pixel layer with an opaque red rectangle.
fn rect_layer(s: &mut Session, r: Rect) -> LayerId {
    let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(r, &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    id
}

fn bounds(s: &Session, id: LayerId) -> Rect {
    layer_bounds(doc(s).layer(id).unwrap()).unwrap()
}

fn sel(s: &Session) -> Vec<LayerId> {
    selected(s)
}

#[test]
fn layer_selection_keeps_document_revision_and_pending_edits() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    let b = rect_layer(&mut s, Rect::new(30, 10, 40, 20));
    let revision = s.active().unwrap().revision;
    s.active_mut().unwrap().saved_revision = revision;
    for dirty in [false, true] {
        if dirty {
            s.execute("layer.translate", json!({"layer": a.0, "dx": 1, "dy": 0})).unwrap();
        }
        let st = s.active().unwrap();
        let document_revision = st.revision - st.view_revision;
        let history = st.history.entries().len();
        let document = st.doc.clone();
        for (id, mode) in [(a, "replace"), (b, "add"), (a, "range"), (b, "remove"), (b, "toggle")] {
            s.execute("layer.select", json!({"layer": id.0, "mode": mode})).unwrap();
            let st = s.active().unwrap();
            assert_eq!(st.revision - st.view_revision, document_revision);
            assert_eq!(st.history.entries().len(), history);
            assert_eq!(st.revision != st.saved_revision, dirty);
            assert!(std::sync::Arc::ptr_eq(&st.doc, &document));
        }
    }
}

fn damage(s: &Session) -> Option<Rect> {
    s.active().unwrap().last_damage
}

/// A Photoshop action's nudge in points moves whole pixels at the document's resolution:
/// 0.36 pt is 1 px at 200 ppi and 1.5 → 2 px at 300 ppi.
#[test]
fn translate_in_points_follows_the_resolution() {
    for (res, moved) in [(200, 1), (300, 2), (72, 0)] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 100, "height": 80, "resolution": res})).unwrap();
        let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
        s.execute("layer.translate", json!({"dx": 0.36, "dy": -0.36, "units": "pt"})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(10 + moved, 10 - moved, 20 + moved, 20 - moved), "{res} ppi");
    }
    let mut s = session(8);
    rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    for bad in [json!({"dx": 1, "units": "in"}), json!({"dx": "x", "units": "pt"}), json!({"dx": 1e300, "units": "pt"})] {
        assert!(s.execute("layer.translate", bad.clone()).is_err(), "{bad}");
    }
}

/// `remove` deselects a selected layer, leaves an unselected one alone and never empties the
/// selection.
#[test]
fn select_remove_takes_a_layer_out_of_the_selection() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    let b = rect_layer(&mut s, Rect::new(30, 10, 40, 20));
    let c = rect_layer(&mut s, Rect::new(50, 10, 60, 20));
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": b.0, "mode": "add"})).unwrap();
    s.execute("layer.select", json!({"layer": c.0, "mode": "remove"})).unwrap();
    assert_eq!(sel(&s).len(), 2, "an unselected layer stays out");
    s.execute("layer.select", json!({"layer": b.0, "mode": "remove"})).unwrap();
    assert_eq!(sel(&s), vec![a]);
    s.execute("layer.select", json!({"layer": a.0, "mode": "remove"})).unwrap();
    assert_eq!(sel(&s), vec![a], "the last selected layer stays");
}

/// A mask with its chain off stays put while the layer moves; a linked one moves along.
#[test]
fn translate_leaves_an_unlinked_mask_in_place() {
    for depth in [8, 16] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        s.execute("layer.layerMask.hideAll", json!({})).unwrap();
        s.edit("mask", |doc, _| {
            doc.layer_mut(a).unwrap().mask.as_mut().unwrap().surface.fill_rect(Rect::new(12, 12, 18, 18), &[1.0]);
            Ok(())
        })
        .unwrap();
        let mval = |s: &Session, x, y| doc(s).layer(a).unwrap().mask.as_ref().unwrap().surface.sample_channel(x, y, 0);
        s.execute("layer.layerMask.linked", json!({"linked": false})).unwrap();
        s.execute("layer.translate", json!({"dx": 30, "dy": 0})).unwrap();
        assert!(mval(&s, 14, 14) > 0.9, "{depth}-bit: unlinked mask stays");
        assert!(mval(&s, 44, 14) < 0.1);
        s.execute("edit.undo", json!({})).unwrap();
        s.execute("layer.layerMask.linked", json!({"linked": true})).unwrap();
        s.execute("layer.translate", json!({"dx": 30, "dy": 0})).unwrap();
        assert!(mval(&s, 44, 14) > 0.9, "{depth}-bit: linked mask moves");
    }
}

/// Aimed at the mask, a move shifts an unlinked mask alone and leaves a linked one with its layer.
#[test]
fn translate_with_the_mask_targeted_moves_an_unlinked_mask_alone() {
    for depth in [8, 16] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        s.execute("layer.layerMask.hideAll", json!({})).unwrap();
        s.edit("mask", |doc, _| {
            doc.layer_mut(a).unwrap().mask.as_mut().unwrap().surface.fill_rect(Rect::new(12, 12, 18, 18), &[1.0]);
            Ok(())
        })
        .unwrap();
        let mval = |s: &Session, x, y| doc(s).layer(a).unwrap().mask.as_ref().unwrap().surface.sample_channel(x, y, 0);
        // Linked: the layer and its mask move together.
        s.execute("layer.translate", json!({"dx": 30, "dy": 0, "target": "mask"})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(40, 10, 50, 20), "{depth}-bit");
        assert!(mval(&s, 44, 14) > 0.9);
        s.execute("layer.layerMask.linked", json!({"linked": false})).unwrap();
        s.execute("layer.translate", json!({"dx": -30, "dy": 0, "target": "mask"})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(40, 10, 50, 20), "{depth}-bit: the layer stays");
        assert!(mval(&s, 14, 14) > 0.9, "the mask moved");
        assert!(mval(&s, 44, 14) < 0.1);
        s.execute("edit.undo", json!({})).unwrap();
        assert!(mval(&s, 44, 14) > 0.9, "undo puts the mask back");
    }
}

#[test]
fn moves_and_layer_props_report_only_their_area() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.translate", json!({"dx": 5, "dy": -3})).unwrap();
    assert_eq!(damage(&s), Some(Rect::new(10, 7, 25, 20)), "where the layer was and is");
    s.execute("layer.setProps", json!({"layer": a.0, "visible": false})).unwrap();
    assert_eq!(damage(&s), Some(Rect::new(15, 7, 25, 17)));
    s.execute("layer.setProps", json!({"layer": a.0, "opacity": 0.5, "blend": "Multiply"})).unwrap();
    assert_eq!(damage(&s), Some(Rect::new(15, 7, 25, 17)));
    // Clipping a pixel layer with nothing clipped to it changes only where it draws (#9329).
    s.execute("layer.setProps", json!({"layer": a.0, "clipped": true})).unwrap();
    assert_eq!(damage(&s), Some(Rect::new(15, 7, 25, 17)));
    // An adjustment layer changes everything beneath it: here the Background, the canvas.
    let adj = s.execute("layer.newAdjustmentLayer.invert", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setProps", json!({"layer": adj, "visible": false})).unwrap();
    assert_eq!(damage(&s), Some(doc(&s).bounds()));
    // The Background (opaque everywhere): everything.
    let bg = doc(&s).layers[0].id;
    s.execute("layer.setProps", json!({"layer": bg.0, "opacity": 0.5})).unwrap();
    let all = doc(&s).bounds();
    assert!(damage(&s).is_none_or(|r| r.contains_rect(&all)), "{:?}", damage(&s));
    // Bad params still fail cleanly.
    assert!(s.execute("layer.setProps", json!({"layer": u64::MAX, "visible": true})).is_err());
    assert!(s.execute("layer.translate", json!({"layer": u64::MAX, "dx": 1})).is_err());
}

/// #1771: a new empty layer or group changes no pixels, so it (and undoing or redoing it)
/// must not make the canvas recomposite every layer of the document.
#[test]
fn new_empty_layers_and_groups_damage_nothing() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
        let composite = |s: &Session| photocraft_compose::render(doc(s), doc(s).bounds());
        let shown = composite(&s);
        s.execute("layer.new.layer", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::EMPTY), "{depth}-bit new layer");
        assert_eq!(composite(&s), shown, "an empty layer changes no pixels");
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::EMPTY), "{depth}-bit undo New Layer");
        s.execute("edit.redo", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::EMPTY), "{depth}-bit redo New Layer");
        s.execute("layer.new.group", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::EMPTY), "{depth}-bit new group");
        // Inside a group too.
        let child = s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap();
        let g = s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.select", json!({"layer": child})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::EMPTY), "{depth}-bit new layer in a group");
        assert!(doc(&s).layer(LayerId(g)).and_then(Layer::children).is_some_and(|c| c.len() == 2));
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::EMPTY));
        // Undoing a step that painted still reports that area, not nothing.
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        s.execute("layer.translate", json!({"dx": 5, "dy": 0})).unwrap();
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(damage(&s), Some(Rect::new(10, 10, 25, 20)));
    }
}

#[test]
fn new_layers_that_change_clipping_recomposite_everything() {
    let mut s = session(8);
    let base = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    let clipped = rect_layer(&mut s, Rect::new(0, 0, 100, 80));
    s.edit("green", |doc, _| {
        doc.layer_mut(clipped).unwrap().surface_mut().unwrap().fill_rect(Rect::new(0, 0, 100, 80), &[0.0, 1.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.setProps", json!({"layer": clipped.0, "clipped": true})).unwrap();
    // New Layer between a clipping base and its clipped layer joins their clip group (#2203),
    // so it draws nothing; an empty layer there that stayed unclipped would become their base.
    s.execute("layer.select", json!({"layer": base.0})).unwrap();
    let shown = photocraft_compose::render(doc(&s), doc(&s).bounds());
    let before = doc(&s).clone();
    s.execute("layer.new.layer", json!({})).unwrap();
    assert_eq!(damage(&s), Some(Rect::EMPTY));
    assert_eq!(photocraft_compose::render(doc(&s), doc(&s).bounds()), shown);
    let mut split = before.clone();
    split.insert_above(Some(base), Layer::raster("split", split.pixel_format()));
    assert_ne!(photocraft_compose::render(&split, split.bounds()), shown);
    assert_eq!(step_damage(&before, &split), None);
    assert_eq!(step_damage(&split, &before), None);
    s.execute("edit.undo", json!({})).unwrap();
    // A step that adds a layer with pixels (Layer via Copy, paste…) changes where it draws.
    let before = doc(&s).clone();
    let mut after = before.clone();
    let mut l = Layer::raster("painted", after.pixel_format());
    l.surface_mut().unwrap().fill_rect(Rect::new(1, 1, 2, 2), &[0.0, 1.0, 0.0, 1.0]);
    after.insert_above(None, l);
    assert_eq!(step_damage(&before, &after), Some(Rect::new(1, 1, 2, 2)));
    assert_eq!(step_damage(&after, &before), Some(Rect::new(1, 1, 2, 2)));
    // Unless it becomes the base of clipped layers above it.
    let mut based = before.clone();
    let mut l = Layer::raster("base", based.pixel_format());
    l.surface_mut().unwrap().fill_rect(Rect::new(1, 1, 2, 2), &[0.0, 1.0, 0.0, 1.0]);
    let under = based.layers.iter().position(|l| l.id == clipped).unwrap();
    based.layers.insert(under, l);
    assert_eq!(step_damage(&before, &based), None);
    assert_eq!(step_damage(&based, &before), None);
    // An adjustment reaches every pixel below it: here the Background, the canvas.
    let mut adjusted = before.clone();
    adjusted.insert_above(None, Layer::new("inv", LayerContent::Adjustment(photocraft_doc::Adjustment::Invert)));
    assert_eq!(step_damage(&before, &adjusted), Some(before.bounds()));
    assert_eq!(step_damage(&adjusted, &before), Some(before.bounds()));
    // Empty layers draw nothing, in any blend mode.
    let mut styled = before.clone();
    let mut l = Layer::raster("styled", styled.pixel_format());
    l.blend = photocraft_doc::BlendMode::Multiply;
    styled.insert_above(None, l);
    assert_eq!(step_damage(&before, &styled), Some(Rect::EMPTY));
    let mut plain = before.clone();
    plain.insert_above(None, Layer::raster("plain", plain.pixel_format()));
    assert_eq!(step_damage(&before, &plain), Some(Rect::EMPTY));
    assert_eq!(step_damage(&plain, &before), Some(Rect::EMPTY));
}

/// #6535: hiding or showing an adjustment clipped to a layer recomposites only that base's
/// area, also on undo and redo and inside a group, and recompositing just that area gives
/// the same canvas as a full recomposite.
#[test]
fn toggling_a_clipped_adjustment_damages_only_its_base() {
    let all = |s: &Session| photocraft_compose::render(doc(s), doc(s).bounds());
    // Recomposite only the reported damage over the previous canvas, as the view does.
    let patched = |s: &Session, prev: &photocraft_compose::Buffer| {
        let r = damage(s).expect("bounded damage");
        let mut out = prev.clone();
        if r.is_empty() {
            return out;
        }
        let part = photocraft_compose::render(doc(s), r);
        let w = out.rect.width() as usize;
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let i = (y - out.rect.y0) as usize * w + (x - out.rect.x0) as usize;
                let k = (y - r.y0) as usize * r.width() as usize + (x - r.x0) as usize;
                out.px[i] = part.px[k];
            }
        }
        out
    };
    for grouped in [false, true] {
        let mut s = session(16);
        let base_rect = Rect::new(10, 10, 30, 25);
        let base = rect_layer(&mut s, base_rect);
        let adj = LayerId(s.execute("layer.newAdjustmentLayer.invert", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.createClippingMask", json!({"layer": adj.0})).unwrap();
        assert!(doc(&s).layer(adj).unwrap().clipped);
        if grouped {
            s.execute("layer.select", json!({"layer": base.0})).unwrap();
            s.execute("layer.select", json!({"layer": adj.0, "mode": "toggle"})).unwrap();
            s.execute("layer.groupLayers", json!({})).unwrap();
            assert!(doc(&s).path_of(adj).unwrap().len() == 2, "the pair sits in a group");
        }
        let shown = all(&s);
        s.execute("layer.hideLayers", json!({"layer": adj.0})).unwrap();
        assert!(!doc(&s).layer(adj).unwrap().visible);
        assert_eq!(damage(&s), Some(base_rect), "grouped: {grouped}");
        let hidden = all(&s);
        assert_ne!(hidden, shown);
        assert_eq!(patched(&s, &shown), hidden);
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(damage(&s), Some(base_rect));
        assert_eq!(patched(&s, &hidden), shown);
        s.execute("edit.redo", json!({})).unwrap();
        assert_eq!(damage(&s), Some(base_rect));
        assert_eq!(patched(&s, &shown), hidden);
        s.execute("layer.showLayers", json!({"layer": adj.0})).unwrap();
        assert_eq!(damage(&s), Some(base_rect));
        assert_eq!(patched(&s, &hidden), shown);
        // layer.setProps reports its own damage.
        s.execute("layer.setProps", json!({"layer": adj.0, "visible": false})).unwrap();
        assert_eq!(damage(&s), Some(base_rect));
        assert_eq!(patched(&s, &shown), hidden);
        // Unclipped over the Background, the adjustment still reaches the whole canvas.
        s.execute("layer.setProps", json!({"layer": adj.0, "visible": true})).unwrap();
        s.execute("layer.releaseClippingMask", json!({"layer": adj.0})).unwrap();
        s.execute("layer.hideLayers", json!({"layer": adj.0})).unwrap();
        assert_eq!(damage(&s), Some(doc(&s).bounds()));
    }
}

/// #6535: hiding a clipped adjustment inside a pass-through group that is itself a clip base
/// can switch the group between isolated and pass-through rendering, so the step damages the
/// whole group, on undo, redo and when the adjustment is deleted too.
#[test]
fn clipped_adjustment_in_pass_through_clip_base_damages_its_group() {
    use photocraft_doc::{Adjustment, BlendMode};
    let solid = |name: &str, r: Rect, blend: BlendMode| {
        let mut l = Layer::raster(name, PixelFormat::RGBA8);
        l.surface_mut().unwrap().fill_rect(r, &[0.5, 0.5, 0.5, 1.0]);
        l.blend = blend;
        l
    };
    let mut before = Document::with_background(
        "t",
        photocraft_geom::Size::new(10, 8),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_color::Color::WHITE,
    );
    before.layers.push(solid("bg", before.bounds(), BlendMode::Normal));
    let mut a = Layer::new("A", LayerContent::Adjustment(Adjustment::Invert));
    a.clipped = true;
    let mut g = Layer::group("G", vec![solid("P", Rect::new(2, 1, 4, 3), BlendMode::Normal), a, solid("Q", Rect::new(6, 4, 8, 6), BlendMode::Multiply)]);
    g.blend = BlendMode::PassThrough;
    before.layers.push(g);
    let mut x = solid("X", Rect::new(2, 1, 3, 2), BlendMode::Normal);
    x.clipped = true;
    before.layers.push(x);
    let mut after = before.clone();
    let LayerContent::Group(g) = &mut after.layers[2].content else { panic!("group") };
    g.children[1].visible = false;
    let group = Some(Rect::new(2, 1, 8, 6));
    assert_eq!(step_damage(&before, &after), group);
    assert_eq!(step_damage(&after, &before), group);
    let mut deleted = before.clone();
    let LayerContent::Group(g) = &mut deleted.layers[2].content else { panic!("group") };
    g.children.remove(1);
    assert_eq!(step_damage(&before, &deleted), group);
    // Without the layer clipped to the group it stays pass-through: just A's base.
    before.layers.truncate(3);
    after.layers.truncate(3);
    assert_eq!(step_damage(&before, &after), Some(Rect::new(2, 1, 4, 3)));
}

/// #9329: hiding the last visible unclipped adjustment in a pass-through group that is a clip
/// base switches the group from isolated to pass-through rendering, which agrees with the old
/// pixels outside the layers beneath only up to float rounding, so it damages the group too.
#[test]
fn unclipped_adjustment_in_pass_through_clip_base_damages_its_group() {
    use photocraft_doc::{Adjustment, BlendMode};
    let solid = |name: &str, r: Rect, blend: BlendMode| {
        let mut l = Layer::raster(name, PixelFormat::RGBA8);
        l.surface_mut().unwrap().fill_rect(r, &[0.5, 0.3, 0.7, 0.6]);
        l.blend = blend;
        l
    };
    let mut before = Document::with_background(
        "t",
        photocraft_geom::Size::new(10, 8),
        photocraft_doc::ColorMode::Rgb,
        photocraft_doc::SampleType::U8,
        photocraft_color::Color::WHITE,
    );
    before.layers.clear();
    before.layers.push(solid("bg", Rect::new(0, 0, 2, 2), BlendMode::Normal));
    let a = Layer::new("A", LayerContent::Adjustment(Adjustment::Invert));
    let mut g = Layer::group("G", vec![solid("P", Rect::new(2, 1, 4, 3), BlendMode::Normal), a, solid("Q", Rect::new(6, 4, 8, 6), BlendMode::Multiply)]);
    g.blend = BlendMode::PassThrough;
    before.layers.push(g);
    let mut x = solid("X", Rect::new(2, 1, 7, 5), BlendMode::Normal);
    x.clipped = true;
    before.layers.push(x);
    let mut after = before.clone();
    let LayerContent::Group(g) = &mut after.layers[1].content else { panic!("group") };
    g.children[1].visible = false;
    // The layers beneath A (0..4 × 0..3) and the group (2..8 × 1..6).
    let r = Rect::new(0, 0, 8, 6);
    assert_eq!(step_damage(&before, &after), Some(r));
    assert_eq!(step_damage(&after, &before), Some(r));
    assert!(unchanged_outside(&before, &after, r));
    // Without the layer clipped to the group it stays pass-through: just the layers beneath.
    before.layers.truncate(2);
    after.layers.truncate(2);
    assert_eq!(step_damage(&before, &after), Some(Rect::new(0, 0, 4, 3)));
    assert!(unchanged_outside(&before, &after, Rect::new(0, 0, 4, 3)));
}

/// #2883 (P8/P9): a duplicate shares the source's tiles (no pixel copy) and recomposites only
/// where it draws; undo brings back exactly the old pixels. A copy that becomes the clipping
/// base of the layers above still recomposites everything.
#[test]
fn duplicate_shares_tiles_and_damages_only_the_copy() {
    let render = |s: &Session| photocraft_compose::render(doc(s), doc(s).bounds());
    let tiles =
        |s: &Session, id: LayerId| doc(s).layer(id).unwrap().surface().unwrap().tiles().map(|(c, t)| (*c, std::sync::Arc::as_ptr(t))).collect::<Vec<_>>();
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
        s.execute("layer.setProps", json!({"layer": a.0, "opacity": 0.5})).unwrap();
        let shown = render(&s);
        let copy = LayerId(s.execute("layer.duplicate", json!({"layer": a.0})).unwrap()["layer"].as_u64().unwrap());
        assert_eq!(damage(&s), Some(Rect::new(10, 10, 20, 20)), "{depth}-bit: only where the copy draws");
        assert!(!tiles(&s, a).is_empty());
        assert_eq!(tiles(&s, copy), tiles(&s, a), "{depth}-bit: the copy shares the source's tiles");
        let now = render(&s);
        assert_ne!(now, shown, "the half-transparent copy darkens its area");
        let w = shown.rect.width() as usize;
        for (i, (p, q)) in shown.px.iter().zip(&now.px).enumerate() {
            if !Rect::new(10, 10, 20, 20).contains((i % w) as i32, (i / w) as i32) {
                assert_eq!(p, q, "{depth}-bit: pixel {i} outside the damage changed");
            }
        }
        s.execute("edit.undo", json!({})).unwrap();
        assert!(doc(&s).layer(copy).is_none());
        assert_eq!(render(&s), shown);
        // A clipping base's copy goes between it and its clipped layer and becomes their base.
        let clipped = rect_layer(&mut s, Rect::new(0, 0, 50, 50));
        s.execute("layer.setProps", json!({"layer": clipped.0, "clipped": true})).unwrap();
        s.execute("layer.duplicate", json!({"layer": a.0})).unwrap();
        assert_eq!(damage(&s), None, "{depth}-bit: a new clipping base");
    }
}

/// The composite of `after` equals `before`'s outside `damage`.
fn unchanged_outside(before: &Document, after: &Document, damage: Rect) -> bool {
    let (x, y) = (photocraft_compose::render(before, before.bounds()), photocraft_compose::render(after, after.bounds()));
    let w = before.bounds().width() as i32;
    x.px.iter().zip(&y.px).enumerate().all(|(i, (p, q))| p == q || damage.contains(i as i32 % w, i as i32 / w))
}

/// Duplicate (one layer or several), paste and delete, and their undo and redo, recomposite
/// only where the layers draw; undoing a duplicate used to recomposite the whole document.
#[test]
fn duplicate_paste_and_delete_report_where_the_layer_draws() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    let full = doc(&s).bounds();
    let step = |s: &mut Session, id: &str, p: serde_json::Value| {
        let before = doc(s).clone();
        s.execute(id, p).unwrap();
        let d = damage(s).unwrap_or_else(|| panic!("{id}: unbounded damage"));
        assert!(d.width() < full.width(), "{id}: {d:?}");
        assert!(unchanged_outside(&before, doc(s), d), "{id}: pixels changed outside {d:?}");
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(damage(s), Some(d), "undo {id}");
        s.execute("edit.redo", json!({})).unwrap();
        assert_eq!(damage(s), Some(d), "redo {id}");
    };
    step(&mut s, "layer.duplicate", json!({"layer": a.0}));
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("select.rect", json!({"x": 12, "y": 12, "width": 4, "height": 4})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    step(&mut s, "edit.paste", json!({}));
    // Duplicating several selected layers reports where the copies draw, too.
    let b = rect_layer(&mut s, Rect::new(30, 30, 40, 40));
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": b.0, "mode": "add"})).unwrap();
    step(&mut s, "layer.duplicate", json!({}));
    assert_eq!(damage(&s), Some(Rect::new(10, 10, 40, 40)), "both copies, nothing else");
    step(&mut s, "layer.delete", json!({"layer": a.0}));
}

#[test]
fn the_move_preview_matches_the_move() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    let before = s.active().unwrap().doc.clone();
    let ids = move_targets(&before, &[a]);
    let shown = moved(&before, &ids, 7, 4).unwrap();
    s.execute("layer.translate", json!({"layer": a.0, "dx": 7, "dy": 4})).unwrap();
    assert_eq!(layer_bounds(shown.layer(a).unwrap()), Some(bounds(&s, a)));
    // Locked layers don't move in the preview either.
    let mut locked = (*before).clone();
    locked.layer_mut(a).unwrap().locks.position = true;
    assert!(moved(&locked, &ids, 1, 1).is_err());
    assert!(moved(&before, &[LayerId(u64::MAX)], 1, 1).is_err());
}

#[test]
fn move_stroked_shape_across_canvas_edge_matches_fresh_render() {
    let mut s = session(8);
    let id = LayerId(
        s.execute("shape.create", json!({"kind": "rect", "rect": [10, 10, 30, 30], "stroke": {"width": 4, "color": "#ff0000"}})).unwrap()["layer"]
            .as_u64()
            .unwrap(),
    );
    let before = doc(&s).clone();
    let ids = move_targets(&before, &[id]);

    // Drag the stroked shape across the left canvas boundary:
    let moved_doc = moved(&before, &ids, -25, 0).unwrap();
    let moved_layer = moved_doc.layer(id).unwrap();
    let LayerContent::Shape(sh) = &moved_layer.content else { panic!("not a shape") };
    let cached = sh.cache.as_ref().expect("cached render");

    let mut fresh_sh = sh.clone();
    crate::vector_cmds::refresh_shape(&moved_doc, &mut fresh_sh);
    let fresh = fresh_sh.cache.as_ref().expect("fresh render");

    assert_eq!(cached, fresh, "dragged shape cached render must match fresh render across canvas edge");

    // Drag it back inside the canvas:
    let moved_back = moved(&moved_doc, &ids, 30, 0).unwrap();
    let back_layer = moved_back.layer(id).unwrap();
    let LayerContent::Shape(back_sh) = &back_layer.content else { panic!("not a shape") };
    let back_cached = back_sh.cache.as_ref().expect("cached render");

    let mut fresh_back = back_sh.clone();
    crate::vector_cmds::refresh_shape(&moved_back, &mut fresh_back);
    let fresh_back_render = fresh_back.cache.as_ref().expect("fresh render");

    assert_eq!(back_cached, fresh_back_render, "cached render must match fresh render when dragged back");
}

fn select_all(s: &mut Session, ids: &[LayerId]) {
    s.execute("layer.select", json!({"layer": ids[0].0})).unwrap();
    for id in &ids[1..] {
        s.execute("layer.select", json!({"layer": id.0, "mode": "toggle"})).unwrap();
    }
}

#[test]
fn toggle_and_range_selection() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let c = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let d = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    assert_eq!(sel(&s), vec![d]);
    s.execute("layer.select", json!({"layer": b.0, "mode": "toggle"})).unwrap();
    assert_eq!(sel(&s), vec![b, d]);
    assert_eq!(s.active().unwrap().active_layer, Some(b));
    // Toggling the active layer off hands "active" to a remaining member.
    s.execute("layer.select", json!({"layer": b.0, "mode": "toggle"})).unwrap();
    assert_eq!(sel(&s), vec![d]);
    assert_eq!(s.active().unwrap().active_layer, Some(d));
    // The last selected layer can't be toggled off.
    s.execute("layer.select", json!({"layer": d.0, "mode": "toggle"})).unwrap();
    assert_eq!(sel(&s), vec![d]);
    // Range from the anchor (a) to c.
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": c.0, "mode": "range"})).unwrap();
    assert_eq!(sel(&s), vec![a, b, c]);
    // A second ⇧-click re-ranges from the same anchor.
    s.execute("layer.select", json!({"layer": b.0, "mode": "range"})).unwrap();
    assert_eq!(sel(&s), vec![a, b]);
    assert!(s.execute("layer.select", json!({"layer": b.0, "mode": "bogus"})).is_err());
    // Selection changes are not edits.
    let history = s.active().unwrap().history.entries().len();
    s.execute("select.allLayers", json!({})).unwrap();
    assert_eq!(sel(&s), vec![a, b, c, d], "Select All Layers skips the locked Background");
    s.execute("select.deselectLayers", json!({})).unwrap();
    assert!(sel(&s).is_empty());
    assert_eq!(s.active().unwrap().history.entries().len(), history);
    // Nothing selected: a no-op, not an error (#2457).
    s.execute("select.deselectLayers", json!({})).unwrap();
    assert_eq!(s.active().unwrap().history.entries().len(), history);
    // An explicit layer needs no active layer.
    s.execute("layer.hideLayers", json!({"layer": a.0})).unwrap();
    assert!(!s.active().unwrap().doc.layer(a).unwrap().visible);
    s.execute("layer.renameLayer", json!({"layer": a.0, "name": "x"})).unwrap();
    assert_eq!(s.active().unwrap().doc.layer(a).unwrap().name, "x");
    s.execute("layer.showLayers", json!({"layer": a.0})).unwrap();
    assert!(s.active().unwrap().doc.layer(a).unwrap().visible);
    assert!(s.execute("layer.hideLayers", json!({"layer": u64::MAX})).is_err());
    assert!(s.execute("layer.hideLayers", json!({})).is_err());
    assert!(!s.is_enabled("layer.align.topEdges"));
}

#[test]
fn find_layers_by_name() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    s.execute("layer.renameLayer", json!({"layer": a.0, "name": "Sky photo"})).unwrap();
    s.execute("layer.renameLayer", json!({"layer": b.0, "name": "Photo of sea"})).unwrap();
    assert_eq!(doc(&s).layer(a).unwrap().name, "Sky photo");
    // #10884: Find Layers filters the Layers panel by Name and leaves the selection alone.
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    let r = s.execute("select.findLayers", json!({"name": " PHOTO "})).unwrap();
    assert_eq!(r["selected"], json!([a.0, b.0]), "the matching layers, trimmed and ignoring case");
    assert_eq!(r["layerFilter"], json!({"by": "name", "name": " PHOTO "}), "the app sets the Name text as given");
    assert_eq!(s.active().unwrap().selected_layers(), [a], "the selection is unchanged");
    let r = s.execute("select.findLayers", json!({"name": "nothing"})).unwrap();
    assert_eq!(r["selected"], json!([]), "no match lists nothing and is no error");
    let all: Vec<u64> = doc(&s).walk().into_iter().map(|(_, _, l)| l.id.0).collect();
    for blank in ["", "  "] {
        let r = s.execute("select.findLayers", json!({"name": blank})).unwrap();
        assert_eq!(r["selected"], json!(all), "a blank name filters nothing, as in the panel: {blank:?}");
    }
    let r = s.execute("select.findLayers", json!({})).unwrap();
    assert_eq!((&r["selected"], &r["layerFilter"]), (&json!([]), &json!({"by": "name"})), "without a name it only switches to Name");
    assert_eq!(s.active().unwrap().selected_layers(), [a]);
    assert!(s.execute("select.findLayers", json!({"name": 3})).is_err());
    assert!(s.execute("layer.renameLayer", json!({})).is_err());
}

#[test]
fn rename_layer_keeps_surrounding_spaces() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    s.execute("layer.renameLayer", json!({"layer": a.0, "name": " black skin bw "})).unwrap();
    assert_eq!(doc(&s).layer(a).unwrap().name, " black skin bw ");
    assert!(s.execute("layer.renameLayer", json!({"layer": a.0, "name": "   "})).is_err());
    assert_eq!(doc(&s).layer(a).unwrap().name, " black skin bw ");
}

#[test]
fn align_each_edge() {
    for depth in [8, 16, 32] {
        let cases: [(&str, [Rect; 2]); 6] = [
            ("topEdges", [Rect::new(10, 5, 20, 15), Rect::new(40, 5, 50, 25)]),
            ("bottomEdges", [Rect::new(10, 20, 20, 30), Rect::new(40, 10, 50, 30)]),
            // Union 5..30: centre 17.5; half-pixel offsets round towards the bottom (#18282).
            ("verticalCenters", [Rect::new(10, 13, 20, 23), Rect::new(40, 8, 50, 28)]),
            ("leftEdges", [Rect::new(10, 5, 20, 15), Rect::new(10, 10, 50, 30)]),
            ("rightEdges", [Rect::new(40, 5, 50, 15), Rect::new(10, 10, 50, 30)]),
            ("horizontalCenters", [Rect::new(25, 5, 35, 15), Rect::new(10, 10, 50, 30)]),
        ];
        for (kind, want) in cases {
            let mut s = session(depth);
            let a = rect_layer(&mut s, Rect::new(10, 5, 20, 15));
            let b = rect_layer(&mut s, Rect::new(40, 10, 50, 30));
            // For the horizontal cases make b wide so it defines the target bounds.
            if !matches!(kind, "topEdges" | "bottomEdges" | "verticalCenters") {
                s.edit("wide", |doc, _| {
                    doc.layer_mut(b).unwrap().surface_mut().unwrap().fill_rect(Rect::new(10, 10, 50, 30), &[0.0, 1.0, 0.0, 1.0]);
                    Ok(())
                })
                .unwrap();
            }
            select_all(&mut s, &[a, b]);
            s.execute(&format!("layer.align.{kind}"), json!({})).unwrap();
            assert_eq!([bounds(&s, a), bounds(&s, b)], want, "{kind} at {depth}-bit");
            // Pixels moved, not just bounds.
            let r = want[0];
            assert_eq!(doc(&s).layer(a).unwrap().surface().unwrap().pixel(r.x0, r.y0)[..4], [1.0, 0.0, 0.0, 1.0]);
            // One undo restores the original positions.
            s.undo();
            assert_eq!(bounds(&s, a), Rect::new(10, 5, 20, 15));
        }
    }
}

/// #8660: a shape partly off the canvas aligns by everything it draws, not the part on the
/// canvas, so one click aligns the layers and a second moves nothing.
#[test]
fn align_uses_a_shape_layers_full_extent_off_the_canvas() {
    let mut s = session(8);
    let drawn = |s: &Session, id: LayerId| align_bounds(doc(s).layer(id).unwrap(), doc(s).bounds(), SampleType::U8).unwrap();
    let shape = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [-20, 10, 40, 20], "fill": "#ff0000"})).unwrap()["layer"].as_u64().unwrap());
    let measured = align_bounds(doc(&s).layer(shape).unwrap(), doc(&s).bounds(), SampleType::U8);
    assert_eq!(measured, Some(Rect::new(-20, 10, 20, 30)), "Align: the shape's own extent, not the canvas-clipped render");
    // Everything else keeps the cheap measure of the cached render (no re-render per layer).
    assert_eq!(bounds(&s, shape), Rect::new(0, 10, 20, 30), "layer_bounds: the cache, clipped to the canvas");
    let pixels = rect_layer(&mut s, Rect::new(30, 40, 60, 50));
    select_all(&mut s, &[shape, pixels]);
    s.execute("layer.align.leftEdges", json!({})).unwrap();
    assert_eq!(bounds(&s, pixels), Rect::new(-20, 40, 10, 50));
    assert_eq!(drawn(&s, shape), Rect::new(-20, 10, 20, 30));
    s.execute("layer.align.leftEdges", json!({})).unwrap();
    assert_eq!(bounds(&s, pixels), Rect::new(-20, 40, 10, 50), "a second click moves nothing");
    // Centred: the union is -20..20 wide on the shape's side and 30 px for the pixel layer.
    s.execute("layer.align.horizontalCenters", json!({})).unwrap();
    assert_eq!(drawn(&s, shape), Rect::new(-20, 10, 20, 30));
    assert_eq!(bounds(&s, pixels), Rect::new(-15, 40, 15, 50));
    // A feathered shape is measured by its soft edge too, which reaches past the path.
    let soft = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [-20, 50, 40, 20], "fill": "#00ff00"})).unwrap()["layer"].as_u64().unwrap());
    s.edit("feather", |doc, _| {
        if let Some(LayerContent::Shape(sh)) = doc.layer_mut(soft).map(|l| &mut l.content) {
            sh.feather = 4.0;
        }
        Ok(())
    })
    .unwrap();
    // Measured as Align does, in the document's frame: the feather off the canvas still counts.
    let b = drawn(&s, soft);
    assert!(b.x0 < -20 && b.x1 > 20 && b.y0 < 50 && b.y1 > 70, "{b:?}");
    // A fill that shows everywhere keeps the canvas-clipped measure.
    s.edit("invert", |doc, _| {
        if let Some(LayerContent::Shape(sh)) = doc.layer_mut(soft).map(|l| &mut l.content) {
            sh.feather = 0.0;
            sh.path.inverted = true;
        }
        Ok(())
    })
    .unwrap();
    let LayerContent::Shape(sh) = &doc(&s).layer(soft).unwrap().content else { panic!("shape") };
    assert_eq!(shape_pixel_bounds(sh, doc(&s).bounds(), SampleType::U8), None);
    // Without a cached render yet, such a fill still measures as the canvas, not as empty.
    let mut uncached = doc(&s).layer(soft).unwrap().clone();
    if let LayerContent::Shape(sh) = &mut uncached.content {
        sh.cache = None;
    }
    assert_eq!(align_bounds(&uncached, doc(&s).bounds(), SampleType::U8), Some(doc(&s).bounds()));
}

/// Review of #8779: shape extents are measured at the document's own alpha precision. A faint
/// stroke (0.001 opacity) is stored by a 16-bit or float document, so it counts in the extent
/// and Align moves the opaque body as the document draws it; an 8-bit document stores it as
/// nothing, so it does not widen the measure.
#[test]
fn align_bounds_follow_the_documents_alpha_precision() {
    for (depth, sample, expected) in [
        (8, SampleType::U8, Rect::new(60, 60, 120, 120)),
        (16, SampleType::U16, Rect::new(50, 50, 130, 130)),
        (32, SampleType::F32, Rect::new(50, 50, 130, 130)),
    ] {
        let mut s = session(depth);
        let id = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [60, 60, 60, 60], "fill": "#000000"})).unwrap()["layer"].as_u64().unwrap());
        s.edit("faint stroke", |doc, _| {
            if let Some(LayerContent::Shape(sh)) = doc.layer_mut(id).map(|l| &mut l.content) {
                sh.stroke = Some(photocraft_doc::ShapeStroke { width: 20.0, opacity: 0.001, ..Default::default() });
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(doc(&s).pixel_format().sample, sample);
        let LayerContent::Shape(sh) = &doc(&s).layer(id).unwrap().content else { panic!("shape") };
        assert_eq!(shape_pixel_bounds(sh, doc(&s).bounds(), sample), Some(expected), "depth {depth}");
        assert_eq!(align_bounds(doc(&s).layer(id).unwrap(), doc(&s).bounds(), sample), Some(expected), "depth {depth}");
    }
}

#[test]
fn align_single_layer_to_selection() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
        assert!(s.is_enabled("layer.align.leftEdges"), "one layer aligns to the canvas");
        s.execute("select.rect", json!({"x": 50, "y": 40, "width": 30, "height": 30})).unwrap();
        assert!(s.is_enabled("layer.align.leftEdges"));
        s.execute("layer.align.rightEdges", json!({})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(70, 10, 80, 20));
        s.execute("layer.align.verticalCenters", json!({})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(70, 50, 80, 60));
        s.execute("layer.align.topEdges", json!({"to": "canvas"})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(70, 0, 80, 10));
    }
}

#[test]
fn align_single_layer_to_canvas() {
    // Photoshop: a single selected layer with no active selection aligns to the canvas.
    let mut s = session(8); // 100 x 80
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20)); // 10 x 10
    assert!(s.is_enabled("layer.align.horizontalCenters"));
    s.execute("layer.align.horizontalCenters", json!({})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(45, 10, 55, 20), "centred on the 100px-wide canvas");
    s.execute("layer.align.verticalCenters", json!({})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(45, 35, 55, 45), "centred on the 80px-tall canvas");
    s.execute("layer.align.leftEdges", json!({})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(0, 35, 10, 45), "left edge to the canvas");
}

#[test]
fn distribute_uneven_layers() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
        let b = rect_layer(&mut s, Rect::new(12, 0, 32, 10)); // 20 wide
        let c = rect_layer(&mut s, Rect::new(70, 0, 100, 10)); // 30 wide
        select_all(&mut s, &[a, b, c]);
        // Undo targets the layers its state had when it was created (#495): reselect.
        assert!(s.is_enabled("layer.distribute.leftEdges"));
        s.execute("layer.distribute.leftEdges", json!({})).unwrap();
        assert_eq!(bounds(&s, b), Rect::new(35, 0, 55, 10), "left edges 0, 35, 70");
        s.undo();
        select_all(&mut s, &[a, b, c]);
        s.execute("layer.distribute.horizontalCenters", json!({})).unwrap();
        // centres 5 and 85 → middle centre 45
        assert_eq!(bounds(&s, b), Rect::new(35, 0, 55, 10));
        s.undo();
        select_all(&mut s, &[a, b, c]);
        s.execute("layer.distribute.rightEdges", json!({})).unwrap();
        // right edges 10 and 100 → 55
        assert_eq!(bounds(&s, b), Rect::new(35, 0, 55, 10));
        s.undo();
        select_all(&mut s, &[a, b, c]);
        s.execute("layer.distribute.horizontally", json!({})).unwrap();
        // span 100, widths 60 → gaps of 20: b at 30..50
        assert_eq!(bounds(&s, b), Rect::new(30, 0, 50, 10));
        assert_eq!(bounds(&s, a), Rect::new(0, 0, 10, 10));
        assert_eq!(bounds(&s, c), Rect::new(70, 0, 100, 10));
        s.undo();
        assert_eq!(bounds(&s, b), Rect::new(12, 0, 32, 10));
    }
    // Vertical: tall layers with uneven heights.
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
    let b = rect_layer(&mut s, Rect::new(0, 50, 10, 54));
    let c = rect_layer(&mut s, Rect::new(0, 60, 10, 80));
    select_all(&mut s, &[a, b, c]);
    s.execute("layer.distribute.vertically", json!({})).unwrap();
    // span 80, heights 34 → gaps 23: b at 33..37
    assert_eq!(bounds(&s, b), Rect::new(0, 33, 10, 37));
    s.undo();
    select_all(&mut s, &[a, b, c]);
    s.execute("layer.distribute.topEdges", json!({})).unwrap();
    assert_eq!(bounds(&s, b), Rect::new(0, 30, 10, 34));
    s.undo();
    select_all(&mut s, &[a, b, c]);
    s.execute("layer.distribute.bottomEdges", json!({})).unwrap();
    assert_eq!(bounds(&s, b), Rect::new(0, 41, 10, 45));
    s.undo();
    select_all(&mut s, &[a, b, c]);
    s.execute("layer.distribute.verticalCenters", json!({})).unwrap();
    // centres 5 and 70 → 37.5, b is 4 tall → top 35.5 → rounds to 36 (35 for ties down)
    let y0 = bounds(&s, b).y0;
    assert!((35..=36).contains(&y0), "{y0}");
    // Two layers can't be distributed.
    select_all(&mut s, &[a, b]);
    assert!(!s.is_enabled("layer.distribute.leftEdges"));
}

#[test]
fn merge_keeps_pixels_outside_the_canvas() {
    // #5067: the merged layer was cropped to the 100x80 canvas.
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(-30, -20, 10, 10));
    let b = rect_layer(&mut s, Rect::new(90, 70, 140, 120));
    select_all(&mut s, &[a, b]);
    let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    let ml = doc(&s).layer(m).unwrap();
    assert_eq!(layer_bounds(ml).unwrap(), Rect::new(-30, -20, 140, 120));
    assert_eq!(ml.surface().unwrap().pixel(-10, -5)[3], 1.0);
    assert_eq!(ml.surface().unwrap().pixel(130, 110)[3], 1.0);
}

#[test]
fn merge_down_and_merge_group_keep_pixels_outside_the_canvas() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(-30, -20, 10, 10));
    let b = rect_layer(&mut s, Rect::new(90, 70, 140, 120));
    s.execute("layer.mergeDown", json!({"layer": b.0})).unwrap();
    assert_eq!(layer_bounds(doc(&s).layer(a).unwrap()).unwrap(), Rect::new(-30, -20, 140, 120));

    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(-30, -20, 10, 10));
    let b = rect_layer(&mut s, Rect::new(90, 70, 140, 120));
    select_all(&mut s, &[a, b]);
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.mergeGroup", json!({"layer": g.0})).unwrap();
    assert_eq!(layer_bounds(doc(&s).layer(g).unwrap()).unwrap(), Rect::new(-30, -20, 140, 120));
}

#[test]
fn merge_selected_into_top_most() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
        let b = rect_layer(&mut s, Rect::new(20, 0, 30, 10));
        let c = rect_layer(&mut s, Rect::new(40, 0, 50, 10));
        s.execute("layer.renameLayer", json!({"layer": c.0, "name": "Top"})).unwrap();
        select_all(&mut s, &[a, c]);
        let before = doc(&s).layer_count();
        let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
        let d = doc(&s);
        assert_eq!(d.layer_count(), before - 1);
        let ml = d.layer(m).unwrap();
        assert_eq!(ml.name, "Top");
        assert_eq!(layer_bounds(ml).unwrap(), Rect::new(0, 0, 50, 10));
        assert_eq!(ml.surface().unwrap().pixel(5, 5)[..4], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(ml.surface().unwrap().pixel(25, 5)[3], 0.0, "b was not merged");
        assert!(d.layer(b).is_some() && d.layer(a).is_none());
        assert_eq!(d.layers.last().unwrap().id, m, "merged layer sits where the top-most was");
        assert_eq!(sel(&s), vec![m]);
        s.undo();
        assert_eq!(doc(&s).layer_count(), before);
        assert_eq!(sel(&s), vec![a, c], "undo selects the layers that were merged");
        // One layer selected: Merge Down.
        s.execute("layer.select", json!({"layer": c.0})).unwrap();
        s.execute("layer.mergeLayers", json!({})).unwrap();
        assert_eq!(doc(&s).layer_count(), before - 1);
    }
}

#[test]
fn merging_group_children_preserves_their_composite() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 12, 40, 42));
        let upper = rect_layer(&mut s, Rect::new(25, 20, 55, 50));
        select_all(&mut s, &[lower, upper]);
        let group = LayerId(s.execute("layer.groupLayers", json!({"name": "Merge test group"})).unwrap()["layer"].as_u64().unwrap());
        let doc_before = doc(&s);
        let expected = photocraft_compose::render(doc_before, doc_before.bounds());
        let children = doc_before.layer(group).unwrap().children().unwrap().iter().map(|layer| layer.id).collect::<Vec<_>>();

        select_all(&mut s, &children);
        s.execute("layer.mergeLayers", json!({})).unwrap();
        let doc_after = doc(&s);
        let actual = photocraft_compose::render(doc_after, doc_after.bounds());
        assert_eq!(actual, expected, "depth {depth}: group merge changed rendered pixels");
        assert_eq!(doc_after.layer(group).unwrap().children().unwrap().len(), 1);
    }
}

#[test]
fn merging_keeps_layer_effects_outside_the_pixels() {
    // A drop shadow reaches past the layer's pixels; the merge must render that far.
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
        let upper = rect_layer(&mut s, Rect::new(40, 20, 60, 40));
        s.execute("layer.layerStyle.dropShadow", json!({"layer": upper.0, "blend": "normal", "distance": 12, "size": 4})).unwrap();
        let before = photocraft_compose::render(doc(&s), doc(&s).bounds());
        select_all(&mut s, &[lower, upper]);
        s.execute("layer.mergeLayers", json!({})).unwrap();
        let after = photocraft_compose::render(doc(&s), doc(&s).bounds());
        let worst = before.px.iter().zip(&after.px).map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
        assert!(worst <= 1.5 / 255.0, "depth {depth}: merge layers dropped the shadow (off by {worst})");
    }
}

#[test]
fn merging_down_keeps_the_lower_layers_style_live_on_the_union() {
    // Merge Down over a styled layer keeps its style live, as in Photoshop, where it
    // re-composes over the merged pixels: the glow that only surrounded the lower layer now
    // surrounds the union of both layers' content.
    let probe = |s: &Session| {
        let d = doc(s);
        photocraft_compose::render(d, d.bounds()).get(75, 26)
    };
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
        let upper = rect_layer(&mut s, Rect::new(60, 20, 72, 32));
        s.execute("layer.layerStyle.outerGlow", json!({"layer": lower.0, "blend": "normal", "size": 6, "color": "#000000", "add": true})).unwrap();
        let before = probe(&s);
        assert!(before.iter().all(|v| *v > 0.9), "depth {depth}: the glow never reaches the probe before the merge: {before:?}");
        s.execute("layer.mergeDown", json!({"layer": upper.0})).unwrap();
        let merged = doc(&s).layer(lower).unwrap().clone();
        assert!(doc(&s).layer(upper).is_none());
        assert_eq!(merged.effects.items.len(), 1);
        assert!(merged.effects.items.iter().all(photocraft_doc::Effect::enabled), "the style stays live on the merged layer");
        let after = probe(&s);
        assert!(
            after.iter().take(3).zip(&before).all(|(a, b)| *a < *b - 0.03),
            "depth {depth}: the glow re-applies to the merged union: {before:?} -> {after:?}"
        );
    }
}

#[test]
fn merging_down_inherits_the_lower_layers_fill_opacity() {
    // Photoshop inherits the fill onto the merged layer (fixtures in PR #8750): merging onto a
    // Fill-0% lower layer keeps the union ink in the pixels but invisible, and only the live
    // style — re-rendered around the union — shows. The property is not reset to opaque.
    let ink = |s: &Session| {
        let d = doc(s);
        photocraft_compose::render(d, d.bounds()).get(66, 26)
    };
    let glow = |s: &Session| {
        let d = doc(s);
        photocraft_compose::render(d, d.bounds()).get(75, 26)
    };
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
        let upper = rect_layer(&mut s, Rect::new(60, 20, 72, 32));
        s.execute("layer.layerStyle.outerGlow", json!({"layer": lower.0, "blend": "normal", "size": 6, "color": "#000000", "add": true})).unwrap();
        s.edit("zero fill", |doc, _| {
            doc.layer_mut(lower).unwrap().fill_opacity = 0.0;
            Ok(())
        })
        .unwrap();
        let before_ink = ink(&s);
        let before_glow = glow(&s);
        s.execute("layer.mergeDown", json!({"layer": upper.0})).unwrap();
        let merged = doc(&s).layer(lower).unwrap().clone();
        assert_eq!(merged.fill_opacity, 0.0, "depth {depth}: the fill inherits onto the merged layer");
        assert_eq!(merged.effects.items.len(), 1, "depth {depth}: the style stays live");
        let after_ink = ink(&s);
        assert!(after_ink.iter().take(3).all(|v| *v > 0.9), "depth {depth}: the inherited zero fill hides the union ink: {before_ink:?} -> {after_ink:?}");
        let after_glow = glow(&s);
        assert!(
            after_glow.iter().take(3).zip(&before_glow).all(|(a, b)| *a < *b - 0.03),
            "depth {depth}: the glow re-renders around the invisible union: {before_glow:?} -> {after_glow:?}"
        );
    }
}

#[test]
fn merging_down_applies_the_inherited_fill_to_the_baked_ink() {
    // Observed in Photoshop (fixtures in PR #8750: each layer holds one opaque circle and one
    // painted at 50% brush opacity). Merge Down bakes the visible pixels — with the lower
    // layer's Fill already applied — onto the merged layer, and the merged layer inherits that
    // same Fill, so the lower content is attenuated twice: at Fill 50% the opaque circle lands
    // on a quarter (0.5 × 0.5) and the half-transparent one on an eighth, while the upper
    // circles stay at half and a quarter. At Fill 0% the lower ink is already empty when baked
    // and the rest leaves the composite through the inherited fill — as in the fixtures, where
    // the lower shape and its glow vanish; at Fill 100% the merge changes nothing visible.
    let alpha_at = |s: &Session, x: i32, y: i32| {
        let d = doc(s);
        photocraft_compose::render(d, d.bounds()).get(x, y)[3]
    };
    let alphas = |s: &Session| [alpha_at(s, 30, 30), alpha_at(s, 30, 80), alpha_at(s, 130, 30), alpha_at(s, 130, 80)];
    let close = |got: &[f32; 4], want: [f32; 4]| got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 0.01);
    let (all, top_only) = (Rect::new(10, 10, 150, 100), Rect::new(110, 10, 150, 100));
    // (Fill, alpha of [lower opaque, lower half, upper opaque, upper half] after the merge,
    //  the ink baked into the merged layer)
    let cases = [(1.0f32, [1.0, 0.5, 1.0, 0.5], all), (0.5, [0.25, 0.125, 0.5, 0.25], all), (0.0, [0.0; 4], top_only)];
    for (fill, after, baked) in cases {
        for depth in [8, 16, 32] {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 160, "height": 120, "depth": depth, "background": "transparent"})).unwrap();
            let lower = rect_layer(&mut s, Rect::new(10, 10, 50, 50));
            let upper = rect_layer(&mut s, Rect::new(110, 10, 150, 50));
            let half = |s: &mut Session, id: LayerId, r: Rect| {
                s.edit("half", |doc, _| {
                    doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(r, &[0.0, 0.0, 1.0, 0.5]);
                    Ok(())
                })
                .unwrap();
            };
            half(&mut s, lower, Rect::new(10, 60, 50, 100));
            half(&mut s, upper, Rect::new(110, 60, 150, 100));
            s.edit("fill", |doc, _| {
                doc.layer_mut(lower).unwrap().fill_opacity = fill;
                Ok(())
            })
            .unwrap();
            let before = alphas(&s);
            assert!(
                close(&before, [fill, fill * 0.5, 1.0, 0.5]),
                "depth {depth}, fill {fill}: the lower layer's own fill attenuates it once before the merge: {before:?}"
            );
            let layers_before = doc(&s).layer_count();
            s.execute("layer.mergeDown", json!({"layer": upper.0})).unwrap();
            let merged = doc(&s).layer(lower).unwrap().clone();
            assert!(doc(&s).layer(upper).is_none(), "depth {depth}, fill {fill}: the upper layer merged down");
            assert_eq!(doc(&s).layer_count(), layers_before - 1, "depth {depth}, fill {fill}: the merge took one layer");
            assert_eq!(merged.fill_opacity, fill, "depth {depth}, fill {fill}: the fill inherits onto the merged layer");
            assert_eq!(layer_bounds(&merged).unwrap(), baked, "depth {depth}, fill {fill}: the merge bakes the visible pixels of both layers");
            let got = alphas(&s);
            assert!(close(&got, after), "depth {depth}, fill {fill}: the inherited fill applies to the baked ink again: {got:?}, want {after:?}");
            s.undo();
            assert_eq!(doc(&s).layer_count(), layers_before, "depth {depth}, fill {fill}: undo brings both layers back");
            assert!(doc(&s).layer(upper).is_some(), "depth {depth}, fill {fill}: undo restores the upper layer");
            assert_eq!(doc(&s).layer(lower).unwrap().fill_opacity, fill, "depth {depth}, fill {fill}: undo restores the fill");
            assert!(close(&alphas(&s), before), "depth {depth}, fill {fill}: undo restores the composite");
        }
    }
}

#[test]
fn merging_selected_layers_bakes_the_bottom_layers_style_to_pixels() {
    // Observed in Photoshop (fixtures in PR #8750): ⌘E over a selection merges the selected
    // layers preserving the visible composite — the bottommost layer's style is baked into
    // the merged pixels and no longer carried as a live effect, so it keeps drawing only
    // around its own shape and never wraps the upper layers' content.
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
        let upper = rect_layer(&mut s, Rect::new(60, 20, 72, 32));
        s.execute("layer.layerStyle.outerGlow", json!({"layer": lower.0, "blend": "normal", "size": 6, "color": "#000000", "add": true})).unwrap();
        let before = photocraft_compose::render(doc(&s), doc(&s).bounds());
        select_all(&mut s, &[lower, upper]);
        let m = LayerId(s.execute("layer.mergeLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
        assert!(doc(&s).layer(m).unwrap().effects.items.is_empty(), "depth {depth}: Merge Layers drops the style");
        let after = photocraft_compose::render(doc(&s), doc(&s).bounds());
        let worst = before.px.iter().zip(&after.px).map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
        assert!(worst <= 1.5 / 255.0, "depth {depth}: Merge Layers preserves the visible composite (off by {worst})");
    }
}

#[test]
fn merging_down_inside_the_shaped_layer_is_a_pixel_match() {
    // With the upper layer fully inside the lower one's shape, the union is the same shape, so
    // a correct merge is a pixel-for-pixel match: the style is neither lost, nor applied
    // twice, and Global Light follows the document instead of `Document::new` defaults.
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 10, 60, 60));
        let upper = rect_layer(&mut s, Rect::new(25, 25, 45, 45));
        s.edit("light", |doc, _| {
            doc.global_light = photocraft_doc::GlobalLight { angle: 20.0, altitude: 40.0 };
            Ok(())
        })
        .unwrap();
        s.execute("layer.layerStyle.dropShadow", json!({"layer": lower.0, "blend": "normal", "useGlobalLight": true, "angle": 120, "distance": 5, "spread": 0, "size": 0, "opacity": 100, "color": "#000000"})).unwrap();
        let before = photocraft_compose::render(doc(&s), doc(&s).bounds());
        s.execute("layer.mergeDown", json!({"layer": upper.0})).unwrap();
        assert!(!doc(&s).layer(lower).unwrap().effects.items.is_empty());
        let after = photocraft_compose::render(doc(&s), doc(&s).bounds());
        let worst = before.px.iter().zip(&after.px).map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
        assert!(worst <= 1.5 / 255.0, "depth {depth}: merge down changed the composite (off by {worst})");
    }
}

#[test]
fn merging_a_group_down_preserves_the_composite() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let lower = rect_layer(&mut s, Rect::new(10, 12, 50, 52));
        let child_a = rect_layer(&mut s, Rect::new(24, 20, 64, 60));
        let child_b = rect_layer(&mut s, Rect::new(35, 28, 75, 68));
        select_all(&mut s, &[child_a, child_b]);
        let group = LayerId(s.execute("layer.groupLayers", json!({"name": "Merge down group"})).unwrap()["layer"].as_u64().unwrap());
        let doc_before = doc(&s);
        let expected = photocraft_compose::render(doc_before, doc_before.bounds());

        s.execute("layer.mergeDown", json!({"layer": group.0})).unwrap();
        let doc_after = doc(&s);
        let actual = photocraft_compose::render(doc_after, doc_after.bounds());
        assert_eq!(actual, expected, "depth {depth}: group merge down changed rendered pixels");
        assert!(doc_after.layer(lower).is_some());
        assert!(doc_after.layer(group).is_none());
    }
}

#[test]
fn a_locked_group_locks_its_contents() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let g = s.execute("layer.new.groupFromLayers", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setProps", json!({"layer": g, "locked": true})).unwrap();
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    for (cmd, p) in [
        ("layer.translate", json!({"dx": 1})),
        ("paint.stroke", json!({"points": [[2, 2], [4, 4]]})),
        ("edit.fill", json!({"color": "#00ff00"})),
        ("edit.transform.flipHorizontal", json!({})),
    ] {
        assert!(s.execute(cmd, p).is_err(), "{cmd} edited a layer in a locked group");
    }
    // Unlocking the group releases its contents.
    s.execute("layer.setProps", json!({"layer": g, "locked": false})).unwrap();
    s.execute("layer.translate", json!({"dx": 1})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(1, 0, 6, 5));
}

#[test]
fn a_locked_group_keeps_a_grouped_background_locked() {
    let mut s = session(8);
    let bg = doc(&s).layers[0].id;
    s.execute("layer.select", json!({"layer": bg.0})).unwrap();
    // Group from Layers refuses the Background (#14709); Group Layers still groups it.
    let g = s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setProps", json!({"layer": g, "locked": true})).unwrap();
    s.execute("layer.select", json!({"layer": bg.0})).unwrap();
    for (cmd, p) in [
        ("edit.transform.flipHorizontal", json!({})),
        ("edit.transform.warp", json!({"style": "flag", "bend": 50})),
        ("edit.puppetWarp", json!({"pins": [{"src": [30, 25], "dst": [36, 29]}]})),
    ] {
        let e = s.execute(cmd, p).unwrap_err().to_string();
        assert!(e.contains("locked"), "{cmd}: {e}");
        assert_eq!(doc(&s).layer(bg).unwrap().name, "Background", "{cmd}");
    }
}

#[test]
fn group_from_layers_preserves_order() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let c = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let d = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[c, a]);
    let g = LayerId(s.execute("layer.new.groupFromLayers", json!({"name": "Pair"})).unwrap()["layer"].as_u64().unwrap());
    let docu = doc(&s);
    let gl = docu.layer(g).unwrap();
    assert_eq!(gl.name, "Pair");
    assert!(matches!(&gl.content, LayerContent::Group(gr) if !gr.expanded), "created collapsed");
    assert_eq!(gl.children().unwrap().iter().map(|l| l.id).collect::<Vec<_>>(), vec![a, c]);
    // Root (bottom-to-top): Background, b, Pair (where c was), d.
    assert_eq!(docu.layers.iter().map(|l| l.id).skip(1).collect::<Vec<_>>(), vec![b, g, d]);
    assert_eq!(sel(&s), vec![g]);
    s.undo();
    assert_eq!(doc(&s).layers.len(), 5);
    // ⌘G with several selected groups them too.
    select_all(&mut s, &[b, d]);
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).layers.len(), 4);
    // Both create the group collapsed, as Photoshop does (#5571).
    assert!(matches!(&doc(&s).layer(g).unwrap().content, LayerContent::Group(gr) if !gr.expanded));
}

/// Artboards are top-level groups; grouping them (now a plain click on the Layers panel's New
/// Group button with two boards selected) is refused and leaves them as they were.
#[test]
fn grouping_artboards_is_refused() {
    let mut s = session(8);
    let a = LayerId(s.execute("layer.new.artboard", json!({"rect": [0, 0, 100, 80]})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("layer.new.artboard", json!({"rect": [120, 0, 100, 80]})).unwrap()["layer"].as_u64().unwrap());
    select_all(&mut s, &[a, b]);
    let before = doc(&s).clone();
    let err = s.execute("layer.groupLayers", json!({})).unwrap_err();
    assert!(err.to_string().contains("artboards"), "{err}");
    assert!(s.execute("layer.groupLayers", json!({"layer": a.0})).is_err(), "one board is refused too");
    assert_eq!(doc(&s).layers.iter().map(|l| l.id).collect::<Vec<_>>(), before.layers.iter().map(|l| l.id).collect::<Vec<_>>());
    assert_eq!(doc(&s).artboards().len(), 2);
    // A layer inside a board still groups, inside its board. (Made with no layer selected: a
    // new layer with a board selected goes into that board, as in Photoshop.)
    s.execute("select.deselectLayers", json!({})).unwrap();
    let inner = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[inner]);
    let c = LayerId(s.execute("layer.new.artboardFromLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).artboard_of(inner), Some(c));
    let g = LayerId(s.execute("layer.groupLayers", json!({"layer": inner.0})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).artboard_of(g), Some(c));
}

#[test]
fn grouping_is_capped_at_the_document_nesting_limit() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[a]);
    for _ in 0..photocraft_doc::MAX_GROUP_DEPTH {
        s.execute("layer.groupLayers", json!({})).unwrap();
    }
    assert_eq!(doc(&s).max_group_depth(), photocraft_doc::MAX_GROUP_DEPTH);
    // One more wrapping group would pass the cap: rejected, document untouched.
    let err = s.execute("layer.groupLayers", json!({})).unwrap_err();
    assert!(err.to_string().contains("deeper than 100"), "{err}");
    assert_eq!(doc(&s).max_group_depth(), photocraft_doc::MAX_GROUP_DEPTH);
    // The rejected call recorded no history step: undo still lands one grouping earlier.
    s.undo();
    assert_eq!(doc(&s).max_group_depth(), photocraft_doc::MAX_GROUP_DEPTH - 1);
}

#[test]
fn select_linked_layers_excludes_an_unlinked_active_layer() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
        let b = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
        let other = rect_layer(&mut s, Rect::new(50, 50, 60, 60));
        select_all(&mut s, &[a, b]);
        s.execute("layer.linkLayers", json!({})).unwrap();
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        s.execute("layer.select", json!({"layer": other.0, "mode": "toggle"})).unwrap();
        assert_eq!(sel(&s), vec![a, other]);
        assert_eq!(s.active().unwrap().active_layer, Some(other));
        let past = s.active().unwrap().history.past_len();
        let dirty = s.active().unwrap().is_dirty();

        let result = s.execute("layer.selectLinkedLayers", json!({})).unwrap();
        assert_eq!(sel(&s), vec![a, b]);
        assert_eq!(result["selected"], sel(&s).len());
        assert_eq!(s.active().unwrap().active_layer, Some(b));
        assert_eq!(s.active().unwrap().layer_anchor, Some(b));
        assert_eq!(s.active().unwrap().history.past_len(), past);
        assert_eq!(s.active().unwrap().is_dirty(), dirty);

        // A following multi-layer delete must leave the unrelated layer intact.
        s.execute("layer.delete", json!({})).unwrap();
        assert!(doc(&s).layer(a).is_none() && doc(&s).layer(b).is_none());
        assert!(doc(&s).layer(other).is_some());
        s.undo();
        assert!(doc(&s).layer(a).is_some() && doc(&s).layer(b).is_some());
        assert!(doc(&s).layer(other).is_some());
    }
}

#[test]
fn select_linked_layers_preserves_a_linked_active_layer() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
        let b = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
        select_all(&mut s, &[a, b]);
        s.execute("layer.linkLayers", json!({})).unwrap();
        for active in [a, b] {
            s.execute("layer.select", json!({"layer": active.0})).unwrap();
            let st = s.active_mut().unwrap();
            st.saved_revision = st.revision;
            let past = st.history.past_len();
            for _ in 0..2 {
                let result = s.execute("layer.selectLinkedLayers", json!({})).unwrap();
                assert_eq!(sel(&s), vec![a, b]);
                assert_eq!(result["selected"], sel(&s).len());
                assert_eq!(s.active().unwrap().active_layer, Some(active));
                assert_eq!(s.active().unwrap().layer_anchor, Some(active));
                assert_eq!(s.active().unwrap().history.past_len(), past);
                assert!(!s.active().unwrap().is_dirty());
            }
        }
    }
}

#[test]
fn select_linked_layers_requires_a_linked_selection() {
    let mut s = crate::session();
    assert!(!s.is_enabled("layer.selectLinkedLayers"));
    assert!(s.execute("layer.selectLinkedLayers", json!({})).is_err());
    let mut s = session(8);
    let before = sel(&s);
    assert!(!s.is_enabled("layer.selectLinkedLayers"));
    assert!(s.execute("layer.selectLinkedLayers", json!({})).is_err());
    assert_eq!(sel(&s), before);
}

#[test]
fn translate_rejects_offsets_that_would_wrap() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[a]);
    // 2^32 + 50 wrapped to `dx = 50` and 3e9 to a negative offset through `as i32`.
    for dx in [4_294_967_346_i64, 3_000_000_000_i64] {
        let err = s.execute("layer.translate", json!({"dx": dx, "dy": 0})).unwrap_err();
        assert!(err.to_string().contains("32-bit"), "{err}");
    }
    assert_eq!(bounds(&s, a), Rect::new(0, 0, 5, 5), "the layer never moved");
    // Large in-range offsets still work.
    s.execute("layer.translate", json!({"dx": -200_000, "dy": 200_000})).unwrap();
}

#[test]
fn link_layers_never_reuses_a_group_when_the_largest_id_is_u64_max() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
    let b = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
    let c = rect_layer(&mut s, Rect::new(50, 50, 60, 60));
    let d = rect_layer(&mut s, Rect::new(70, 70, 80, 80));
    // A stored document can carry any id; `max + 1` once overflowed here.
    let st = s.active_mut().unwrap();
    for id in [c, d] {
        std::sync::Arc::make_mut(st.doc_mut()).layer_mut(id).unwrap().link_group = Some(u64::MAX);
    }
    select_all(&mut s, &[a, b]);
    assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], true);
    let g = doc(&s).layer(a).unwrap().link_group;
    assert_eq!(g, Some(1));
    assert_eq!(doc(&s).layer(b).unwrap().link_group, g);
    for id in [c, d] {
        assert_eq!(doc(&s).layer(id).unwrap().link_group, Some(u64::MAX), "the existing group is untouched");
    }
}

#[test]
fn undo_and_redo_report_only_the_edited_area() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    select_all(&mut s, &[a]);
    // A pixel edit on one layer is bounded by that layer's extent on both sides.
    s.edit("paint", |doc, _| {
        doc.layer_mut(a).unwrap().surface_mut().unwrap().fill_rect(Rect::new(12, 12, 14, 14), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.undo();
    assert_eq!(damage(&s), Some(Rect::new(10, 10, 20, 20)));
    s.redo();
    assert_eq!(damage(&s), Some(Rect::new(10, 10, 20, 20)));
    // A move reports where the layer was and where it landed.
    s.execute("layer.translate", json!({"dx": 5, "dy": 0})).unwrap();
    s.undo();
    assert_eq!(damage(&s), Some(Rect::new(10, 10, 25, 20)), "union of where the layer was and is");
    s.redo();
    assert_eq!(damage(&s), Some(Rect::new(10, 10, 25, 20)));
}

#[test]
fn undo_of_document_wide_steps_still_composites_everything() {
    let mut s = session(8);
    let _ = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    // A canvas change has no bounded damage.
    s.execute("image.crop", json!({"x": 0, "y": 0, "width": 30, "height": 25})).unwrap();
    assert_ne!(doc(&s).size, photocraft_doc::Size::new(100, 80));
    s.undo();
    assert_eq!(damage(&s), None, "a size change recomposites the whole canvas");
    // A layer removed and restored changes only where it draws.
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[b]);
    s.execute("layer.delete", json!({})).unwrap();
    s.undo();
    assert_eq!(damage(&s), Some(Rect::new(0, 0, 5, 5)));
}

#[test]
fn undo_of_compositor_read_document_fields_composites_everything() {
    let mut s = session(8);
    let _ = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    // Global Light changes every effect's angle across the document.
    s.execute("layer.layerStyle.globalLight", json!({"angle": 90.0})).unwrap();
    s.undo();
    assert_eq!(damage(&s), None, "a global-light change recomposites everything");
    // A mode change that keeps the pixel format (RGB → Indexed maps to RGB) neither.
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    s.undo();
    assert_eq!(damage(&s), None, "a mode change recomposites everything");
}

#[test]
fn undo_of_clipping_or_channel_exclusion_composites_everything() {
    let mut s = session(8);
    let _ = rect_layer(&mut s, Rect::new(10, 10, 20, 20));
    let b = rect_layer(&mut s, Rect::new(12, 12, 30, 30));
    select_all(&mut s, &[b]);
    // #9329: on a pixel layer both are bounded: clipping by the layer (and the clipped layers
    // above it), channel exclusion by the layer (per pixel where it draws).
    for p in [json!({"clipped": true}), json!({"channels": [true, false, true]})] {
        let before = doc(&s).clone();
        s.execute("layer.setProps", p.clone()).unwrap();
        let after = doc(&s).clone();
        s.undo();
        let r = damage(&s).unwrap_or_else(|| panic!("{p} is bounded"));
        assert!(r.width() < 100 && unchanged_outside(&after, &before, r), "{p}: {r:?}");
    }
    // On a group they change how it composites its children: everything.
    s.execute("layer.groupLayers", json!({})).unwrap();
    let g = s.active().unwrap().active_layer.unwrap();
    assert!(doc(&s).layer(g).unwrap().children().is_some());
    s.execute("layer.setProps", json!({"layer": g.0, "clipped": true})).unwrap();
    s.undo();
    assert_eq!(damage(&s), None, "a group's clipping change recomposites everything");
    s.execute("layer.setProps", json!({"layer": g.0, "channels": [true, false, true]})).unwrap();
    s.undo();
    assert_eq!(damage(&s), None, "a group's excluded-channel change recomposites everything");
}

/// A new adjustment layer of `kind` (made while `s`'s selection is active, so it masks it).
fn adjustment(s: &mut Session, kind: &str) -> LayerId {
    LayerId(s.execute(&format!("layer.newAdjustmentLayer.{kind}"), json!({})).unwrap()["layer"].as_u64().unwrap())
}

/// Run `id` with `p`, then undo and redo it: each step's damage is bounded, smaller than the
/// canvas, and covers every pixel it changed (`unchanged_outside`). Returns the step's damage.
fn bounded_step(s: &mut Session, id: &str, p: serde_json::Value) -> Rect {
    let before = doc(s).clone();
    s.execute(id, p).unwrap();
    let after = doc(s).clone();
    let canvas = after.bounds();
    let check = |s: &Session, from: &Document, to: &Document, what: &str| {
        let r = damage(s).unwrap_or_else(|| panic!("{id} {what}: bounded"));
        assert!(r.width() * r.height() < canvas.width() * canvas.height(), "{id} {what}: {r:?}");
        assert!(unchanged_outside(from, to, r), "{id} {what}: {r:?} misses changed pixels");
        r
    };
    let r = check(s, &before, &after, "");
    s.undo();
    check(s, &after, &before, "undo");
    s.redo();
    check(s, &before, &after, "redo");
    r
}

/// #9329, #6533: in a 32-bit document hiding a masked adjustment damages only its mask, over
/// an opaque Background too. An integer document rounds the whole backdrop after every
/// visible adjustment layer (#9033), so there it still damages the canvas.
#[test]
fn hiding_a_masked_adjustment_damages_only_its_mask() {
    for depth in [32, 8] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 800, "height": 600, "depth": depth})).unwrap();
        let c = rect_layer(&mut s, Rect::new(50, 50, 700, 500));
        s.execute("layer.setProps", json!({"layer": c.0, "opacity": 0.37})).unwrap();
        let reveal = Rect::new(520, 330, 560, 370);
        s.execute("select.rect", json!({"x": reveal.x0, "y": reveal.y0, "width": 40, "height": 40})).unwrap();
        let adj = adjustment(&mut s, "invert");
        assert!(doc(&s).layer(adj).unwrap().mask.is_some());
        if depth == 32 {
            let r = bounded_step(&mut s, "layer.setProps", json!({"layer": adj.0, "visible": false}));
            assert!(r.contains_rect(&reveal), "{r:?}");
        } else {
            s.execute("layer.setProps", json!({"layer": adj.0, "visible": false})).unwrap();
            assert_eq!(damage(&s), Some(doc(&s).bounds()));
        }
    }
}

/// #9329, #6528: Show Only This Layer, in a document whose only layer that could reach
/// everywhere was an adjustment, is bounded by where the layers draw.
#[test]
fn show_only_with_an_adjustment_is_bounded() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": 8, "background": "transparent"})).unwrap();
    let a = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
    let b = rect_layer(&mut s, Rect::new(40, 20, 60, 50));
    s.execute("layer.setProps", json!({"layer": b.0, "opacity": 0.37})).unwrap();
    let _ = adjustment(&mut s, "invert");
    let r = bounded_step(&mut s, "layer.showOnly", json!({"layer": a.0}));
    assert_eq!(r, Rect::new(10, 10, 60, 50));
}

/// #9329: Bring Forward damages only where the moved layer draws, not the whole canvas.
#[test]
fn bring_forward_damages_only_the_moved_layer() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
    let _b = rect_layer(&mut s, Rect::new(20, 20, 50, 50));
    let _c = rect_layer(&mut s, Rect::new(60, 60, 70, 70));
    select_all(&mut s, &[a]);
    let r = bounded_step(&mut s, "layer.arrange.bringForward", json!({}));
    assert_eq!(r, Rect::new(10, 10, 30, 30));
}

/// #9329: Send Backward, its undo and its redo each damage only the moved layer; an
/// adjustment moving past a layer reaches as far as the layers beneath it at either end.
#[test]
fn send_backward_undo_and_redo_are_bounded() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": 8, "background": "transparent"})).unwrap();
    let _a = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
    let b = rect_layer(&mut s, Rect::new(20, 20, 50, 50));
    select_all(&mut s, &[b]);
    // Either layer of the swapped pair is the one that moved.
    let r = bounded_step(&mut s, "layer.arrange.sendBackward", json!({}));
    assert!(r == Rect::new(20, 20, 50, 50) || r == Rect::new(10, 10, 30, 30), "{r:?}");
    let _c = rect_layer(&mut s, Rect::new(60, 60, 70, 70));
    let adj = adjustment(&mut s, "invert");
    select_all(&mut s, &[adj]);
    bounded_step(&mut s, "layer.arrange.sendBackward", json!({}));
}

/// #9329: a moved group holding a video layer has no bounded damage, as the video layer itself
/// has none.
#[test]
fn bring_forward_on_a_group_holding_a_video_layer_is_unbounded() {
    let mut s = session(8);
    let v = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
    s.edit("video", |doc, _| {
        let l = doc.layer_mut(v).unwrap();
        let frame = l.surface().unwrap().clone();
        l.video = Some(photocraft_doc::VideoData::new(vec![frame.clone(), frame], 24.0));
        Ok(())
    })
    .unwrap();
    s.execute("layer.select", json!({"layer": v.0})).unwrap();
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    // Group Layers starts open with one layer; close it so the new layer lands beside it.
    s.execute("layer.setExpanded", json!({"layer": g.0, "expanded": false})).unwrap();
    let b = rect_layer(&mut s, Rect::new(20, 20, 50, 50));
    assert_eq!(doc(&s).layers.iter().map(|l| l.id).skip(1).collect::<Vec<_>>(), vec![g, b]);
    select_all(&mut s, &[g]);
    s.execute("layer.arrange.bringForward", json!({})).unwrap();
    assert_eq!(doc(&s).layers.iter().map(|l| l.id).skip(1).collect::<Vec<_>>(), vec![b, g]);
    assert_eq!(damage(&s), None);
}

/// #9329: reordering inside a group with a drop shadow damages the shadow too. The moved layer
/// knocks out the one beneath it, so the group's shape, and with it the shadow, changes.
#[test]
fn a_reorder_inside_a_group_with_a_drop_shadow_damages_the_shadow() {
    let mut s = session(8);
    let k = rect_layer(&mut s, Rect::new(30, 30, 50, 50));
    let b = rect_layer(&mut s, Rect::new(20, 20, 50, 50));
    s.edit("knockout", |doc, _| {
        let l = doc.layer_mut(k).unwrap();
        l.advanced.knockout = photocraft_doc::Knockout::Shallow;
        l.fill_opacity = 0.0;
        Ok(())
    })
    .unwrap();
    select_all(&mut s, &[k, b]);
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("fx", |doc, _| {
        doc.layer_mut(g).unwrap().effects.items.push(photocraft_doc::Effect::default_drop_shadow());
        Ok(())
    })
    .unwrap();
    assert_eq!(doc(&s).layer(g).unwrap().children().unwrap().iter().map(|l| l.id).collect::<Vec<_>>(), vec![k, b]);
    select_all(&mut s, &[k]);
    let r = bounded_step(&mut s, "layer.arrange.bringForward", json!({}));
    assert!(r.contains_rect(&Rect::new(30, 30, 50, 50)), "{r:?}");
}

/// #9329: deleting a layer inside a group with a drop shadow, and adding it back on undo,
/// damages the shadow too, which reaches past the layer.
#[test]
fn adding_or_deleting_a_layer_inside_a_group_with_a_drop_shadow_damages_the_shadow() {
    let mut s = session(8);
    let k = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
    let b = rect_layer(&mut s, Rect::new(50, 40, 60, 50));
    select_all(&mut s, &[k, b]);
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("fx", |doc, _| {
        doc.layer_mut(g).unwrap().effects.items.push(photocraft_doc::Effect::default_drop_shadow());
        Ok(())
    })
    .unwrap();
    let r = bounded_step(&mut s, "layer.delete", json!({"layer": k.0}));
    assert!(r.contains_rect(&Rect::new(20, 20, 30, 30)), "{r:?}");
}

/// A group holding `layers`, with a drop shadow that reaches about 8 px down and right of them.
fn shadowed_group(s: &mut Session, layers: &[LayerId]) -> LayerId {
    select_all(s, layers);
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("fx", |doc, _| {
        doc.layer_mut(g).unwrap().effects.items.push(photocraft_doc::Effect::default_drop_shadow());
        Ok(())
    })
    .unwrap();
    g
}

/// [`bounded_step`] for a step that must change canvas pixels, so it can't pass vacuously.
fn bounded_visible_step(s: &mut Session, id: &str, p: serde_json::Value) -> Rect {
    let before = photocraft_compose::render(doc(s), doc(s).bounds());
    let r = bounded_step(s, id, p);
    assert_ne!(photocraft_compose::render(doc(s), doc(s).bounds()).px, before.px, "{id}: no canvas pixel changed");
    r
}

/// #9329: deleting a layer just off the canvas inside a group whose drop shadow reaches onto
/// it, and adding it back on undo, damages the shadow on the canvas.
#[test]
fn deleting_an_off_canvas_layer_damages_its_group_shadow_on_the_canvas() {
    let mut s = session(8);
    let k = rect_layer(&mut s, Rect::new(-10, 20, -1, 30));
    let b = rect_layer(&mut s, Rect::new(50, 40, 60, 50));
    shadowed_group(&mut s, &[k, b]);
    bounded_visible_step(&mut s, "layer.delete", json!({"layer": k.0}));
}

/// #9329: reordering a layer just off the canvas inside a group whose drop shadow reaches onto
/// it damages the shadow on the canvas. The moved layer knocks out the one beneath it, so the
/// group's shape, and with it the shadow, changes.
#[test]
fn reordering_an_off_canvas_layer_damages_its_group_shadow_on_the_canvas() {
    let mut s = session(8);
    let k = rect_layer(&mut s, Rect::new(-9, 25, -1, 35));
    let b = rect_layer(&mut s, Rect::new(-14, 20, -1, 40));
    s.edit("knockout", |doc, _| {
        let l = doc.layer_mut(k).unwrap();
        l.advanced.knockout = photocraft_doc::Knockout::Shallow;
        l.fill_opacity = 0.0;
        Ok(())
    })
    .unwrap();
    shadowed_group(&mut s, &[k, b]);
    select_all(&mut s, &[k]);
    bounded_visible_step(&mut s, "layer.arrange.bringForward", json!({}));
}

/// #9329: unclipping a layer inside a group with a drop shadow exposes its pixels outside its
/// old base, which moves the group's shadow past the layer; clipping it back, on undo and redo,
/// too.
#[test]
fn clipping_and_unclipping_inside_a_shadowed_group_damages_the_shadow() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
    let b = rect_layer(&mut s, Rect::new(25, 25, 45, 45));
    s.execute("layer.setProps", json!({"layer": b.0, "clipped": true})).unwrap();
    shadowed_group(&mut s, &[a, b]);
    bounded_visible_step(&mut s, "layer.setProps", json!({"layer": b.0, "clipped": false}));
    bounded_visible_step(&mut s, "layer.setProps", json!({"layer": b.0, "clipped": true}));
}

/// #9329: a property change on a layer inside a group with a drop shadow changes the shadow,
/// which reaches past the layer.
#[test]
fn a_property_change_inside_a_shadowed_group_damages_the_shadow() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
    let b = rect_layer(&mut s, Rect::new(50, 40, 60, 50));
    shadowed_group(&mut s, &[a, b]);
    bounded_visible_step(&mut s, "layer.setProps", json!({"layer": a.0, "opacity": 0.3}));
}

/// #9329: hiding or deleting a layer at the edge of a group with a Gradient Overlay shrinks the
/// group's frame, which lays the gradient out again over the rest of the group (#4053).
#[test]
fn hiding_or_deleting_a_layer_in_a_group_with_a_gradient_overlay_damages_the_group() {
    use photocraft_doc::{Effect, FxCommon, Gradient};
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(10, 10, 30, 30));
    let b = rect_layer(&mut s, Rect::new(60, 40, 80, 60));
    select_all(&mut s, &[a, b]);
    let g = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("fx", |doc, _| {
        doc.layer_mut(g).unwrap().effects.items.push(Effect::GradientOverlay {
            common: FxCommon::new(photocraft_doc::BlendMode::Normal, 1.0),
            gradient: Gradient::default(),
            dither: false,
            interpolation: None,
        });
        Ok(())
    })
    .unwrap();
    let r = bounded_visible_step(&mut s, "layer.setProps", json!({"layer": b.0, "visible": false}));
    assert!(r.contains_rect(&Rect::new(10, 10, 30, 30)), "{r:?}");
    s.undo();
    let r = bounded_visible_step(&mut s, "layer.delete", json!({"layer": b.0}));
    assert!(r.contains_rect(&Rect::new(10, 10, 30, 30)), "{r:?}");
}

/// #9329: clipping a layer to the one beneath damages it and the layers clipped to it
/// (they change base), on undo and redo too.
#[test]
fn clipping_a_layer_damages_it_and_the_clipped_run_above() {
    let mut s = session(8);
    let _a = rect_layer(&mut s, Rect::new(10, 10, 40, 40));
    let b = rect_layer(&mut s, Rect::new(20, 20, 60, 50));
    let c = rect_layer(&mut s, Rect::new(30, 15, 70, 45));
    s.execute("layer.setProps", json!({"layer": c.0, "clipped": true})).unwrap();
    let r = bounded_step(&mut s, "layer.setProps", json!({"layer": b.0, "clipped": true}));
    assert_eq!(r, Rect::new(20, 15, 70, 50));
}

/// #9329: excluding a channel from a pixel layer's blend damages only where it draws.
#[test]
fn excluding_a_channel_damages_only_the_layer() {
    let mut s = session(8);
    let _a = rect_layer(&mut s, Rect::new(10, 10, 40, 40));
    let b = rect_layer(&mut s, Rect::new(20, 20, 60, 50));
    let r = bounded_step(&mut s, "layer.setProps", json!({"layer": b.0, "channels": [true, false, true]}));
    assert_eq!(r, Rect::new(20, 20, 60, 50));
}

#[test]
fn linked_layers_move_together_and_undo() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let a = rect_layer(&mut s, Rect::new(0, 0, 10, 10));
        let b = rect_layer(&mut s, Rect::new(20, 20, 30, 30));
        let c = rect_layer(&mut s, Rect::new(50, 50, 60, 60));
        assert!(!s.is_enabled("layer.linkLayers"));
        select_all(&mut s, &[a, b]);
        assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], true);
        let g = doc(&s).layer(a).unwrap().link_group;
        assert!(g.is_some() && doc(&s).layer(b).unwrap().link_group == g);
        // Move only a: b follows, c stays.
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        s.execute("layer.translate", json!({"dx": 5, "dy": 3})).unwrap();
        assert_eq!(bounds(&s, a), Rect::new(5, 3, 15, 13));
        assert_eq!(bounds(&s, b), Rect::new(25, 23, 35, 33));
        assert_eq!(bounds(&s, c), Rect::new(50, 50, 60, 60));
        s.undo();
        assert_eq!(bounds(&s, a), Rect::new(0, 0, 10, 10));
        assert_eq!(bounds(&s, b), Rect::new(20, 20, 30, 30));
        // Select Linked Layers from just a.
        s.execute("layer.selectLinkedLayers", json!({})).unwrap();
        assert_eq!(sel(&s), vec![a, b]);
        // Multi-selection translate moves all selected (c added, unlinked).
        s.execute("layer.select", json!({"layer": c.0, "mode": "toggle"})).unwrap();
        s.execute("layer.translate", json!({"dx": -1, "dy": 0})).unwrap();
        assert_eq!(bounds(&s, c), Rect::new(49, 50, 59, 60));
        assert_eq!(bounds(&s, a), Rect::new(-1, 0, 9, 10));
        // Toggle: linking the same group again unlinks.
        select_all(&mut s, &[a, b]);
        assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], false);
        assert!(doc(&s).layer(a).unwrap().link_group.is_none());
    }
}

/// Plain layers carrying stored link groups, as a loaded `.pcraft` or PSD can hold (#961).
fn stored_groups(s: &mut Session, groups: &[Option<u64>]) -> Vec<LayerId> {
    let ids: Vec<LayerId> = groups.iter().map(|_| rect_layer(s, Rect::new(0, 0, 4, 4))).collect();
    s.edit("load groups", |doc, _| {
        for (id, g) in ids.iter().zip(groups) {
            doc.layer_mut(*id).unwrap().link_group = *g;
        }
        Ok(())
    })
    .unwrap();
    ids
}

fn group(s: &Session, id: LayerId) -> Option<u64> {
    doc(s).layer(id).unwrap().link_group
}

/// Links `ids`, then checks they share one group no other layer uses (#961).
fn link_fresh(s: &mut Session, ids: &[LayerId]) -> u64 {
    select_all(s, ids);
    let past = s.active().unwrap().history.past_len();
    assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], true);
    assert_eq!(s.active().unwrap().history.past_len(), past + 1);
    let g = group(s, ids[0]).expect("linked");
    assert!(ids.iter().all(|id| group(s, *id) == Some(g)));
    let members = doc(s).walk().iter().filter(|(_, _, l)| l.link_group == Some(g)).count();
    assert_eq!(members, ids.len(), "group {g} is shared with unselected layers");
    g
}

#[test]
fn link_layers_beside_a_maximal_stored_group() {
    // The issue's repro: one layer stored at u64::MAX, link it with an unlinked one.
    let mut s = session(8);
    let ids = stored_groups(&mut s, &[Some(u64::MAX), None]);
    assert_ne!(link_fresh(&mut s, &ids), u64::MAX);
    // Unlink and relink the pair: with no groups left, numbering starts over at 1.
    assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], false);
    assert!(ids.iter().all(|id| group(&s, *id).is_none()));
    assert_eq!(link_fresh(&mut s, &ids), 1);

    // Two other layers linked beside an untouched maximal pair.
    let mut s = session(8);
    let ids = stored_groups(&mut s, &[Some(u64::MAX), Some(u64::MAX), None, None]);
    let g = link_fresh(&mut s, &ids[2..]);
    assert_ne!(g, u64::MAX);
    assert_eq!((group(&s, ids[0]), group(&s, ids[1])), (Some(u64::MAX), Some(u64::MAX)));
}

#[test]
fn unlink_a_maximal_stored_group() {
    let mut s = session(8);
    let ids = stored_groups(&mut s, &[Some(u64::MAX), Some(u64::MAX), None]);
    select_all(&mut s, &ids[..2]);
    assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], false);
    assert!(ids.iter().all(|id| group(&s, *id).is_none()));
    s.undo();
    assert_eq!((group(&s, ids[0]), group(&s, ids[1])), (Some(u64::MAX), Some(u64::MAX)));
    // Relinking all three gets a working group.
    link_fresh(&mut s, &ids);
}

#[test]
fn link_layers_when_every_group_is_huge() {
    // Unselected groups at the top of the range, including the 0 a wrapped id would join.
    let top = [u64::MAX, u64::MAX - 1, u64::MAX - 2, 0, 1, 2];
    let stored: Vec<Option<u64>> = top.iter().flat_map(|g| [Some(*g), Some(*g)]).chain([None, None, None, None]).collect();
    let mut s = session(8);
    let ids = stored_groups(&mut s, &stored);
    let n = top.len() * 2;
    let g = link_fresh(&mut s, &ids[n..n + 2]);
    assert!(!top.contains(&g), "{g} collides with a stored group");
    // A second link gets yet another group, and existing groups never change.
    let h = link_fresh(&mut s, &ids[n + 2..]);
    assert!(!top.contains(&h) && h != g);
    for (i, t) in top.iter().enumerate() {
        assert_eq!((group(&s, ids[2 * i]), group(&s, ids[2 * i + 1])), (Some(*t), Some(*t)));
    }
    // Moving a newly linked layer leaves the group-0 pair alone.
    assert_eq!(with_links(doc(&s), &[ids[n]]), vec![ids[n], ids[n + 1]]);
}

#[test]
fn link_layers_near_the_maximum() {
    // max + 1 still fits: the new group is u64::MAX itself.
    let mut s = session(8);
    let ids = stored_groups(&mut s, &[Some(u64::MAX - 1), Some(u64::MAX - 1), None, None, None, None]);
    assert_eq!(link_fresh(&mut s, &ids[2..4]), u64::MAX);
    // The next link no longer fits above the maximum and takes a free id instead.
    let g = link_fresh(&mut s, &ids[4..]);
    assert!(g != u64::MAX && g != u64::MAX - 1);
}

#[test]
fn link_layers_assigns_working_groups() {
    // Control: ordinary documents keep getting max + 1, starting at 1.
    let mut s = session(8);
    let ids = stored_groups(&mut s, &[None, None, None, None]);
    assert_eq!(link_fresh(&mut s, &ids[..2]), 1);
    assert_eq!(link_fresh(&mut s, &ids[2..]), 2);
    assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], false);
    assert_eq!((group(&s, ids[2]), group(&s, ids[3])), (None, None));
    assert_eq!((group(&s, ids[0]), group(&s, ids[1])), (Some(1), Some(1)));
}

#[test]
fn selection_pruned_after_delete_and_undo() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let c = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[a, c]);
    // Deleting one layer explicitly prunes it from the set.
    s.execute("layer.delete", json!({"layer": a.0})).unwrap();
    assert_eq!(sel(&s), vec![c]);
    s.undo();
    assert!(sel(&s).iter().all(|id| doc(&s).layer(*id).is_some()));
    // Deleting with several selected removes them all, then selects the layer below.
    select_all(&mut s, &[a, c]);
    s.execute("layer.delete", json!({})).unwrap();
    assert!(doc(&s).layer(a).is_none() && doc(&s).layer(c).is_none());
    assert_eq!(doc(&s).layer_count(), 2);
    assert_eq!(sel(&s).len(), 1);
    assert!(s.active().unwrap().selected_layers.iter().all(|id| doc(&s).layer(*id).is_some()));
    s.undo();
    assert_eq!(doc(&s).layer_count(), 4);
    let _ = b;
    // Redo then undo again keeps the set valid.
    s.redo();
    assert!(sel(&s).iter().all(|id| doc(&s).layer(*id).is_some()));
}

/// #11915: duplicating several layers stacks the copies above the topmost selected original, in
/// the originals' order, as Photoshop does, instead of putting each copy directly above its own
/// original (which interleaved copies and originals).
#[test]
fn duplicating_several_layers_stacks_the_copies_above_the_originals() {
    let mut s = session(8);
    let background = doc(&s).layers[0].id;
    let lower = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let upper = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    // Bottom to top: Background, lower, upper.
    select_all(&mut s, &[background, lower]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    // The copies keep the originals' order and sit as one block above the topmost selected
    // original; upper, which is not selected, stays on top.
    let stack: Vec<LayerId> = doc(&s).layers.iter().map(|l| l.id).collect();
    assert_eq!(stack, vec![background, lower, copies[0], copies[1], upper], "the copies are a block above the originals");
    assert_eq!(sel(&s).len(), 2);
    assert!(sel(&s).iter().all(|id| copies.contains(id)));
    // One undo puts the stack back.
    assert!(s.undo());
    assert_eq!(doc(&s).layers.iter().map(|l| l.id).collect::<Vec<_>>(), vec![background, lower, upper]);
}

/// #14631: layers from different groups get one block of copies too, as measured: the copy of a
/// layer inside a group leaves it and joins the block above the topmost selected original
/// (`outer copy | inner copy | outer | G{inner} | Background`, top to bottom).
#[test]
fn duplicating_layers_from_different_parents_stacks_one_block_above_the_topmost() {
    let mut s = session(8);
    let background = doc(&s).layers[0].id;
    let inner = rect_layer(&mut s, Rect::new(0, 0, 3, 3));
    let gid = LayerId(s.execute("layer.groupLayers", json!({"layer": inner.0})).unwrap()["layer"].as_u64().unwrap());
    // The measured case starts from a closed group; Group Layers opens a one-layer group now.
    s.execute("layer.setExpanded", json!({"layer": gid.0, "expanded": false})).unwrap();
    let outer = rect_layer(&mut s, Rect::new(2, 2, 6, 6));
    select_all(&mut s, &[inner, outer]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    let children: Vec<LayerId> = doc(&s).layer(gid).unwrap().children().unwrap().iter().map(|l| l.id).collect();
    assert_eq!(children, vec![inner], "the grouped layer's copy leaves the group");
    let stack: Vec<LayerId> = doc(&s).layers.iter().map(|l| l.id).collect();
    assert_eq!(stack, vec![background, gid, outer, copies[0], copies[1]], "the copies are one block above the topmost original");
    assert_eq!((bounds(&s, copies[0]), bounds(&s, copies[1])), (bounds(&s, inner), bounds(&s, outer)), "in the originals' order");
    assert!(sel(&s).iter().all(|id| copies.contains(id)));
}

/// #11915: sibling copies stack as one block inside their own group too, not only at the root.
#[test]
fn duplicating_nested_siblings_stacks_their_copies_above_them() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[a, b]);
    let gid = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    select_all(&mut s, &[a, b]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    let children: Vec<LayerId> = doc(&s).layer(gid).unwrap().children().unwrap().iter().map(|l| l.id).collect();
    assert_eq!(children, vec![a, b, copies[0], copies[1]], "the copies are one block above the originals inside the group");
}

/// #14631: a clipped layer copied without its base joins the block and keeps its clipping flag, so
/// its copy clips to the layer below it in the block, as measured (`other copy | clipped copy
/// (clipped) | other | clipped (clipped) | base | Background`, top to bottom).
#[test]
fn duplicating_a_clipped_layer_without_its_base_joins_the_block() {
    let mut s = session(8);
    let background = doc(&s).layers[0].id;
    let base = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let clipped = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    s.execute("layer.setProps", json!({"layer": clipped.0, "clipped": true})).unwrap();
    let other = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    assert_eq!(crate::clip_group::base_of(doc(&s), clipped), Some(base));
    select_all(&mut s, &[clipped, other]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    let stack: Vec<LayerId> = doc(&s).layers.iter().map(|l| l.id).collect();
    assert_eq!(stack, vec![background, base, clipped, other, copies[0], copies[1]], "the copies are one block above the topmost original");
    assert!(doc(&s).layer(copies[0]).unwrap().clipped, "the clipped layer's copy keeps its clipping flag");
    assert_eq!(crate::clip_group::base_of(doc(&s), copies[0]), Some(other), "so it clips to the layer below it in the block");
    assert_eq!(crate::clip_group::base_of(doc(&s), clipped), Some(base), "the original keeps its base");
}

/// #14631: the block can put a group's copy one level deeper than the group, inside the topmost
/// original's group. Past the nesting limit that is refused, and the document is untouched.
#[test]
fn duplicating_into_a_deeper_block_is_capped_at_the_nesting_limit() {
    let mut s = session(8);
    let deep = rect_layer(&mut s, Rect::new(0, 0, 3, 3));
    select_all(&mut s, &[deep]);
    for _ in 0..photocraft_doc::MAX_GROUP_DEPTH {
        s.execute("layer.groupLayers", json!({})).unwrap();
    }
    let outer = s.active().unwrap().active_layer.unwrap();
    // Group Layers starts open with one layer; close the top group so `inner` lands at the root.
    s.execute("layer.setExpanded", json!({"layer": outer.0, "expanded": false})).unwrap();
    let inner = rect_layer(&mut s, Rect::new(2, 2, 6, 6));
    s.execute("layer.groupLayers", json!({"layer": inner.0})).unwrap();
    select_all(&mut s, &[outer, inner]);
    let before = doc(&s).clone();
    let err = s.execute("layer.duplicate", json!({})).unwrap_err();
    assert!(err.to_string().contains("deeper than"), "{err}");
    assert_eq!(*doc(&s), before, "nothing was copied");
}

#[test]
fn duplicate_hide_lock_and_reverse_selected() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let c = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[a, c]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(r["layers"].as_array().unwrap().len(), 2);
    assert_eq!(doc(&s).layer_count(), 6);
    assert_eq!(sel(&s).len(), 2);
    assert!(sel(&s).iter().all(|id| *id != a && *id != c));
    s.undo();
    select_all(&mut s, &[a, b]);
    s.execute("layer.hideLayers", json!({})).unwrap();
    assert!(!doc(&s).layer(a).unwrap().visible && !doc(&s).layer(b).unwrap().visible && doc(&s).layer(c).unwrap().visible);
    s.execute("layer.showLayers", json!({})).unwrap();
    assert!(doc(&s).layer(a).unwrap().visible);
    s.execute("layer.lockLayers", json!({})).unwrap();
    assert!(doc(&s).layer(a).unwrap().locks.all && doc(&s).layer(b).unwrap().locks.all);
    assert!(s.execute("layer.translate", json!({"dx": 1})).is_err(), "locked layers don't move");
    s.execute("layer.lockLayers", json!({})).unwrap();
    assert!(!doc(&s).layer(a).unwrap().locks.all);
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    assert!(doc(&s).layer(b).unwrap().locks.position && !doc(&s).layer(c).unwrap().locks.position);
    // Reverse a, b, c.
    select_all(&mut s, &[a, b, c]);
    s.execute("layer.arrange.reverse", json!({})).unwrap();
    assert_eq!(doc(&s).layers.iter().skip(1).map(|l| l.id).collect::<Vec<_>>(), vec![c, b, a]);
    assert_eq!(s.active().unwrap().history.entries().last().map(|e| e.as_str()), Some("Reverse"));
}

#[test]
fn lock_layers_rejects_unknown_params_without_changing_locks_or_history() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(10, 0, 15, 5));
    let other = rect_layer(&mut s, Rect::new(20, 0, 25, 5));
    select_all(&mut s, &[a, b]);
    let locks = |s: &Session| [a, b, other].map(|id| doc(s).layer(id).unwrap().locks);
    let original = locks(&s);
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    let partial = locks(&s);
    let mut expected = original;
    expected[0].position = true;
    expected[1].position = true;
    assert_eq!(partial, expected);
    s.execute("edit.undo", json!({})).unwrap();
    let history = s.active().unwrap().history.entries();
    let history_rows: Vec<_> = s.active().unwrap().history.row_ids().collect();

    for (key, params) in
        [("positon", json!({"positon": true})), ("positon", json!({"positon": true, "pixels": true})), ("layer", json!({"layer": other.0, "position": true}))]
    {
        let err = s.execute("layer.lockLayers", params).unwrap_err().to_string();
        assert!(err.contains(&format!("unknown parameter `{key}`")), "{err}");
        assert_eq!(locks(&s), original);
        assert_eq!(s.active().unwrap().history.entries(), history);
        assert!(s.active().unwrap().history.row_ids().eq(history_rows.iter().copied()));
    }

    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(locks(&s), partial);
    s.execute("layer.lockLayers", Value::Null).unwrap();
    let toggled = locks(&s);
    assert!(toggled[0].all && toggled[1].all);
    assert_eq!(toggled[2], original[2]);
    s.execute("layer.lockLayers", json!({})).unwrap();
    assert_eq!(locks(&s), partial);
}

/// #4892: Lock Image Pixels includes Lock Transparent Pixels, so the two are never both on:
/// locking the pixels clears the transparency lock, which stays off while they are locked,
/// through both `layer.setProps` and `layer.lockLayers`.
#[test]
fn locking_pixels_clears_and_holds_off_the_transparency_lock() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    let locks = |s: &Session| doc(s).layer(id).unwrap().locks;
    s.execute("layer.setProps", json!({"locks": {"transparency": true}})).unwrap();
    assert!(locks(&s).transparency);
    s.execute("layer.setProps", json!({"locks": {"pixels": true}})).unwrap();
    assert!(locks(&s).pixels && !locks(&s).transparency, "locking the pixels clears the transparency lock");
    s.execute("layer.setProps", json!({"locks": {"transparency": true}})).unwrap();
    assert!(!locks(&s).transparency, "and it stays off while the pixels are locked");
    s.execute("layer.setProps", json!({"locks": {"transparency": true, "pixels": true}})).unwrap();
    assert!(locks(&s).pixels && !locks(&s).transparency, "both at once: the pixel lock wins");
    s.execute("layer.lockLayers", json!({"pixels": false})).unwrap();
    s.execute("layer.lockLayers", json!({"transparency": true})).unwrap();
    assert!(locks(&s).transparency && !locks(&s).pixels, "with the pixels unlocked it can be set again");
    s.execute("layer.lockLayers", json!({"pixels": true})).unwrap();
    assert!(locks(&s).pixels && !locks(&s).transparency);
    assert!(s.execute("layer.setProps", json!({"locks": {"nope": true}})).is_err());
}

/// `document.inspect` lists the selected layers and marks them in the layer list.
#[test]
fn inspect_reports_selection() {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    select_all(&mut s, &[a, b]);
    let v = s.execute("document.inspect", json!({})).unwrap();
    assert_eq!(v["selectedLayers"], json!([a.0, b.0]));
    assert_eq!(v["layers"][0]["selected"], true);
}

fn link_group(s: &Session, id: LayerId) -> Option<u64> {
    doc(s).layer(id).unwrap().link_group
}

/// A and B linked (red blocks), C unlinked: (session, A, B, C, A and B's link group).
fn linked_pair() -> (Session, LayerId, LayerId, LayerId, Option<u64>) {
    let mut s = session(8);
    let a = rect_layer(&mut s, Rect::new(0, 0, 5, 5));
    let b = rect_layer(&mut s, Rect::new(10, 0, 15, 5));
    let c = rect_layer(&mut s, Rect::new(20, 0, 25, 5));
    select_all(&mut s, &[a, b]);
    assert_eq!(s.execute("layer.linkLayers", json!({})).unwrap()["linked"], true);
    let group = link_group(&s, a);
    assert!(group.is_some() && link_group(&s, b) == group);
    (s, a, b, c, group)
}

/// #11217: a copy of one linked layer alone joins its original's link group; copied together with
/// an unlinked layer it is unlinked (both measured in the reference application). The originals
/// stay linked.
#[test]
fn duplicating_one_linked_layer_keeps_the_copy_in_its_link_group() {
    let (mut s, a, b, c, group) = linked_pair();
    // One layer, and with an unlinked layer beside it (several selected).
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    let copy = LayerId(s.execute("layer.duplicate", json!({"inPlace": true})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(link_group(&s, copy), group, "the lone copy joins the originals' link group");
    select_all(&mut s, &[a, c]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    assert!(copies.iter().all(|id| link_group(&s, *id).is_none()), "a lone copy of a group has nothing to stay linked to");
    assert_eq!((link_group(&s, a), link_group(&s, b), link_group(&s, c)), (group, group, None), "the originals keep their links");
}

/// #11217 review: copy-dragging layers in the panel goes through `apply_move`, which must
/// relink its copies the way Duplicate does: a lone copy joins its original's link group, a
/// copied pair is linked to each other under a fresh group, not to the originals.
#[test]
fn copy_dragging_linked_layers_relinks_the_copies() {
    let (mut s, a, b, c, group) = linked_pair();
    let r = s.execute("layer.moveTo", json!({"layer": a.0, "target": c.0, "position": "above", "copy": true})).unwrap();
    let copy = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(link_group(&s, copy), group, "the lone copy-dragged copy joins the originals' link group");
    assert_eq!((link_group(&s, a), link_group(&s, b)), (group, group), "the originals keep their links");

    let r = s.execute("layer.moveTo", json!({"layers": [a.0, b.0], "target": c.0, "position": "above", "copy": true})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    let fresh = link_group(&s, copies[0]);
    assert!(fresh.is_some() && fresh != group && link_group(&s, copies[1]) == fresh, "the copied pair is linked to each other under a fresh group");
    assert_eq!((link_group(&s, a), link_group(&s, b)), (group, group), "the originals keep their links");
}

/// #11217 review: copies of a linked pair stay linked to each other under a new group, not the
/// originals', which keep theirs.
#[test]
fn duplicating_a_linked_pair_links_the_copies_to_each_other() {
    let (mut s, a, b, _, group) = linked_pair();
    select_all(&mut s, &[a, b]);
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copies: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    let fresh = link_group(&s, copies[0]);
    assert!(fresh.is_some() && fresh != group, "a group of their own: {fresh:?} vs {group:?}");
    assert_eq!(link_group(&s, copies[1]), fresh, "the copies are linked to each other");
    assert_eq!((link_group(&s, a), link_group(&s, b)), (group, group), "the originals keep theirs");
    // Moving a copy moves its partner copy only.
    let (a0, b0) = (bounds(&s, a), bounds(&s, b));
    s.execute("layer.translate", json!({"layer": copies[0].0, "dx": 3})).unwrap();
    assert_eq!(bounds(&s, copies[1]), b0.translate(3, 0));
    assert_eq!((bounds(&s, a), bounds(&s, b)), (a0, b0));
}

/// #11217: Layer via Copy of one linked layer (no selection) joins its original's link group too
/// (measured): the same rule as `layer.duplicate`, on its own code path in `layer_via`.
#[test]
fn layer_via_copy_of_one_linked_layer_keeps_the_copy_in_its_link_group() {
    let (mut s, a, b, _, group) = linked_pair();
    let layers = doc(&s).layers.len();
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    let copy = LayerId(s.execute("layer.new.layerViaCopy", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).layers.len(), layers + 1, "only the active layer is copied");
    assert_eq!(link_group(&s, copy), group, "the lone copy joins the originals' link group");
    assert_eq!((link_group(&s, a), link_group(&s, b)), (group, group), "the originals keep their links");
}

/// View › Pattern Preview (`"wrap": true`): samples that leave the canvas come back on the
/// opposite edge, and a move of exactly one canvas is not a history step.
#[test]
fn translate_wrap_folds_pixels_back_into_the_canvas() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(0, 1, 1, 2));
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(7, 1, 8, 2), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    let px = |s: &Session, x, y| doc(s).layer(id).unwrap().surface().unwrap().pixel(x, y);
    s.execute("layer.translate", json!({"dx": 2, "dy": 0})).unwrap();
    assert!(px(&s, 9, 1)[2] > 0.9, "without wrap the blue column leaves the canvas");
    s.undo();
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": 8, "dy": -4, "wrap": true})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), steps, "a whole tile is no move");
    assert!(px(&s, 0, 1)[0] > 0.9, "red stayed");
    s.execute("layer.translate", json!({"dx": 2, "dy": -1, "wrap": true})).unwrap();
    let red = px(&s, 2, 0);
    assert!(red[0] > 0.9 && red[3] > 0.9, "red wrapped onto the row above: {red:?}");
    let blue = px(&s, 1, 0);
    assert!(blue[2] > 0.9 && blue[3] > 0.9, "blue wrapped from x=7 to x=1: {blue:?}");
    assert!(px(&s, 0, 1)[3] < 0.1 && px(&s, 9, 1)[3] < 0.1, "the old and the off-canvas spots are empty");
    let before = (px(&s, 2, 0), s.active().unwrap().history.past_len());
    for dx in [1, 0] {
        assert!(s.execute("layer.translate", json!({"dx": dx, "wrap": "yes"})).is_err(), "dx {dx}: a bad wrap is an error");
        assert_eq!((px(&s, 2, 0), s.active().unwrap().history.past_len()), before, "dx {dx}: a bad wrap changes nothing");
    }
}

/// Pattern Preview folding is only for raster samples. A shape keeps the raw delta, including a
/// step of -1, and a move of exactly one canvas is history unless every target is raster.
#[test]
fn translate_wrap_moves_a_shape_by_the_raw_delta() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [2, 1, 3, 2]})).unwrap()["layer"].as_u64().unwrap());
    let xy = |s: &Session| {
        let LayerContent::Shape(sh) = &doc(s).layer(id).unwrap().content else { panic!("shape") };
        let photocraft_doc::LiveShape::Rect { rect, .. } = sh.live.as_ref().expect("live rect") else { panic!("rect") };
        [rect[0], rect[1]]
    };
    s.execute("layer.translate", json!({"dx": -1, "dy": 0, "wrap": true})).unwrap();
    assert_eq!(xy(&s), [1.0, 1.0], "dx -1 stays -1, not width-1");
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "a full canvas still moves a shape");
    assert_eq!(xy(&s), [9.0, 1.0]);

    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(0, 0, 1, 1));
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": 8, "dy": -4, "wrap": true})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), steps, "raster samples fold back onto themselves");
    assert!(doc(&s).layer(id).unwrap().surface().unwrap().pixel(0, 0)[0] > 0.9);
    s.execute("layer.groupLayers", json!({})).unwrap();
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), steps, "a group of only rasters folds away too");

    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(1, 1, 2, 2));
    s.execute("layer.layerMask.hideAll", json!({})).unwrap();
    s.execute("layer.layerMask.linked", json!({"linked": false})).unwrap();
    s.edit("mask", |doc, _| {
        doc.layer_mut(id).unwrap().mask.as_mut().unwrap().surface.fill_rect(Rect::new(0, 0, 1, 1), &[1.0]);
        Ok(())
    })
    .unwrap();
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true, "target": "mask"})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), steps, "a mask moved alone folds away");
    assert!(doc(&s).layer(id).unwrap().mask.as_ref().unwrap().surface.sample_channel(0, 0, 0) > 0.9);
}

/// A contained wrap still leaves samples that started outside the canvas where they are.
#[test]
fn translate_wrap_leaves_off_canvas_samples_in_place() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(2, 1, 3, 2));
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(-1, 1, 0, 2), &[0.0, 1.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 1, "dy": 0, "wrap": true})).unwrap();
    let px = |x, y| doc(&s).layer(id).unwrap().surface().unwrap().pixel(x, y);
    assert!(px(3, 1)[0] > 0.9, "in-canvas red moved right");
    assert!(px(-1, 1)[1] > 0.9, "off-canvas green stayed");
    assert!(px(0, 1)[3] < 0.1, "the off-canvas sample did not enter the canvas");
}

/// Opposite-edge samples wrap by tile copies of each piece, not one buffer of their bounding rect.
#[test]
fn translate_wrap_folds_sparse_tiles_on_opposite_edges() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 512, "height": 256, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(0, 0, 1, 1));
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(511, 255, 512, 256), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 1, "dy": 1, "wrap": true})).unwrap();
    let surf = doc(&s).layer(id).unwrap().surface().unwrap();
    assert!(surf.pixel(1, 1)[0] > 0.9, "red wrapped from the top-left");
    assert!(surf.pixel(0, 0)[2] > 0.9, "blue wrapped from the bottom-right");
    assert!(surf.pixel(0, 0)[0] < 0.1 && surf.pixel(511, 255)[3] < 0.1, "the old corners are empty");
}

/// A 256-pixel wrap on a 300-pixel canvas clones a whole tile; only the destination piece is kept.
#[test]
fn translate_wrap_clips_a_tile_aligned_piece_to_its_destination() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 300, "height": 64, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(0, 0, 1, 1));
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(50, 0, 51, 1), &[0.0, 0.0, 1.0, 1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 256, "dy": 0, "wrap": true})).unwrap();
    let px = |x, y| doc(&s).layer(id).unwrap().surface().unwrap().pixel(x, y);
    assert!(px(256, 0)[0] > 0.9, "red stayed on-canvas at x+256");
    assert!(px(6, 0)[2] > 0.9, "blue wrapped from x=50 to x=6");
    assert!(px(306, 0)[3] < 0.1, "the tile clone did not leak past the canvas");
    assert!(px(50, 0)[3] < 0.1, "the old blue spot is empty");
}

/// A linked vector mask on raster wraps with the pixels so it still covers them on the far edge.
#[test]
fn translate_wrap_folds_a_linked_vector_mask_with_raster() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(7, 1, 8, 2));
    s.edit("mask", |doc, _| {
        doc.layer_mut(id).unwrap().vector_mask = Some(photocraft_doc::VectorMask::new(photocraft_vector::shapes::rect(7.0, 1.0, 1.0, 1.0)));
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 1, "dy": 0, "wrap": true})).unwrap();
    let l = doc(&s).layer(id).unwrap();
    assert!(l.surface().unwrap().pixel(0, 1)[0] > 0.9, "the sample wrapped");
    let vm = l.vector_mask.as_ref().unwrap();
    let left = photocraft_vector::vector_mask_values(vm, Rect::new(0, 1, 1, 2));
    let right = photocraft_vector::vector_mask_values(vm, Rect::new(7, 1, 8, 2));
    assert!(left[0] > 0.5, "the mask covers the wrapped sample");
    assert!(right[0] < 0.5, "the mask left the old edge");
}

/// A linked raster mask on a shape follows the raw delta, like the shape itself.
#[test]
fn translate_wrap_moves_a_shape_mask_by_the_raw_delta() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [2, 1, 3, 2]})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.layerMask.hideAll", json!({})).unwrap();
    s.edit("mask", |doc, _| {
        doc.layer_mut(id).unwrap().mask.as_mut().unwrap().surface.fill_rect(Rect::new(2, 1, 3, 2), &[1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 7, "dy": 0, "wrap": true})).unwrap();
    let l = doc(&s).layer(id).unwrap();
    let LayerContent::Shape(sh) = &l.content else { panic!("shape") };
    let photocraft_doc::LiveShape::Rect { rect, .. } = sh.live.as_ref().expect("live rect") else { panic!("rect") };
    assert_eq!([rect[0], rect[1]], [9.0, 1.0], "the shape kept the raw delta");
    let mask = &l.mask.as_ref().unwrap().surface;
    assert!(mask.sample_channel(9, 1, 0) > 0.9, "the mask followed the shape off-canvas");
    assert!(mask.sample_channel(1, 1, 0) < 0.1, "the mask did not wrap onto the opposite edge");
}

/// A linked vector mask that already sits outside the canvas stays there; wrapping it in would
/// reveal pixels the mask was hiding.
#[test]
fn translate_wrap_leaves_an_off_canvas_vector_mask_in_place() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = rect_layer(&mut s, Rect::new(1, 1, 2, 2));
    s.edit("mask", |doc, _| {
        doc.layer_mut(id).unwrap().vector_mask = Some(photocraft_doc::VectorMask::new(photocraft_vector::shapes::rect(-4.0, 1.0, 1.0, 1.0)));
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 1, "dy": 0, "wrap": true})).unwrap();
    let vm = doc(&s).layer(id).unwrap().vector_mask.as_ref().unwrap();
    let outside = photocraft_vector::vector_mask_values(vm, Rect::new(-4, 1, -3, 2));
    let on_canvas = photocraft_vector::vector_mask_values(vm, Rect::new(1, 1, 2, 2));
    assert!(outside[0] > 0.5, "the mask stayed off-canvas");
    assert!(on_canvas[0] < 0.5, "the mask did not fold onto previously hidden pixels");
}

/// Combine masks wrap as a handful of zone copies; repeating a nudge that crosses the edge must
/// not double the subpath count every time.
#[test]
fn wrap_path_caps_repeated_edge_crossings() {
    let tile = Rect::new(0, 0, 8, 4);
    let mut path = photocraft_vector::shapes::rect(7.0, 1.0, 1.0, 1.0);
    for _ in 0..20 {
        path = wrap_path(&path, 1, 0, tile);
    }
    assert!(path.subpaths.len() <= 8, "wrap copies stay bounded: {}", path.subpaths.len());
}

/// Shapes keep the raw delta, so a selection carried with them must too: wrapping it would leave
/// later selection-limited edits on the opposite edge.
#[test]
fn translate_wrap_does_not_fold_a_selection_of_shapes() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let a = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [1, 1, 2, 2]})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [3, 1, 4, 2]})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer": a.0, "mode": "add"})).unwrap();
    s.execute("select.rect", json!({"x": 1, "y": 1, "width": 3, "height": 1})).unwrap();
    s.execute("layer.translate", json!({"dx": 7, "dy": 0, "wrap": true, "selection": true})).unwrap();
    let sel = doc(&s).selection.as_ref().map(|m| m.content_bounds());
    assert_eq!(sel, Some(Rect::new(8, 1, 11, 2)), "the selection followed the shapes off-canvas");
    let xy = |id: LayerId| {
        let LayerContent::Shape(sh) = &doc(&s).layer(id).unwrap().content else { panic!("shape") };
        let photocraft_doc::LiveShape::Rect { rect, .. } = sh.live.as_ref().expect("live rect") else { panic!("rect") };
        [rect[0], rect[1]]
    };
    assert_eq!(xy(a), [8.0, 1.0]);
    assert_eq!(xy(b), [10.0, 1.0]);
}

/// #21860: a lone shape dragged with a selection carries it on the raw delta even when a raster
/// layer linked to it wraps, as the canvas showed the selection during the drag.
#[test]
fn translate_wrap_keeps_a_lone_shapes_selection_on_the_raw_delta_past_a_linked_raster() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let raster = rect_layer(&mut s, Rect::new(5, 1, 6, 2));
    let shape = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [1, 1, 2, 2]})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer": raster.0, "mode": "add"})).unwrap();
    s.execute("layer.linkLayers", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": shape.0})).unwrap();
    s.execute("select.rect", json!({"x": 1, "y": 1, "width": 2, "height": 1})).unwrap();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true, "selection": true})).unwrap();
    let sel = doc(&s).selection.as_ref().map(|m| m.content_bounds());
    assert_eq!(sel, Some(Rect::new(9, 1, 11, 2)), "the selection followed the shape a canvas over");
}

/// A group holding a shape keeps the carried selection on the raw delta when its raster child is
/// selected too: the group moves the child, so the child doesn't make the selection wrap.
#[test]
fn translate_wrap_keeps_a_mixed_groups_selection_on_the_raw_delta_with_its_child_selected() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let raster = rect_layer(&mut s, Rect::new(5, 1, 6, 2));
    s.execute("shape.create", json!({"kind": "rect", "rect": [1, 1, 2, 2]})).unwrap();
    s.execute("layer.select", json!({"layer": raster.0, "mode": "add"})).unwrap();
    s.execute("layer.groupLayers", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": raster.0, "mode": "add"})).unwrap();
    s.execute("select.rect", json!({"x": 1, "y": 1, "width": 2, "height": 1})).unwrap();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true, "selection": true})).unwrap();
    let sel = doc(&s).selection.as_ref().map(|m| m.content_bounds());
    assert_eq!(sel, Some(Rect::new(9, 1, 11, 2)), "the selection followed the group a canvas over");
}

/// A raster child dragged with a shape linked to its mixed group moves as part of that group, so
/// the carried selection keeps the raw delta, as the canvas showed it.
#[test]
fn translate_wrap_keeps_the_selection_on_the_raw_delta_when_a_link_carries_the_childs_group() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let raster = rect_layer(&mut s, Rect::new(5, 1, 6, 2));
    s.execute("shape.create", json!({"kind": "rect", "rect": [1, 1, 2, 2]})).unwrap();
    s.execute("layer.select", json!({"layer": raster.0, "mode": "add"})).unwrap();
    let group = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    let outside = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [3, 2, 1, 1]})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layer": group.0, "mode": "add"})).unwrap();
    s.execute("layer.linkLayers", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": raster.0})).unwrap();
    s.execute("layer.select", json!({"layer": outside.0, "mode": "add"})).unwrap();
    s.execute("select.rect", json!({"x": 1, "y": 1, "width": 2, "height": 1})).unwrap();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true, "selection": true})).unwrap();
    let sel = doc(&s).selection.as_ref().map(|m| m.content_bounds());
    assert_eq!(sel, Some(Rect::new(9, 1, 11, 2)), "the selection followed the group a canvas over");
}

/// A group that also holds a shape keeps its linked mask on the raw delta, so the mask still
/// covers the shape after a wrap move.
#[test]
fn translate_wrap_does_not_fold_a_mixed_group_mask() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let raster = rect_layer(&mut s, Rect::new(7, 1, 8, 2));
    s.execute("shape.create", json!({"kind": "rect", "rect": [2, 1, 3, 2]})).unwrap();
    s.execute("layer.select", json!({"layer": raster.0, "mode": "add"})).unwrap();
    s.execute("layer.groupLayers", json!({})).unwrap();
    let g = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.layerMask.hideAll", json!({})).unwrap();
    s.edit("mask", |doc, _| {
        doc.layer_mut(g).unwrap().mask.as_mut().unwrap().surface.fill_rect(Rect::new(7, 1, 8, 2), &[1.0]);
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"dx": 1, "dy": 0, "wrap": true})).unwrap();
    let mask = &doc(&s).layer(g).unwrap().mask.as_ref().unwrap().surface;
    assert!(mask.sample_channel(8, 1, 0) > 0.9, "the group mask followed the shape off-canvas");
    assert!(mask.sample_channel(0, 1, 0) < 0.1, "the group mask did not wrap onto the far edge");
}

/// Frame geometry is not a tile of samples. A whole-canvas wrap still moves the frame.
#[test]
fn translate_wrap_still_moves_a_frame() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "background": "transparent"})).unwrap();
    let id = LayerId(s.execute("layer.new.frame", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap()["layer"].as_u64().unwrap());
    let tx = |s: &Session| s.active().unwrap().doc.layer(id).unwrap().frame.as_ref().unwrap().transform.m[4];
    let before = tx(&s);
    let steps = s.active().unwrap().history.past_len();
    s.execute("layer.translate", json!({"dx": 8, "dy": 0, "wrap": true})).unwrap();
    assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "a framed layer still records a whole-canvas move");
    assert_eq!(tx(&s), before + 8.0, "the frame kept the raw delta");
}
