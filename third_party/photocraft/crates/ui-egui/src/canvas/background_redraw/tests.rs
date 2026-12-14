//! Background full CPU redraws (#4024): block order, the kept composites and the reduced first picture. The redraws on a device are in `gpu_tests`.

use super::*;
use serde_json::json;

#[test]
fn blocks_cover_the_document_once() {
    let bounds = Rect::new(0, 0, 2500, 1100);
    let b = blocks(bounds, BLOCK);
    assert_eq!(b.len(), 3 * 2);
    assert_eq!(b.iter().map(|r| r.width() as u64 * r.height() as u64).sum::<u64>(), 2500 * 1100);
    for (i, r) in b.iter().enumerate() {
        assert!(r.x0 % BLOCK == 0 && r.y0 % BLOCK == 0, "block {i} starts on the grid: {r:?}");
        assert!(b[i + 1..].iter().all(|o| o.intersect(r).is_empty()), "block {i} overlaps another");
    }
}

#[test]
fn visible_blocks_come_first_nearest_the_view_centre() {
    let b = blocks(Rect::new(0, 0, 4096, 4096), BLOCK);
    // The view shows the right half of the second block row.
    let visible = Rect::new(2100, 1100, 4000, 1900);
    let o = order(&b, 0..b.len(), visible);
    assert_eq!(o.len(), 16);
    let shown: Vec<usize> = (0..b.len()).filter(|&i| !b[i].intersect(&visible).is_empty()).collect();
    assert_eq!(shown.len(), 2);
    assert!(o[..2].iter().all(|i| shown.contains(i)), "{o:?}");
    // Then the block row's neighbours, the far corners last.
    assert!(o[14..].contains(&12), "the bottom-left corner is among the last: {o:?}");
    // Only the blocks asked for.
    assert_eq!(order(&b, [3, 9].into_iter(), visible).len(), 2);
}

/// The block geometry the small-document tests in `gpu_tests` rely on (#15370), checked where no
/// adapter is needed. Those tests return early when `gpu_app()` finds no GPU, so on such a machine
/// the production constants, the 4x3 grid of the small documents and the tile-size relation were
/// never checked (#15430). They are plain numbers and a pure function, so they run here, everywhere;
/// `gpu_tests` keeps only what needs a canvas.
#[test]
fn the_small_test_documents_keep_the_production_block_geometry() {
    use super::gpu_tests::{SMALL_BLOCK, SMALL_DEFER_PX, SMALL_H, SMALL_W};
    assert_eq!(crate::gpu_canvas::DEFER_PX, 4 * 1024 * 1024, "the production threshold itself: 4.19 MP, unchanged by these hooks");
    assert_eq!(BLOCK, 1024, "the production block side");
    assert_eq!(blocks(Rect::new(0, 0, SMALL_W as i32, SMALL_H as i32), SMALL_BLOCK).len(), 12, "the small document keeps a 4x3 grid of blocks");
    assert_eq!(blocks(Rect::new(0, 0, 4096, 3072), BLOCK).len(), 12, "like the 4096x3072 documents had at BLOCK");
    assert_eq!(SMALL_BLOCK, photocraft_geom::TILE_SIZE, "the test block is a whole render tile");
    assert!((SMALL_BLOCK as u32).is_power_of_two() && BLOCK % SMALL_BLOCK == 0, "and divides the production block, as BLOCK's own docs ask");
    assert!(SMALL_W as u64 * SMALL_H as u64 >= SMALL_DEFER_PX, "a full refresh of the small document still reaches the deferred branch");
    assert!((SMALL_BLOCK as u64) * (SMALL_BLOCK as u64) < SMALL_DEFER_PX, "and one block-sized corner edit is still drawn at once");
}

/// A kept composite of `doc`: `bytes` texels per block.
fn kept(doc: &Arc<Document>, bytes: usize) -> Kept {
    let all = blocks(doc.bounds(), BLOCK);
    let texels: Vec<Vec<u8>> = all.iter().map(|_| vec![1u8; bytes]).collect();
    Kept {
        doc: Arc::downgrade(doc),
        id: doc.id,
        display: 7,
        text_gamma: 1,
        format: eframe::wgpu::TextureFormat::Rgba8Unorm,
        bytes: (bytes * all.len()) as u64,
        blocks: all,
        texels,
    }
}

#[test]
fn kept_composites_come_back_only_for_the_exact_state_and_stay_bounded() {
    use eframe::wgpu::TextureFormat::{Rgba8Unorm, Rgba16Float};
    let mut a = Document::new("kept", photocraft_geom::Size::new(2000, 1500), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
    let mut layer = photocraft_doc::Layer::raster("one", a.pixel_format());
    if let photocraft_doc::LayerContent::Raster(s) = &mut layer.content {
        s.fill_rect(Rect::new(0, 0, 300, 300), &[0.2, 0.4, 0.6, 1.0]);
    }
    a.layers.push(layer);
    let a = Arc::new(a);
    let all = blocks(a.bounds(), BLOCK);
    let changed = |f: &dyn Fn(&mut Document)| {
        let mut d = (*a).clone();
        f(&mut d);
        Arc::new(d)
    };
    let mut cache = KeptComposites::default();
    cache.store(kept(&a, 4), &a, u64::MAX);
    // The same state hits, also as an equal document that isn't the same Arc (a restore after a solo).
    assert!(cache.find(&a, 7, 1, Rgba8Unorm, &all).is_some());
    assert!(cache.find(&Arc::new((*a).clone()), 7, 1, Rgba8Unorm, &all).is_some());
    // Any change to what the composite depends on misses.
    let hidden = changed(&|d| d.layers[0].visible = false);
    let faded = changed(&|d| d.layers[0].opacity = 0.5);
    let multiplied = changed(&|d| d.layers[0].blend = photocraft_color::BlendMode::Multiply);
    let painted = changed(&|d| {
        if let photocraft_doc::LayerContent::Raster(s) = &mut d.layers[0].content {
            s.fill_rect(Rect::new(10, 10, 11, 11), &[1.0, 0.0, 0.0, 1.0]);
        }
    });
    for (what, d) in [("visibility", &hidden), ("opacity", &faded), ("blend mode", &multiplied), ("pixels", &painted)] {
        assert!(cache.find(d, 7, 1, Rgba8Unorm, &all).is_none(), "{what} changed");
    }
    assert!(cache.find(&a, 8, 1, Rgba8Unorm, &all).is_none(), "another display transform");
    assert!(cache.find(&a, 7, 2, Rgba8Unorm, &all).is_none(), "another text gamma");
    assert!(cache.find(&a, 7, 1, Rgba16Float, &all).is_none(), "another texture format");
    assert!(cache.find(&a, 7, 1, Rgba8Unorm, &all[1..]).is_none(), "other blocks");
    // At most KEEP entries, the least recently used going first.
    cache.store(kept(&hidden, 4), &hidden, u64::MAX);
    assert!(cache.find(&a, 7, 1, Rgba8Unorm, &all).is_some());
    cache.store(kept(&faded, 4), &faded, u64::MAX);
    assert_eq!(cache.entries.len(), KEEP);
    assert!(cache.find(&hidden, 7, 1, Rgba8Unorm, &all).is_none(), "the least recently used went");
    assert!(cache.find(&a, 7, 1, Rgba8Unorm, &all).is_some() && cache.find(&faded, 7, 1, Rgba8Unorm, &all).is_some());
    // A stored entry makes the next frame take the cap again, over every kept document.
    cache.capped = (vec![(a.id, 1)], 1);
    cache.store(kept(&faded, 4), &faded, u64::MAX);
    assert_eq!(cache.capped, Default::default());
    // Storing a state again replaces its entry.
    cache.store(kept(&faded, 4), &faded, u64::MAX);
    assert_eq!(cache.entries.len(), 2);
    // The byte cap: a smaller one drops the oldest, and a composite over it isn't kept.
    let one = kept(&a, 4).bytes;
    cache.trim(one);
    assert_eq!(cache.entries.len(), 1);
    assert!(cache.bytes() <= one);
    cache.trim(0);
    cache.store(kept(&a, 4), &a, one - 1);
    assert!(cache.entries.is_empty(), "over the cap");
    // A closed document's composites go.
    cache.store(kept(&a, 4), &a, u64::MAX);
    cache.retain(|id| id != a.id);
    assert!(cache.entries.is_empty());
    // A state History no longer holds isn't kept alive: its entry is dead and goes.
    let gone = changed(&|d| d.layers[0].opacity = 0.25);
    cache.store(kept(&gone, 4), &gone, u64::MAX);
    let equal = Arc::new((*gone).clone());
    drop(gone);
    assert!(cache.find(&equal, 7, 1, Rgba8Unorm, &all).is_none(), "no strong reference to the drawn state");
    cache.trim(u64::MAX);
    assert!(cache.entries.is_empty());
}

#[test]
fn the_reduced_picture_goes_to_the_mip_level_the_view_samples() {
    // The canvas shader samples level -log2(scale) when zoomed out (trilinear between the two
    // around it): the picture goes to the finer one.
    assert_eq!(preview_level(1.0), None);
    assert_eq!(preview_level(0.6), None);
    assert_eq!(preview_level(0.5), Some(1));
    assert_eq!(preview_level(0.3), Some(1));
    assert_eq!(preview_level(0.25), Some(2));
    assert_eq!(preview_level(0.1), Some(3));
    assert_eq!(preview_level(0.01), Some(MAX_PREVIEW_LEVEL));
    for bad in [0.0, -0.5, f32::NAN, f32::INFINITY] {
        assert_eq!(preview_level(bad), None, "{bad}");
    }
    assert_eq!(reduce(Rect::new(0, 1024, 2600, 1700), 4), Rect::new(0, 256, 650, 425));
    assert_eq!(reduce(Rect::new(1024, 0, 2047, 5), 2), Rect::new(512, 0, 1024, 3));
}

#[test]
fn the_reduced_picture_covers_only_blocks_still_to_draw_in_view() {
    let b = blocks(Rect::new(0, 0, 8192, 4096), BLOCK);
    let all: Vec<usize> = (0..b.len()).collect();
    // Zoomed out over the whole document, or onto part of it.
    assert_eq!(preview_area(&b, &all, Rect::new(-500, -500, 9000, 5000)), Rect::new(0, 0, 8192, 4096));
    assert_eq!(preview_area(&b, &all, Rect::new(1500, 900, 3000, 2100)), Rect::new(1024, 0, 3072, 3072));
    // Blocks already drawn are left out, and a view of none of the rest gets no picture.
    let rest: Vec<usize> = all.iter().copied().filter(|&i| b[i].x0 >= 4096).collect();
    assert_eq!(preview_area(&b, &rest, Rect::new(0, 0, 9000, 5000)), Rect::new(4096, 0, 8192, 4096));
    assert!(preview_area(&b, &rest, Rect::new(0, 0, 2000, 2000)).is_empty());
}

#[test]
fn the_reduced_document_scales_what_is_measured_in_document_pixels() {
    use photocraft_doc::vector::{Path, Subpath, VectorMask};
    use photocraft_doc::{Effect, LayerMask};
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 800, "height": 600})).expect("new");
    s.execute("layer.new.layer", json!({})).expect("layer");
    s.execute("edit.fill", json!({"color": "#cc8844"})).expect("fill");
    s.execute("layer.layerStyle.dropShadow", json!({"distance": 12, "size": 16})).expect("shadow");
    let mut doc = (*s.active().expect("document").doc).clone();
    let l = doc.layers.last_mut().expect("layer");
    l.mask = Some(LayerMask { feather: 8.0, ..LayerMask::reveal_all() });
    l.vector_mask = Some(VectorMask { feather: 4.0, ..VectorMask::new(Path::new(vec![Subpath::polygon(&[(40.0, 40.0), (400.0, 40.0), (400.0, 320.0)])])) });
    // In a group too.
    let inner = l.clone();
    doc.layers.push(photocraft_doc::Layer::group("group", vec![inner]));
    let p = preview_document(&doc, 4);
    assert_eq!((p.size.width, p.size.height), (200, 150));
    for l in [&p.layers[1], &p.layers[2].children().expect("group")[0]] {
        match &l.effects.items[0] {
            Effect::DropShadow(sh) => assert_eq!((sh.distance, sh.size), (3.0, 4.0)),
            e => panic!("{e:?}"),
        }
        assert_eq!(l.mask.as_ref().map(|m| m.feather), Some(2.0));
        let v = l.vector_mask.as_ref().expect("vector mask");
        assert_eq!(v.feather, 1.0);
        let a = v.path.subpaths[0].knots[1].anchor;
        assert_eq!((a.x, a.y), (100.0, 10.0));
    }
    // The original is untouched.
    assert!(matches!(&doc.layers[1].effects.items[0], Effect::DropShadow(sh) if sh.size == 16.0));
}

#[test]
fn the_reduced_document_keeps_a_frame_s_mask_on_its_reduced_outline() {
    // A frame's vector mask is its outline, which the proxy already redraws at the reduced
    // size; scaled once more, the frame's picture was cut to a quarter of it.
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 800, "height": 600})).expect("new");
    s.execute("layer.new.frame", json!({"x": 80, "y": 40, "width": 400, "height": 320})).expect("frame");
    let doc = s.active().expect("doc").doc.clone();
    let p = preview_document(&doc, 4);
    let l = p.layers.iter().find(|l| l.frame.is_some()).expect("the frame layer");
    let outline = l.frame.as_ref().expect("frame").outline().control_bounds();
    let mask = l.vector_mask.as_ref().expect("the frame's mask").path.control_bounds();
    assert_eq!(mask, outline, "the mask is the reduced frame's outline");
    let full = doc.layers.iter().find(|l| l.frame.is_some()).and_then(|l| l.vector_mask.as_ref()).expect("full mask").path.control_bounds();
    let width = |b: Option<(f64, f64, f64, f64)>| b.map_or(0.0, |(x0, _, x1, _)| x1 - x0);
    assert!(width(mask) > 0.0 && width(mask) < width(full), "reduced");
}

#[test]
fn the_reduced_picture_of_a_stroked_styled_shape_matches_the_full_one() {
    // A stroked shape with an effect composites from its path (#5561 review): left at full
    // size, the reduced picture showed it four times too large.
    use photocraft_color::{Color, ColorMode, SampleType};
    use photocraft_doc::vector::{Path, ShapeLayer, ShapeStroke, Subpath};
    use photocraft_doc::{Effect, Fill};
    use photocraft_geom::Size;
    let mut doc = Document::with_background("shape", Size::new(256, 256), ColorMode::Rgb, SampleType::U8, Color::WHITE);
    let mut sh = ShapeLayer {
        path: Path::new(vec![Subpath::polygon(&[(16.0, 16.0), (144.0, 16.0), (144.0, 144.0), (16.0, 144.0)])]),
        fill: Some(Fill::Solid(Color::BLACK)),
        stroke: Some(ShapeStroke { width: 8.0, paint: Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), ..Default::default() }),
        // Feathered too: the blur is in document pixels.
        feather: 8.0,
        ..Default::default()
    };
    sh.cache = Some(photocraft_vector::render_shape(&sh, doc.pixel_format(), doc.bounds()));
    let mut layer = Layer::new("shape", LayerContent::Shape(sh));
    layer.effects.items = vec![Effect::default_drop_shadow()];
    doc.layers.push(layer);
    let full = photocraft_compose::render(&doc, doc.bounds());
    let p = preview_document(&doc, 4);
    let reduced = photocraft_compose::render(&p, p.bounds());
    // Every 4th pixel of the full picture, as the reduced one samples; only the anti-aliased
    // and blurred edges may differ.
    let differing = (0..64)
        .flat_map(|y| (0..64).map(move |x| (x, y)))
        .filter(|&(x, y)| reduced.px[y * 64 + x].iter().zip(&full.px[y * 4 * 256 + x * 4]).any(|(a, b)| (a - b).abs() > 0.1))
        .count();
    assert!(differing < 200, "{differing} of 4096 pixels differ");
    assert_eq!(reduced.px[48 * 64 + 48], full.px[192 * 256 + 192], "outside the shape");
    assert_eq!(reduced.px[20 * 64 + 20], full.px[80 * 256 + 80], "inside the shape");
}

#[test]
fn the_reduced_document_scales_the_pattern_tiles_of_effects() {
    // Glow pattern paint, bevel textures and pattern overlay phases are laid out in document
    // pixels too (#5561 review).
    use photocraft_doc::effects::{BevelTexture, FxCommon};
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 800, "height": 600})).expect("new");
    s.execute("layer.new.layer", json!({})).expect("layer");
    s.execute("edit.fill", json!({"color": "#cc8844"})).expect("fill");
    s.execute("layer.layerStyle.outerGlow", json!({})).expect("glow");
    s.execute("layer.layerStyle.bevelEmboss", json!({})).expect("bevel");
    let mut doc = (*s.active().expect("document").doc).clone();
    let l = doc.layers.last_mut().expect("layer");
    for e in &mut l.effects.items {
        match e {
            Effect::OuterGlow(g) => g.paint = FxPaint::Pattern { name: "p".into(), id: String::new(), scale: 2.0 },
            Effect::BevelEmboss(b) => {
                b.texture = Some(BevelTexture { name: "p".into(), id: String::new(), scale: 2.0, depth: 1.0, invert: false, link: true, phase: (8.0, 4.0) })
            }
            _ => {}
        }
    }
    l.effects.items.push(Effect::PatternOverlay {
        common: FxCommon::new(photocraft_color::BlendMode::Normal, 1.0),
        name: "p".into(),
        id: String::new(),
        scale: 2.0,
        angle: 0.0,
        link: true,
        phase: (8.0, 4.0),
    });
    let p = preview_document(&doc, 4);
    let items = &p.layers.last().expect("layer").effects.items;
    assert_eq!(items.len(), 3);
    for e in items {
        match e {
            Effect::OuterGlow(g) => assert!(matches!(g.paint, FxPaint::Pattern { scale: 0.5, .. }), "{:?}", g.paint),
            Effect::BevelEmboss(b) => {
                let t = b.texture.as_ref().expect("texture");
                assert_eq!((t.scale, t.phase), (0.5, (2.0, 1.0)));
            }
            Effect::PatternOverlay { scale, phase, .. } => assert_eq!((*scale, *phase), (0.5, (2.0, 1.0))),
            e => panic!("{e:?}"),
        }
    }
}

#[test]
fn the_reduced_picture_of_a_pattern_fill_matches_the_full_one() {
    // A pattern fill renders from its full-size tile (#5561 review): left at full scale, the
    // reduced picture's tiles were four times too large.
    use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::pattern::Pattern;
    use photocraft_geom::Size;
    let mut doc = Document::with_background("pattern", Size::new(256, 256), ColorMode::Rgb, SampleType::U8, Color::WHITE);
    // 16 × 16 tile, red left half, blue right, drawn at half size from x = 12.
    let mut tile = photocraft_raster::Surface::new(PixelFormat::RGBA8);
    tile.fill_rect(Rect::new(0, 0, 8, 16), &[1.0, 0.0, 0.0, 1.0]);
    tile.fill_rect(Rect::new(8, 0, 16, 16), &[0.0, 0.0, 1.0, 1.0]);
    let pat = Pattern::new("rb", tile, 16, 16);
    let fill = Fill::Pattern { name: "rb".into(), scale: 2.0, id: pat.id.clone(), angle: 0.0, link: false, phase: (12.0, 0.0) };
    doc.patterns.push(pat);
    doc.layers.push(Layer::new("pattern", LayerContent::Fill(fill)));
    let full = photocraft_compose::render(&doc, doc.bounds());
    let p = preview_document(&doc, 4);
    let reduced = photocraft_compose::render(&p, p.bounds());
    for x in 0..64 {
        let (a, b) = (reduced.px[10 * 64 + x], full.px[(10 * 4 + 2) * 256 + x * 4 + 2]);
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 0.01), "x = {x}: {a:?} vs {b:?}");
    }
}

#[test]
fn a_cached_pattern_fill_keeps_its_cache_in_the_reduced_picture() {
    use photocraft_color::{ColorMode, SampleType};
    use photocraft_doc::FillCache;
    use photocraft_geom::Size;
    let mut doc = Document::new("cached", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
    let fill = Fill::Pattern { name: "gone".into(), scale: 1.0, id: String::new(), angle: 0.0, link: true, phase: (8.0, 4.0) };
    let mut l = Layer::new("pattern", LayerContent::Fill(fill.clone()));
    l.fill_cache = Some(FillCache { fill, surface: photocraft_raster::Surface::with_default(doc.pixel_format(), &[0.0, 1.0, 0.0, 1.0]) });
    doc.layers.push(l);
    let p = preview_document(&doc, 4);
    let l = &p.layers[0];
    let LayerContent::Fill(f) = &l.content else { panic!("{:?}", l.content) };
    assert!(matches!(f, Fill::Pattern { scale, phase, .. } if *scale == 0.25 && *phase == (2.0, 1.0)), "{f:?}");
    assert_eq!(l.fill_cache.as_ref().map(|c| &c.fill), Some(f), "the cache still matches");
    // A stale cache that the scaled fill would match is dropped, not drawn.
    let stale = Fill::Pattern { name: "gone".into(), scale: 0.25, id: String::new(), angle: 0.0, link: true, phase: (2.0, 1.0) };
    if let Some(c) = &mut doc.layers[0].fill_cache {
        c.fill = stale;
    }
    assert!(preview_document(&doc, 4).layers[0].fill_cache.is_none());
}
