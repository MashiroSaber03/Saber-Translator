//! Stroke effects on shape layers: the outline, the vector stroke's place, gradient frames.

use super::*;
use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::vector::{Path, ShapeLayer, ShapeStroke, StrokeAlign, Subpath};
use photocraft_doc::{Contour, Effect, FxCommon, FxPaint, Gradient, GradientStyle, Layer, LayerContent, LayerMask, Shadow, StrokeFx, StrokePosition};
use photocraft_geom::Size;

const E: f32 = 2.0 / 255.0;

fn close4(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= E)
}

fn doc(w: u32, h: u32) -> Document {
    Document::with_background("t", Size::new(w, h), ColorMode::Rgb, SampleType::U8, Color::WHITE)
}

fn px(doc: &Document, x: i32, y: i32) -> [f32; 4] {
    render(doc, Rect::from_xywh(x, y, 1, 1)).px[0]
}

fn stroke(size: f32, position: StrokePosition, paint: FxPaint) -> Effect {
    Effect::Stroke(StrokeFx { common: FxCommon::new(BlendMode::Normal, 1.0), size, position, paint, overprint: false })
}

fn blue() -> FxPaint {
    FxPaint::Color(Color::rgb(0.0, 0.0, 1.0))
}

/// A shape layer over the square `x0..x1` with its Photoshop-style cached pixels.
fn shape(x0: f64, x1: f64, fill: Fill, stroke: Option<ShapeStroke>) -> Layer {
    let path = Path::new(vec![Subpath::polygon(&[(x0, x0), (x1, x0), (x1, x1), (x0, x1)])]);
    let mut sh = ShapeLayer { path, fill: Some(fill), stroke, live: None, cache: None, psd_raw: None, ..ShapeLayer::default() };
    sh.cache = Some(photocraft_vector::render_shape(&sh, PixelFormat::RGBA8, Rect::new(0, 0, 40, 40)));
    Layer::new("shape", LayerContent::Shape(sh))
}

fn gradient_shape(width: u32, height: u32) -> ShapeLayer {
    let (w, h) = (f64::from(width), f64::from(height));
    ShapeLayer {
        path: Path::new(vec![Subpath::polygon(&[(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])]),
        fill: Some(Fill::gradient(vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], 0.0, 1.0, GradientStyle::Linear, false)),
        stroke: Some(ShapeStroke { width: 4.0, ..ShapeStroke::default() }),
        live: None,
        cache: None,
        psd_raw: None,
        ..ShapeLayer::default()
    }
}

#[test]
fn split_stroked_gradient_with_effect_keeps_document_precision() {
    for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
        let mut d = Document::with_background("t", Size::new(4000, 40), ColorMode::Rgb, depth, Color::WHITE);
        let mut sh = gradient_shape(4000, 40);
        sh.cache = Some(photocraft_vector::render_shape(&sh, d.pixel_format(), d.bounds()));
        let mut layer = Layer::new("gradient shape", LayerContent::Shape(sh));
        layer.effects.items = vec![stroke(1.0, StrokePosition::Outside, blue())];
        d.layers.push(layer);
        let row = render(&d, Rect::from_xywh(0, 20, 4000, 1));
        let mut levels: Vec<u32> = row.px.iter().map(|p| (p[0] * 65535.0).round() as u32).collect();
        levels.sort_unstable();
        levels.dedup();
        if depth == SampleType::U8 {
            assert!(levels.len() <= 256, "8-bit control: {} levels", levels.len());
        } else {
            assert!(levels.len() > 3000, "{depth:?}: split gradient has only {} levels", levels.len());
        }
    }
}

#[test]
fn split_cache_keeps_same_shape_separate_at_each_document_depth() {
    let canvas = Rect::new(0, 0, 64, 8);
    let mut sh = gradient_shape(64, 8);
    // Keep the shape and cached tile identities identical while only the document depth changes.
    sh.cache = Some(photocraft_vector::render_shape(&sh, PixelFormat::RGBA32F, canvas));
    let mut layer = Layer::new("same shape", LayerContent::Shape(sh.clone()));
    layer.effects.items = vec![stroke(1.0, StrokePosition::Outside, blue())];
    for depth in [SampleType::U8, SampleType::U16, SampleType::F32, SampleType::U8] {
        let mut d = Document::with_background("t", Size::new(64, 8), ColorMode::Rgb, depth, Color::WHITE);
        d.layers.push(layer.clone());
        let expected = photocraft_vector::render_shape(&sh, PixelFormat::RGBA8.with_sample(depth), canvas).pixel(17, 4)[0];
        let actual = px(&d, 17, 4)[0];
        assert!((actual - expected).abs() < 1e-6, "{depth:?}: got {actual}, expected {expected}; split cache must include document depth");
    }
}

#[test]
fn outline_share_treats_stroke_and_shape_as_disjoint_areas() {
    // Outside the shape the stroke covers the pixel; inside it nothing.
    assert_eq!(effects::outline_share(0.0, 0.0), 1.0);
    assert_eq!(effects::outline_share(1.0, 0.3), 0.0);
    assert_eq!(effects::outline_share(1.0, 1.0), 0.0);
    // Beneath an opaque edge pixel the result ends opaque: share + l (1 - share) = 1 - cov + l.
    let (cov, l) = (0.6, 0.6);
    let s = effects::outline_share(cov, l);
    assert!((s + l * (1.0 - s) - (1.0 - cov + l).min(1.0)).abs() < 1e-6);
    // A faded fill keeps the edge part of the stroke only.
    let s = effects::outline_share(0.6, 0.0);
    assert!((s - 0.4).abs() < 1e-6);
    assert_eq!(effects::outline_share(0.5, 1.0), 1.0);
    assert!(effects::outline_share(f32::NAN, 0.5).is_finite() || effects::outline_share(f32::NAN, 0.5).is_nan());
}

#[test]
fn filled_shape_stroke_follows_the_outline_where_the_fill_fades_out() {
    let mut d = doc(40, 40);
    let mut transparent = Color::rgb(1.0, 0.0, 0.0);
    transparent.alpha = 0.0;
    let fade = Fill::gradient(vec![(0.0, Color::rgb(1.0, 0.0, 0.0)), (1.0, transparent)], 0.0, 1.0, GradientStyle::Linear, false);
    let mut l = shape(10.0, 30.0, fade, None);
    l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue()), stroke(2.0, StrokePosition::Inside, FxPaint::Color(Color::rgb(0.0, 1.0, 0.0)))];
    d.layers.push(l);
    // The opaque side and the faded side both carry the outside stroke along the path.
    assert!(close4(px(&d, 8, 20), [0.0, 0.0, 1.0, 1.0]), "{:?}", px(&d, 8, 20));
    assert!(close4(px(&d, 31, 20), [0.0, 0.0, 1.0, 1.0]), "{:?}", px(&d, 31, 20));
    // ... and the inside stroke, even where the fill is transparent.
    assert!(close4(px(&d, 28, 20), [0.0, 1.0, 0.0, 1.0]), "{:?}", px(&d, 28, 20));
    // Between them the faded fill shows the background.
    assert!(px(&d, 25, 20)[0] > 0.9 && px(&d, 25, 20)[1] > 0.5, "{:?}", px(&d, 25, 20));
}

#[test]
fn outside_stroke_fills_the_rest_of_a_shapes_edge_pixel() {
    // The right edge at x = 30.5 covers half of column 30: an opaque fill and the stroke beneath
    // it end opaque there (no seam of backdrop between them).
    let mut d = Document::new("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8);
    let mut l = shape(10.0, 30.5, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), None);
    l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue())];
    d.layers.clear();
    d.layers.push(l);
    let p = px(&d, 30, 20);
    assert!((p[3] - 1.0).abs() <= E, "{p:?}");
    assert!((p[0] - 0.5).abs() <= 0.02 && (p[2] - 0.5).abs() <= 0.02, "{p:?}");
}

#[test]
fn zero_layer_fill_leaves_the_shapes_vector_stroke_visible() {
    let mut d = doc(40, 40);
    let stroke = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::BLACK), ..ShapeStroke::default() };
    let mut layer = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(stroke));
    layer.fill_opacity = 0.0;
    d.layers.push(layer);

    assert!(close4(px(&d, 20, 20), [1.0; 4]), "the fill should reveal the white backdrop");
    let edge = px(&d, 12, 20);
    assert!(close4(edge, [0.0, 0.0, 0.0, 1.0]), "the vector stroke should still be black: {edge:?}");
}

#[test]
fn cached_pattern_interior_takes_fill_without_fading_the_vector_stroke() {
    let mut d = doc(40, 40);
    let stroke = ShapeStroke { width: 4.0, opacity: 0.5, align: StrokeAlign::Inside, paint: Fill::Solid(Color::BLACK), ..ShapeStroke::default() };
    // Model the combined fill and stroke pixels stored by a pattern-filled PSD.
    let path = Path::new(vec![Subpath::polygon(&[(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)])]);
    let mut sh = ShapeLayer { path, fill: Some(Fill::Solid(Color::rgb(1.0, 0.0, 0.0))), stroke: Some(stroke), ..ShapeLayer::default() };
    sh.cache = Some(photocraft_vector::render_shape(&sh, PixelFormat::RGBA8, d.bounds()));
    sh.fill = Some(Fill::Pattern { name: "pattern".into(), id: "pattern".into(), scale: 1.0, angle: 0.0, link: true, phase: (0.0, 0.0) });
    let mut layer = Layer::new("shape", LayerContent::Shape(sh));
    layer.fill_opacity = 0.0;
    d.layers.push(layer);
    let interior = px(&d, 20, 20);
    let edge = px(&d, 12, 20);
    assert!(close4(interior, [1.0; 4]), "cached pattern leaked through zero Fill: {interior:?}");
    assert!(close4(edge, [0.5, 0.5, 0.5, 1.0]), "only the translucent black stroke should remain: {edge:?}");

    d.layers[1].fill_opacity = 0.5;
    let interior = px(&d, 20, 20);
    let edge = px(&d, 12, 20);
    assert!(close4(interior, [1.0, 0.5, 0.5, 1.0]), "partial Fill should show the cached pattern: {interior:?}");
    assert!(close4(edge, [0.5, 0.25, 0.25, 1.0]), "the pattern should show behind the stroke: {edge:?}");
}

#[test]
fn layer_fill_scales_the_interior_while_opacity_and_mask_scale_the_vector_stroke() {
    let mut d = doc(40, 40);
    let stroke = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::BLACK), ..ShapeStroke::default() };
    let mut layer = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(stroke));
    layer.fill_opacity = 0.5;
    layer.opacity = 0.5;
    let mut mask = LayerMask::reveal_all();
    mask.surface = photocraft_raster::Surface::with_default(PixelFormat::GRAY8, &[0.5]);
    layer.mask = Some(mask);
    d.layers.push(layer);

    assert!(close4(px(&d, 20, 20), [1.0, 0.875, 0.875, 1.0]));
    let edge = px(&d, 12, 20);
    assert!(close4(edge, [0.75, 0.75, 0.75, 1.0]), "the stroke should take the mask and layer opacity once: {edge:?}");
}

#[test]
fn zero_layer_fill_preserves_the_vector_stroke_on_a_clipped_shape() {
    let mut d = doc(40, 40);
    let base = Color::rgb(0.2, 0.5, 0.8);
    d.layers.push(shape(0.0, 24.0, Fill::Solid(base), None));
    let stroke = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::BLACK), ..ShapeStroke::default() };
    let mut layer = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(stroke));
    layer.fill_opacity = 0.0;
    layer.clipped = true;
    d.layers.push(layer);

    assert!(close4(px(&d, 20, 20), [0.2, 0.5, 0.8, 1.0]), "the cleared interior should reveal the colored clipping base");
    assert!(close4(px(&d, 28, 20), [1.0; 4]), "the stroke should stay inside the clipping base");
    let edge = px(&d, 12, 20);
    assert!(close4(edge, [0.0, 0.0, 0.0, 1.0]), "the clipped stroke should still be black: {edge:?}");
}

#[test]
fn zero_layer_fill_keeps_the_vector_stroke_with_drop_shadow() {
    let mut d = doc(40, 40);
    let stroke = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::BLACK), ..ShapeStroke::default() };
    let mut layer = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(stroke));
    layer.fill_opacity = 0.0;
    layer.effects.items.push(Effect::DropShadow(Shadow {
        common: FxCommon::new(BlendMode::Normal, 1.0),
        color: Color::rgb(0.0, 0.0, 1.0),
        angle: 180.0,
        distance: 6.0,
        size: 0.0,
        use_global_light: false,
        spread: 0.0,
        contour: Contour::Linear,
        anti_alias: false,
        noise: 0.0,
        knocks_out: true,
    }));
    d.layers.push(layer);

    assert!(close4(px(&d, 12, 20), [0.0, 0.0, 0.0, 1.0]), "drop shadow should leave the vector stroke in front");
    let outside = px(&d, 33, 20);
    assert!(close4(outside, [0.0, 0.0, 1.0, 1.0]), "the shadow should still paint beyond the shape: {outside:?}");
}

#[test]
fn zero_fill_special_blends_keep_the_stroke_with_transparency_shapes_on_or_off() {
    let bg = Color::rgb(0.4, 0.5, 0.6);
    let ink = Color::rgb(0.8, 0.7, 0.3);
    for mode in [BlendMode::Difference, BlendMode::ColorDodge] {
        let mut d = Document::with_background("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8, bg);
        let stroke = ShapeStroke { width: 4.0, opacity: 0.5, align: StrokeAlign::Inside, paint: Fill::Solid(ink), ..ShapeStroke::default() };
        let mut layer = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(stroke));
        layer.blend = mode;
        d.layers.push(layer);
        let backdrop = px(&d, 1, 1);
        d.layers[1].fill_opacity = 0.0;
        let shaped_edge = px(&d, 12, 20);
        for transparency_shapes in [true, false] {
            d.layers[1].advanced.transparency_shapes = transparency_shapes;
            d.layers[1].fill_opacity = 0.0;
            assert!(close4(px(&d, 20, 20), backdrop), "{mode:?}: the zero-Fill interior should be clear");
            let edge = px(&d, 12, 20);
            assert!(
                if mode == BlendMode::Difference { edge[1] < backdrop[1] - E } else { edge[0] > backdrop[0] + E },
                "{mode:?}: the zero-Fill stroke should still use the layer's blend mode"
            );
            assert!(close4(edge, shaped_edge), "{mode:?}: the remaining stroke keeps its own coverage with Transparency Shapes Layer off");
            // Do not require today's stroke colour at positive Fill. The special blend equations
            // still handle those settings, and their shape stroke behaviour needs a reference.
            d.layers[1].fill_opacity = 0.5;
            assert!(!close4(px(&d, 20, 20), backdrop), "{mode:?}: nonzero Fill should affect the interior");
        }
    }
}

#[test]
fn zero_layer_fill_keeps_the_vector_stroke_above_an_interior_effect() {
    let mut d = doc(40, 40);
    let stroke = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::BLACK), ..ShapeStroke::default() };
    let mut layer = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(stroke));
    layer.fill_opacity = 0.0;
    layer.effects.items = vec![Effect::ColorOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), color: Color::rgb(0.0, 0.0, 1.0) }];
    d.layers.push(layer);

    assert!(close4(px(&d, 20, 20), [0.0, 0.0, 1.0, 1.0]), "the overlay should remain visible");
    let edge = px(&d, 12, 20);
    assert!(close4(edge, [0.0, 0.0, 0.0, 1.0]), "the stroke should stay above the overlay: {edge:?}");
}

#[test]
fn vector_stroke_stays_above_interior_effects_and_below_the_stroke_effect() {
    let mut d = doc(40, 40);
    let vs = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::rgb(0.0, 1.0, 0.0)), ..ShapeStroke::default() };
    let mut l = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(vs));
    l.effects.items = vec![
        Effect::ColorOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), color: Color::rgb(0.0, 0.0, 1.0) },
        stroke(1.0, StrokePosition::Inside, FxPaint::Color(Color::rgb(1.0, 1.0, 0.0))),
    ];
    d.layers.push(l);
    assert!(close4(px(&d, 10, 20), [1.0, 1.0, 0.0, 1.0]), "stroke effect on top: {:?}", px(&d, 10, 20));
    assert!(close4(px(&d, 12, 20), [0.0, 1.0, 0.0, 1.0]), "vector stroke over the overlay: {:?}", px(&d, 12, 20));
    assert!(close4(px(&d, 20, 20), [0.0, 0.0, 1.0, 1.0]), "overlay on the fill: {:?}", px(&d, 20, 20));
}

#[test]
fn a_stroked_shapes_mask_applies_to_fill_and_stroke_together() {
    let mut d = Document::new("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8);
    d.layers.clear();
    let vs = ShapeStroke { width: 4.0, align: StrokeAlign::Inside, paint: Fill::Solid(Color::rgb(0.0, 1.0, 0.0)), ..ShapeStroke::default() };
    let mut l = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(vs));
    let mut m = LayerMask::reveal_all();
    m.surface = photocraft_raster::Surface::with_default(PixelFormat::GRAY8, &[0.5]);
    l.mask = Some(m);
    let mut clip = Layer::raster("clip", PixelFormat::RGBA8);
    clip.surface_mut().unwrap().fill_rect(Rect::new(0, 0, 40, 40), &[0.0, 0.0, 1.0, 1.0]);
    clip.clipped = true;
    d.layers.push(l.clone());
    d.layers.push(clip.clone());
    // On the vector stroke: the stroke's colour at the mask's 50 %, not 75 %.
    let p = px(&d, 12, 20);
    assert!(close4(p, [0.0, 1.0, 0.0, 0.5]), "{p:?}");
    // With effects too.
    l.effects.items = vec![Effect::ColorOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), color: Color::rgb(1.0, 1.0, 1.0) }];
    d.layers = vec![l.clone()].into();
    let p = px(&d, 12, 20);
    assert!(close4(p, [0.0, 1.0, 0.0, 0.5]), "without clipped layers: {p:?}");
    d.layers = vec![l, clip].into();
    let p = px(&d, 12, 20);
    assert!(close4(p, [0.0, 1.0, 0.0, 0.5]), "{p:?}");
}

#[test]
fn gradient_stroke_spans_the_strokes_extent() {
    let mut d = doc(40, 40);
    let mut l = Layer::raster("sq", PixelFormat::RGBA8);
    l.surface_mut().unwrap().fill_rect(Rect::new(10, 10, 30, 30), &[1.0, 0.0, 0.0, 1.0]);
    let g = Gradient { stops: vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], angle: 90.0, ..Gradient::default() };
    l.effects.items = vec![stroke(4.0, StrokePosition::Outside, FxPaint::Gradient(g))];
    d.layers.push(l);
    // The frame is the square grown by 3 px (7..33), laid out like every linear gradient
    // (fill_layout::gradient_layout); the layer's own bounds would give other values.
    let t_in = |frame: Rect, x: i32, y: i32| {
        let (a, s, o) = crate::fill_layout::gradient_layout(GradientStyle::Linear, 90.0, 1.0, (0.0, 0.0), frame);
        effects::gradient_t(GradientStyle::Linear, a, s, false, o, frame, x as f32 + 0.5, y as f32 + 0.5)
    };
    let (stroke_frame, layer_frame) = (Rect::new(7, 7, 33, 33), Rect::new(10, 10, 30, 30));
    for y in [7, 9, 31, 32] {
        let p = px(&d, 20, y);
        assert!((p[0] - t_in(stroke_frame, 20, y)).abs() <= 0.01, "row {y}: {p:?}");
    }
    assert!((t_in(stroke_frame, 20, 9) - t_in(layer_frame, 20, 9)).abs() > 0.05);
}

#[test]
fn several_strokes_stack_top_instance_first() {
    // Multiple instances: the first listed is on top; an outer wider stroke shows past it.
    let mut d = doc(60, 60);
    let mut l = Layer::raster("sq", PixelFormat::RGBA8);
    l.surface_mut().unwrap().fill_rect(Rect::new(20, 20, 40, 40), &[1.0, 0.0, 0.0, 1.0]);
    l.effects.items = vec![
        stroke(2.0, StrokePosition::Outside, FxPaint::Color(Color::rgb(0.0, 1.0, 0.0))),
        stroke(5.0, StrokePosition::Outside, blue()),
        stroke(2.0, StrokePosition::Inside, FxPaint::Color(Color::rgb(1.0, 1.0, 0.0))),
    ];
    d.layers.push(l);
    assert!(close4(px(&d, 19, 30), [0.0, 1.0, 0.0, 1.0]));
    assert!(close4(px(&d, 16, 30), [0.0, 0.0, 1.0, 1.0]));
    assert!(close4(px(&d, 20, 30), [1.0, 1.0, 0.0, 1.0]));
    assert!(close4(px(&d, 14, 30), [1.0; 4]));
}

#[test]
fn hairline_vector_stroke_keeps_the_files_edge_pixel_colour() {
    // The file's shape was snapped to whole pixels (Align Edges) with a 0.25 px stroke: its edge
    // pixels are opaque and mostly fill. Our path sits off the pixel grid, so our fill covers only
    // part of an edge pixel; fitting the stroke to the file's pixels must keep their colour there,
    // not paint the edge in the stroke's full colour. At every depth.
    for (sample, fmt, edge, fill) in [
        (SampleType::U8, PixelFormat::RGBA8, 0.86, 1.0),
        (SampleType::U16, PixelFormat::RGBA16, 0.86, 1.0),
        (SampleType::F32, PixelFormat::RGBA32F, 0.86, 1.0),
        (SampleType::F32, PixelFormat::RGBA32F, 2.0, 2.0),
    ] {
        let mut d = Document::with_background("t", Size::new(40, 40), ColorMode::Rgb, sample, Color::WHITE);
        let vs = ShapeStroke { width: 0.25, paint: Fill::Solid(Color::rgb(0.48, 0.48, 0.48)), ..ShapeStroke::default() };
        let path = Path::new(vec![Subpath::polygon(&[(10.3, 10.3), (29.7, 10.3), (29.7, 29.7), (10.3, 29.7)])]);
        let mut cache = photocraft_raster::Surface::new(fmt);
        cache.fill_rect(Rect::new(10, 10, 30, 30), &[edge, edge, edge, 1.0]);
        cache.fill_rect(Rect::new(11, 11, 29, 29), &[fill, fill, fill, 1.0]);
        let sh = ShapeLayer {
            path,
            fill: Some(Fill::Solid(Color::rgb(fill, fill, fill))),
            stroke: Some(vs),
            live: None,
            cache: Some(cache),
            psd_raw: None,
            ..ShapeLayer::default()
        };
        let mut l = Layer::new("shape", LayerContent::Shape(sh));
        // Any layer effect sends the shape through the fill/stroke split.
        l.effects.items = vec![Effect::default_drop_shadow()];
        d.layers.push(l);
        for (x, y) in [(10, 20), (29, 20), (20, 10), (20, 29)] {
            let p = px(&d, x, y);
            assert!(close4(p, [edge, edge, edge, 1.0]), "{sample:?} edge pixel ({x}, {y}): {p:?}");
        }
        // The interior keeps the fill.
        assert!(close4(px(&d, 20, 20), [fill, fill, fill, 1.0]), "{sample:?} {:?}", px(&d, 20, 20));
    }
}

#[test]
fn outside_stroke_on_raster_layer_does_not_paint_inside_opaque_pixels() {
    let mut d = doc(40, 40);
    let mut pixels = photocraft_raster::Surface::new(PixelFormat::RGBA8);
    pixels.fill_rect(Rect::new(15, 15, 25, 25), &[1.0, 0.0, 0.0, 1.0]);
    let mut l = Layer::new("raster", LayerContent::Raster(pixels));
    l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue())];
    d.layers.push(l);
    let center = px(&d, 20, 20);
    assert!(close4(center, [1.0, 0.0, 0.0, 1.0]), "interior must stay red, got: {center:?}");
    let stroke_pixel = px(&d, 13, 20);
    assert!(close4(stroke_pixel, [0.0, 0.0, 1.0, 1.0]), "outside stroke must be blue, got: {stroke_pixel:?}");
}

/// Beneath an opaque pixel the Outside stroke has no share, so a Multiply layer blended as a
/// group with its interior effects (where the layer's mode meets what lies beneath it inside the
/// style) multiplies the backdrop there, not the stroke colour (red × blue would be black), for a
/// raster layer and a filled shape alike.
#[test]
fn outside_stroke_under_multiply_layer_leaves_interior_to_backdrop() {
    let mut pixels = photocraft_raster::Surface::new(PixelFormat::RGBA8);
    pixels.fill_rect(Rect::new(15, 15, 25, 25), &[1.0, 0.0, 0.0, 1.0]);
    let layers = [("raster", Layer::new("raster", LayerContent::Raster(pixels))), ("shape", shape(15.0, 25.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), None))];
    for (what, mut l) in layers {
        let mut d = doc(40, 40);
        l.blend = BlendMode::Multiply;
        l.advanced.blend_interior = true;
        l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue())];
        d.layers.push(l);
        let center = px(&d, 20, 20);
        assert!(close4(center, [1.0, 0.0, 0.0, 1.0]), "{what}: interior must be red × white, got: {center:?}");
        let stroke_pixel = px(&d, 13, 20);
        assert!(close4(stroke_pixel, [0.0, 0.0, 1.0, 1.0]), "{what}: outside stroke must be blue, got: {stroke_pixel:?}");
    }
}

#[test]
fn outside_stroke_on_zero_fill_raster_layer_keeps_interior_clear() {
    let mut d = Document::new("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8);
    let mut pixels = photocraft_raster::Surface::new(PixelFormat::RGBA8);
    pixels.fill_rect(Rect::new(15, 15, 25, 25), &[1.0, 0.0, 0.0, 1.0]);
    let mut l = Layer::new("raster", LayerContent::Raster(pixels));
    l.fill_opacity = 0.0;
    l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue())];
    d.layers.push(l);
    let center = px(&d, 20, 20);
    assert_eq!(center[3], 0.0, "interior with 0% fill must stay clear: {center:?}");
    let stroke_pixel = px(&d, 13, 20);
    assert!(close4(stroke_pixel, [0.0, 0.0, 1.0, 1.0]), "outside stroke must be blue: {stroke_pixel:?}");
}

#[test]
fn outside_stroke_on_partial_fill_raster_layer_keeps_interior_free_of_stroke() {
    let mut d = Document::new("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8);
    let mut pixels = photocraft_raster::Surface::new(PixelFormat::RGBA8);
    pixels.fill_rect(Rect::new(15, 15, 25, 25), &[1.0, 0.0, 0.0, 1.0]);
    let mut l = Layer::new("raster", LayerContent::Raster(pixels));
    l.fill_opacity = 0.5;
    l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue())];
    d.layers.push(l);
    let center = px(&d, 20, 20);
    assert!(close4(center, [1.0, 0.0, 0.0, 0.5]), "interior must be 50% red: {center:?}");
    let stroke_pixel = px(&d, 13, 20);
    assert!(close4(stroke_pixel, [0.0, 0.0, 1.0, 1.0]), "outside stroke must be blue: {stroke_pixel:?}");
}

/// #9048: an inverted shape fills on past the canvas, so its canvas border is no edge. With
/// Fill 0 % and an Outside stroke inside a group with an Outer Bevel, Photoshop strokes and bevels
/// only the hole; the canvas edges stay as the backdrop (black).
#[test]
fn inverted_shape_effects_have_no_edge_at_the_canvas_border() {
    let mut d = Document::with_background("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8, Color::BLACK);
    let mut l = shape(12.0, 28.0, Fill::Solid(Color::BLACK), None);
    if let LayerContent::Shape(sh) = &mut l.content {
        sh.path.inverted = true;
        sh.cache = Some(photocraft_vector::render_shape(sh, PixelFormat::RGBA8, Rect::new(0, 0, 40, 40)));
    }
    l.fill_opacity = 0.0;
    l.effects.items = vec![stroke(4.0, StrokePosition::Outside, FxPaint::Color(Color::BLACK))];
    let mut g = Layer::group("g", vec![l]);
    g.effects.items = vec![Effect::BevelEmboss(photocraft_doc::Bevel {
        enabled: true,
        style: photocraft_doc::BevelStyle::OuterBevel,
        technique: photocraft_doc::BevelTechnique::Smooth,
        depth: 1.5,
        up: true,
        size: 6.0,
        soften: 0.0,
        angle: 58.0,
        altitude: 25.0,
        use_global_light: false,
        gloss_contour: photocraft_doc::Contour::Linear,
        gloss_anti_alias: false,
        highlight: FxCommon::new(BlendMode::Screen, 0.75),
        highlight_color: Color::WHITE,
        shadow: FxCommon::new(BlendMode::Multiply, 0.75),
        shadow_color: Color::BLACK,
        contour: None,
        texture: None,
    })];
    d.layers.push(g);
    for (x, y) in [(20, 1), (20, 38), (1, 20), (38, 20), (38, 38), (1, 1)] {
        assert!(close4(px(&d, x, y), [0.0, 0.0, 0.0, 1.0]), "canvas edge ({x},{y}) lit: {:?}", px(&d, x, y));
    }
    // The hole's edge is still bevelled (the light comes from the upper right).
    let lit = (12..28).map(|x| px(&d, x, 10)[0]).fold(0.0f32, f32::max);
    assert!(lit > 0.2, "the hole's top edge is lit: {lit}");
}

/// An inverted shape's vector stroke under a partial layer mask: the effect shape is the mask ×
/// (fill ∪ stroke), the mask applied once. In the hole the fill is 0 and the stroke (at 50 %
/// opacity) 0.5, so at a 50 % mask the layer's alpha there is 0.25, not 0.3125.
#[test]
fn inverted_shapes_masked_vector_stroke_is_masked_once() {
    let mut d = Document::new("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8);
    d.layers.clear();
    let vs = ShapeStroke { width: 4.0, align: StrokeAlign::Outside, opacity: 0.5, paint: Fill::Solid(Color::rgb(0.0, 1.0, 0.0)), ..ShapeStroke::default() };
    let mut l = shape(10.0, 30.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), Some(vs));
    if let LayerContent::Shape(sh) = &mut l.content {
        sh.path.inverted = true;
        sh.cache = Some(photocraft_vector::render_shape(sh, PixelFormat::RGBA8, Rect::new(0, 0, 40, 40)));
    }
    let mut m = LayerMask::reveal_all();
    m.surface = photocraft_raster::Surface::with_default(PixelFormat::GRAY8, &[0.5]);
    l.mask = Some(m);
    l.effects.items = vec![Effect::ColorOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), color: Color::rgb(1.0, 1.0, 1.0) }];
    d.layers.push(l);
    let p = px(&d, 12, 20);
    assert!(close4(p, [0.0, 1.0, 0.0, 0.25]), "the stroke in the hole at the mask's 50 %: {p:?}");
}

/// An inverted shape's hole that crosses the canvas border, at a Density below 100 %: past the
/// canvas the fill's coverage is as soft as inside it, so the border isn't an edge of the hole.
/// At 0 % the fill covers the hole too: no Inside stroke anywhere; at 25 % the border of the hole
/// is stroked as the rest of it.
#[test]
fn soft_inverted_shapes_hole_has_no_edge_at_the_canvas_border() {
    for density in [0.0f32, 0.25] {
        let mut d = Document::with_background("t", Size::new(40, 40), ColorMode::Rgb, SampleType::U8, Color::BLACK);
        let mut path = Path::new(vec![Subpath::polygon(&[(12.0, -20.0), (28.0, -20.0), (28.0, 20.0), (12.0, 20.0)])]);
        path.inverted = true;
        let mut sh = ShapeLayer { path, fill: Some(Fill::Solid(Color::BLACK)), density, ..ShapeLayer::default() };
        sh.cache = Some(photocraft_vector::render_shape(&sh, PixelFormat::RGBA8, Rect::new(0, 0, 40, 40)));
        let mut l = Layer::new("shape", LayerContent::Shape(sh));
        l.fill_opacity = 0.0;
        l.effects.items = vec![stroke(4.0, StrokePosition::Inside, FxPaint::Color(Color::WHITE))];
        d.layers.push(l);
        let deep = px(&d, 20, 10);
        for y in [0, 1, 2] {
            let p = px(&d, 20, y);
            assert!(close4(p, deep), "density {density}: border pixel (20,{y}) {p:?} vs (20,10) {deep:?}");
        }
        if density == 0.0 {
            assert!(close4(deep, [0.0, 0.0, 0.0, 1.0]), "density 0 covers the hole: {deep:?}");
        }
    }
}

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

fn assert_pixels(d: &Document, expected: &[((i32, i32), [f32; 4])]) {
    for &((x, y), want) in expected {
        let got = px(d, x, y);
        assert!(close4(got, want), "({x},{y}): {got:?}, expected {want:?}");
    }
}

/// #9048 changes only inverted shapes: a plain shape that runs off the canvas keeps its effects as
/// before. Its fill reaches the canvas corner with no stroke there, and the Outside stroke follows
/// only the edges inside the canvas.
#[test]
fn normal_shape_at_the_canvas_edge_keeps_its_effects() {
    let mut d = doc(40, 40);
    let mut l = shape(-10.0, 14.0, Fill::Solid(Color::rgb(1.0, 0.0, 0.0)), None);
    l.effects.items = vec![stroke(4.0, StrokePosition::Outside, blue())];
    d.layers.push(l);
    assert_pixels(
        &d,
        &[
            ((0, 0), RED),
            ((0, 7), RED),
            ((7, 0), RED),
            ((13, 13), RED),
            ((15, 0), BLUE),
            ((0, 15), BLUE),
            ((17, 7), BLUE),
            ((15, 15), BLUE),
            ((19, 7), WHITE),
            ((7, 19), WHITE),
            ((30, 30), WHITE),
        ],
    );
}

/// #9048 for an effect inside the shape: an inverted shape's Inside stroke runs around the hole,
/// within the fill, and not along the canvas border, where the fill goes on past the canvas.
#[test]
fn inverted_shapes_inside_stroke_has_no_edge_at_the_canvas_border() {
    let mut d = doc(40, 40);
    let mut l = shape(12.0, 28.0, Fill::Solid(Color::BLACK), None);
    if let LayerContent::Shape(sh) = &mut l.content {
        sh.path.inverted = true;
        sh.cache = Some(photocraft_vector::render_shape(sh, PixelFormat::RGBA8, Rect::new(0, 0, 40, 40)));
    }
    l.effects.items = vec![stroke(3.0, StrokePosition::Inside, blue())];
    d.layers.push(l);
    assert_pixels(
        &d,
        &[
            // The canvas border is fill, not stroke.
            ((0, 0), BLACK),
            ((20, 0), BLACK),
            ((20, 1), BLACK),
            ((0, 20), BLACK),
            ((39, 20), BLACK),
            ((20, 39), BLACK),
            ((39, 39), BLACK),
            // The stroke rings the hole, inside the fill; the hole shows the backdrop.
            ((10, 20), BLUE),
            ((29, 20), BLUE),
            ((20, 10), BLUE),
            ((20, 29), BLUE),
            ((6, 20), BLACK),
            ((20, 20), WHITE),
        ],
    );
}

/// An inverted shape whose layer mask stops short of the canvas border: the layer doesn't reach the
/// border, so the Outside stroke runs around the mask's edge (and into the hole), and the canvas
/// border stays the backdrop.
#[test]
fn inverted_shape_masked_short_of_the_border_strokes_the_mask_edge() {
    let mut d = doc(40, 40);
    let mut l = shape(14.0, 26.0, Fill::Solid(Color::BLACK), None);
    if let LayerContent::Shape(sh) = &mut l.content {
        sh.path.inverted = true;
        sh.cache = Some(photocraft_vector::render_shape(sh, PixelFormat::RGBA8, Rect::new(0, 0, 40, 40)));
    }
    let mut m = LayerMask::hide_all();
    for y in 6..34 {
        for x in 6..34 {
            m.surface.write_pixel(x, y, &[1.0]);
        }
    }
    l.mask = Some(m);
    l.effects.items = vec![stroke(3.0, StrokePosition::Outside, blue())];
    d.layers.push(l);
    assert_pixels(
        &d,
        &[
            ((0, 0), WHITE),
            ((20, 0), WHITE),
            ((1, 20), WHITE),
            ((39, 20), WHITE),
            ((20, 39), WHITE),
            ((4, 20), BLUE),
            ((35, 20), BLUE),
            ((20, 4), BLUE),
            ((10, 20), BLACK),
            ((15, 20), BLUE),
            ((20, 20), WHITE),
        ],
    );
}
