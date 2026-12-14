use super::composite::{adjustment_quantum, blend_into};
use super::ctx::Ctx;
use super::extents::{effect_shape, effects_reach, mask_vals, recycle_mask};
use super::fx_cache::effect_maps;
use super::{
    BlendMode, Buffer, BufferAlloc, Document, Fill, InfallibleBufferAlloc, Layer, LayerContent, Pattern, Rect, Surface, bounds, effects, gradient_fill,
    pattern, shape_split,
};

/// Tile size for parallel rendering (tile results are independent).
pub const RENDER_TILE: i32 = 256;

#[cfg(test)]
#[test]
fn scratch_reuse_preserves_pixels() {
    // 256 × 256 pixels of [f32; 4] (1 MiB): over `MIN_POOLED_BYTES`, so the pool keeps it.
    let rect = Rect::new(-2, -3, 254, 253);
    for fmt in [photocraft_color::PixelFormat::RGBA8, photocraft_color::PixelFormat::RGBA16, photocraft_color::PixelFormat::RGBA32F] {
        let s = Surface::with_default(fmt, &[0.2, 0.4, 0.6, 0.8]);
        let mut buf = surface_to_scratch(&s, rect);
        assert_eq!(buf, surface_to_buffer(&s, rect));
        buf.px.fill([1.0; 4]);
        // A dropped buffer goes back to the pool; the next one must come out cleared.
        drop(buf);
        let reused = Buffer::transparent(rect);
        assert!(reused.px.iter().all(|p| p == &[0.0; 4]));
        let nested = Buffer::transparent(rect);
        assert_ne!(nested.px.as_ptr(), reused.px.as_ptr());
    }
}

/// Render a layer's own content (no blending into the backdrop yet) into an isolated buffer.
/// Returns None for layers that operate on the backdrop (adjustments, pass-through groups).
#[cfg(test)]
pub(crate) fn render_content(layer: &Layer, rect: Rect, cx: &Ctx) -> Option<Buffer> {
    match render_content_with(layer, rect, cx, &InfallibleBufferAlloc) {
        Ok(buffer) => buffer,
        Err(never) => match never {},
    }
}

pub(crate) fn render_content_with<A: BufferAlloc>(layer: &Layer, rect: Rect, cx: &Ctx, alloc: &A) -> Result<Option<Buffer>, A::Error> {
    let mut buf = match &layer.content {
        LayerContent::Group(g) => {
            let mut b = alloc.filled(rect, [0.0; 4])?;
            super::composite::composite_stack_at_with(&g.children, &mut b, cx, super::advanced::Scope::ISOLATED, alloc)?;
            b
        }
        LayerContent::Fill(f) => match &layer.fill_cache {
            // Photoshop's own rendering, valid while the fill is unchanged.
            Some(c) if c.fill == *f => surface_to_scratch_with(&c.surface, rect, alloc)?,
            _ if cx.mode == photocraft_color::ColorMode::Cmyk => {
                let frame = fill_frame(layer, cx.canvas);
                let native_rect = if matches!(f, Fill::Solid(_)) { Rect::new(0, 0, 1, 1) } else { rect };
                match gradient_fill::render_cmyk_fill(f, native_rect, frame, cx.depth) {
                    Some(s) if matches!(f, Fill::Solid(_)) => alloc.filled(rect, s.rgba(0, 0))?,
                    Some(s) => surface_to_buffer_with(&s, rect, alloc)?,
                    None => render_fill_with(f, rect, frame, cx.patterns, adjustment_quantum(cx.depth), alloc)?,
                }
            }
            _ => render_fill_with(f, rect, fill_frame(layer, cx.canvas), cx.patterns, adjustment_quantum(cx.depth), alloc)?,
        },
        LayerContent::Adjustment(_) => return Ok(None),
        _ => match layer.surface() {
            Some(s) => surface_to_scratch_with(s, rect, alloc)?,
            None => alloc.filled(rect, [0.0; 4])?,
        },
    };
    if let Some(m) = mask_vals(layer, rect, cx) {
        for (p, k) in buf.px.iter_mut().zip(&m) {
            p[3] *= k;
        }
        recycle_mask(Some(m));
    }
    // A Frame's stroke lies over its masked content; the frame doesn't clip it.
    if let Some(stroke) = shape_split::frame_stroke(layer, cx.canvas, cx.depth) {
        blend_into(&mut buf, &surface_to_buffer_with(&stroke, rect, alloc)?, BlendMode::Normal, 1.0);
    }
    Ok(Some(buf))
}

/// The shape `layer`'s effect maps are built from over `rect` (row-major; for the GPU
/// compositor): its content's alpha (masks applied), joined with the [`effect_outline`] of a
/// filled shape. Zero for adjustment layers.
///
/// See also [`stroke_frame`].
pub fn layer_shape(doc: &Document, layer: &Layer, rect: Rect) -> Vec<f32> {
    let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(doc);
    let cx = Ctx::for_doc(doc, &patterns);
    effect_shape(layer, rect, &cx)
}

/// The frame a gradient stroke `st` of `layer` is laid out in (`effects::FxMaps::stroke_frame`),
/// from the layer's cached effect maps; `None` when `st` isn't a gradient stroke of the layer.
/// For the GPU compositor.
pub fn stroke_frame(doc: &Document, layer: &Layer, st: &photocraft_doc::StrokeFx) -> Option<Rect> {
    if !matches!(st.paint, photocraft_doc::FxPaint::Gradient(_)) || !effects::has_effects(layer) {
        return None;
    }
    let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(doc);
    let cx = Ctx::for_doc(doc, &patterns);
    effect_maps(layer, doc.bounds(), &cx).stroke_frame(st)
}

pub fn surface_to_buffer(s: &Surface, rect: Rect) -> Buffer {
    let mut buf = Buffer::transparent(rect);
    s.read_rgba_into(rect, &mut buf.px);
    buf
}

pub(crate) fn surface_to_buffer_with<A: BufferAlloc>(s: &Surface, rect: Rect, alloc: &A) -> Result<Buffer, A::Error> {
    let mut buf = alloc.filled(rect, [0.0; 4])?;
    s.read_rgba_into(rect, &mut buf.px);
    Ok(buf)
}

fn render_fill_with<A: BufferAlloc>(
    fill: &Fill,
    rect: Rect,
    frame: Rect,
    patterns: &pattern::PreparedPatterns<'_>,
    quantum: Option<f32>,
    alloc: &A,
) -> Result<Buffer, A::Error> {
    match fill {
        Fill::Solid(c) => {
            let rgb = c.to_rgb();
            alloc.filled(rect, [rgb[0], rgb[1], rgb[2], c.alpha])
        }
        Fill::Gradient { .. } => {
            let mut buffer = alloc.filled(rect, [0.0; 4])?;
            gradient_fill::render_quantized_into(fill, rect, frame, quantum, &mut buffer.px);
            Ok(buffer)
        }
        Fill::Pattern { name, id, scale, angle, link, phase } => {
            let mut buffer = alloc.filled(rect, [0.0; 4])?;
            if let Some(tile) = patterns.get(id, name) {
                pattern::render_into(&tile, &pattern::Placement::new(frame, *link, *phase, *scale, *angle), rect, &mut buffer.px);
            }
            Ok(buffer)
        }
    }
}

#[cfg(test)]
fn surface_to_scratch(s: &Surface, rect: Rect) -> Buffer {
    let mut buf = Buffer::transparent(rect);
    s.read_rgba_into(rect, &mut buf.px);
    buf
}

fn surface_to_scratch_with<A: BufferAlloc>(s: &Surface, rect: Rect, alloc: &A) -> Result<Buffer, A::Error> {
    let mut buf = alloc.filled(rect, [0.0; 4])?;
    s.read_rgba_into(rect, &mut buf.px);
    Ok(buf)
}

/// The frame a fill layer's gradient is laid out in ("Align with layer", Photoshop's default):
/// the layer's bounds, i.e. the area its masks reveal: a hide-all pixel mask's painted area, or
/// the vector mask's path; otherwise the canvas.
pub fn fill_frame(layer: &Layer, canvas: Rect) -> Rect {
    let mut frame = canvas;
    // "Align with layer" off: the canvas (the Gradient tool's live gradients).
    if let LayerContent::Fill(Fill::Gradient { align: false, .. }) = &layer.content {
        return frame;
    }
    if let Some(m) = &layer.mask
        && m.enabled
        && m.surface.default_pixel().first().is_some_and(|v| *v <= 0.0)
    {
        let b = bounds::content_bounds(&m.surface).intersect(&canvas);
        if !b.is_empty() {
            frame = b;
        }
    }
    if let Some(vm) = &layer.vector_mask
        && vm.enabled
        && !vm.path.inverted
        && let Some((x0, y0, x1, y1)) = vm.path.control_bounds()
    {
        let b = Rect::new(x0.floor() as i32, y0.floor() as i32, x1.ceil() as i32, y1.ceil() as i32).intersect(&frame);
        if !b.is_empty() {
            frame = b;
        }
    }
    frame
}

/// A fill layer's content over `canvas`, laid out in the frame its masks give it (as the
/// compositor does) but without applying the masks: the pixels a PSD fill layer stores. A pattern
/// keeps its own colours; [`render_fill_content_in`] paints it as a document does.
pub fn render_fill_content(layer: &Layer, f: &Fill, canvas: Rect, patterns: &[Pattern]) -> Buffer {
    render_fill_content_in(layer, f, canvas, patterns, pattern::PatternSpace::Mode(photocraft_color::ColorMode::Rgb))
}

/// [`render_fill_content`] with a pattern painted in `space`. A file stores the pixels of a
/// document's fill layers in [`pattern::PatternSpace::of_pixels`] of the document, so they are
/// what the compositor shows for the layer.
pub fn render_fill_content_in(layer: &Layer, f: &Fill, canvas: Rect, patterns: &[Pattern], space: pattern::PatternSpace) -> Buffer {
    let prepared = pattern::PreparedPatterns::new(patterns, pattern::PREPARED_PATTERN_BYTES).in_space(space);
    render_fill(f, canvas, fill_frame(layer, canvas), &prepared, None)
}

/// `quantum`: the document depth's levels, which a dithered gradient is rounded to
/// ([`gradient_fill::render_quantized`]); `None` keeps it in float.
pub(crate) fn render_fill(f: &Fill, rect: Rect, canvas: Rect, patterns: &pattern::PreparedPatterns<'_>, quantum: Option<f32>) -> Buffer {
    match render_fill_with(f, rect, canvas, patterns, quantum, &InfallibleBufferAlloc) {
        Ok(buffer) => buffer,
        Err(never) => match never {},
    }
}

/// `true` when a pixel-backed layer has nothing to contribute in `rect`:
/// no allocated tiles there, a transparent default, and no effects (which
/// could reach in from outside). Clipped layers depend on the base, so they
/// vanish with it.
pub(crate) fn empty_in(layer: &Layer, rect: Rect) -> bool {
    if effects::has_effects(layer) {
        // Render tiles away from a small text layer and its effects skip it entirely.
        return effects_reach(layer).is_some_and(|r| r.intersect(&rect).is_empty());
    }
    match &layer.content {
        LayerContent::Raster(_) | LayerContent::Text(_) | LayerContent::Shape(_) | LayerContent::Smart(_) => match layer.surface() {
            Some(s) => !s.has_tiles_in(rect) && s.default_pixel().last().is_some_and(|a| *a <= 0.0) && s.format().alpha,
            None => true,
        },
        _ => false,
    }
}

/// Blending Options › Channels as per-channel weights over display RGB (1 = the layer's result,
/// 0 = the backdrop's value kept), or `None` when every channel blends. RGB documents map R, G, B
/// directly and a grayscale document's single channel covers all three; other modes composite in
/// display RGB, where a restriction to their own channels has no exact equivalent, so it is
/// ignored there.
pub fn channel_weights(layer: &Layer, mode: photocraft_color::ColorMode) -> Option<[f32; 3]> {
    use photocraft_color::ColorMode as M;
    let x = layer.excluded_channels;
    if x == 0 {
        return None;
    }
    let keep = |bit: u32| if x & (1 << bit) != 0 { 0.0 } else { 1.0 };
    match mode {
        M::Rgb => Some([keep(0), keep(1), keep(2)]),
        M::Grayscale | M::Duotone => Some([keep(0); 3]),
        _ => None,
    }
    .filter(|w| w != &[1.0; 3])
}

/// Put back the backdrop's values in the channels a layer leaves out (`w` from
/// [`channel_weights`]); alpha stays the layer's result.
pub(crate) fn restore_channels(out: &mut Buffer, before: &Buffer, w: [f32; 3]) {
    for (p, b) in out.px.iter_mut().zip(&before.px) {
        for c in 0..3 {
            p[c] = b[c] + (p[c] - b[c]) * w[c];
        }
    }
}
