use super::composite::{composite_stack_at, composite_stack_at_with};
use super::content::RENDER_TILE;
use super::ctx::{Ctx, RenderVectorMasks, prepare_effects_with, prepare_tones};
use super::prefix::Prepared;
use super::{
    Buffer, BufferAlloc, Document, FallibleBufferAlloc, InfallibleBufferAlloc, Layer, PrefixCache, Rect, Surface, adjust, advanced, cmyk, multichannel, native,
    native_lab, pattern, psblend,
};

/// Every layer the compositor draws, groups before their children: hidden layers and everything
/// inside hidden groups are left out.
pub(crate) fn visible_layers(layers: &[Layer]) -> Vec<&Layer> {
    fn rec<'a>(layers: &'a [Layer], out: &mut Vec<&'a Layer>) {
        for l in layers.iter().filter(|l| l.visible) {
            out.push(l);
            if let Some(children) = l.children() {
                rec(children, out);
            }
        }
    }
    let mut out = Vec::new();
    rec(layers, &mut out);
    out
}

/// Composite the whole document over `rect`, in parallel 256² tiles on
/// native targets (single-threaded on wasm).
pub fn render(doc: &Document, rect: Rect) -> Buffer {
    render_tiled(doc, rect, RENDER_TILE)
}

/// Most pixels one [`render`] call will produce (2^30, a 16 GiB buffer; 32768² px). Larger rects
/// (a hostile canvas size is up to 300000 px a side) return an empty buffer instead of aborting
/// on allocation; callers wanting more render in pieces.
pub const MAX_RENDER_PIXELS: u64 = 1 << 30;

/// [`render`] with an explicit tile size (tests check tile independence).
pub fn render_tiled(doc: &Document, rect: Rect, tile: i32) -> Buffer {
    let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(doc);
    let cx = Ctx::for_doc(doc, &patterns);
    render_tiled_with(doc, rect, tile, &cx)
}

pub(crate) fn render_tiled_with(doc: &Document, rect: Rect, tile: i32, cx: &Ctx) -> Buffer {
    match render_tiled_with_alloc(doc, rect, tile, cx, None, &InfallibleBufferAlloc) {
        Ok(buffer) => buffer,
        Err(never) => match never {},
    }
}

/// [`render`] through a [`PrefixCache`]: the tiles resume from the composite of the lowest root
/// layers the cache holds for them, unchanged since its last render, and keep it for the next.
/// The pixels are the ones [`render`] gives.
pub fn render_cached(doc: &Document, rect: Rect, cache: &PrefixCache) -> Buffer {
    let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(doc);
    let cx = Ctx::for_doc(doc, &patterns);
    match render_tiled_with_alloc(doc, rect, RENDER_TILE, &cx, Some(cache), &InfallibleBufferAlloc) {
        Ok(buffer) => buffer,
        Err(never) => match never {},
    }
}

/// Tile `t` of `doc`: its backdrop and the root stack, through `prefix` (the cache and the root
/// layer index this render captures at) when given.
fn render_tile<A: BufferAlloc>(doc: &Document, t: Rect, cx: &Ctx, prefix: Option<(&PrefixCache, Prepared)>, alloc: &A) -> Result<Buffer, A::Error> {
    let Some((cache, p)) = prefix else {
        let mut b = multichannel::backdrop_with(doc, t, alloc)?;
        composite_stack_at_with(&doc.layers, &mut b, cx, advanced::Scope::ROOT, alloc)?;
        return Ok(b);
    };
    // The highest composite cached for the tile: the root stack below `from` is unchanged.
    let at = p.at;
    let (mut b, from) = match cache.lookup(t, p) {
        Some((from, buf)) if from <= doc.layers.len() => (alloc.clone(&buf)?, from),
        _ => (multichannel::backdrop_with(doc, t, alloc)?, 0),
    };
    if from < at {
        composite_stack_at_with(&doc.layers[from..at], &mut b, cx, advanced::Scope::ROOT, alloc)?;
        if on_grid(doc, t) {
            cache.store(t, p, &b);
        }
    }
    composite_stack_at_with(&doc.layers[from.max(at)..], &mut b, cx, advanced::Scope::ROOT, alloc)?;
    Ok(b)
}

/// Whether `t` is a whole tile of the [`RENDER_TILE`] grid, cut at the document's edge: the
/// tiles a full refresh or a background redraw block draws. Others (a brush stroke's damage)
/// would never hit again, and only fill the cache.
fn on_grid(doc: &Document, t: Rect) -> bool {
    let (w, h) = (doc.size.width as i32, doc.size.height as i32);
    let edge = |v: i32, end: i32| v.rem_euclid(RENDER_TILE) == 0 || v == end;
    t.x0.rem_euclid(RENDER_TILE) == 0 && t.y0.rem_euclid(RENDER_TILE) == 0 && edge(t.x1, w) && edge(t.y1, h)
}

/// The tiles a render of `rect` draws, row by row.
fn tile_rects(rect: Rect, tile: i32) -> Vec<Rect> {
    let mut out = Vec::new();
    let mut y = rect.y0;
    while y < rect.y1 {
        let y1 = y.saturating_add(tile).min(rect.y1);
        let mut x = rect.x0;
        while x < rect.x1 {
            let x1 = x.saturating_add(tile).min(rect.x1);
            out.push(Rect::new(x, y, x1, y1));
            x = x1;
        }
        y = y1;
    }
    out
}

fn render_tiled_with_alloc<A: BufferAlloc + Sync>(
    doc: &Document,
    rect: Rect,
    tile: i32,
    cx: &Ctx,
    cache: Option<&PrefixCache>,
    alloc: &A,
) -> Result<Buffer, A::Error> {
    let tile = tile.max(1);
    // Lab documents mix Normal blending in CIELAB, as Photoshop does (psblend::LAB_MIX); 32-bit
    // documents don't clip Add / Divide or Hue / Saturation / Color / Luminosity at 1 (psblend::HDR).
    let lab = doc.mode == photocraft_color::ColorMode::Lab;
    let hdr = doc.depth == photocraft_color::SampleType::F32;
    // CMYK layers are read through the document's own CMYK profile (thread-local scope).
    let cmyk = cmyk_space(doc);
    let cmyk = cmyk.as_ref();
    if rect.is_empty() {
        return alloc.filled(rect, [0.0; 4]);
    }
    // Refuse rects too large to hold: an empty buffer, not an allocation failure.
    if u64::from(rect.width()) * u64::from(rect.height()) > MAX_RENDER_PIXELS {
        return alloc.filled(Rect::EMPTY, [0.0; 4]);
    }
    // A CMYK stack with adjustment layers the inks carry exactly composites on the inks.
    if let Some(buf) = native::render_cmyk_with(doc, rect, tile, alloc)? {
        return Ok(buf);
    }
    // A Lab stack with adjustment layers that work on L, a and b composites on its stored values.
    if let Some(buf) = native_lab::render_lab_with(doc, rect, tile, alloc)? {
        return Ok(buf);
    }
    cx.set_fx_clip(rect);
    let prefix = cache.and_then(|c| c.prepare(doc).map(|p| (c, p)));
    let run = |t: Rect| photocraft_color::convert::with_cmyk_space(cmyk, || in_blend_space(lab, hdr, || render_tile(doc, t, cx, prefix, alloc)));
    if i64::from(rect.width()) <= i64::from(tile) && i64::from(rect.height()) <= i64::from(tile) {
        return run(rect);
    }
    // Effect maps are built once, here, before any tile needs them (#276): only those of the
    // layers above the cached composite when it covers every tile.
    let skip = prefix.filter(|&(c, p)| c.covers(tile_rects(rect, tile), p)).map_or(0, |(_, p)| p.at);
    prepare_effects_with(&doc.layers[skip..], rect, cx, alloc, |f| photocraft_color::convert::with_cmyk_space(cmyk, || in_blend_space(lab, hdr, f)))?;
    // Tiles are written straight into the output, one row of tiles (a band) at a time, so the
    // peak is the output plus the tiles in flight, not a second full-size copy.
    let w = rect.width() as usize;
    let mut out = alloc.filled(rect, [0.0; 4])?;
    let band_tiles = |y0: i32| {
        let y1 = y0.saturating_add(tile).min(rect.y1);
        let mut v = Vec::new();
        let mut x = rect.x0;
        while x < rect.x1 {
            let x1 = x.saturating_add(tile).min(rect.x1);
            v.push(Rect::new(x, y0, x1, y1));
            x = x1;
        }
        v
    };
    let put = |band: &mut [[f32; 4]], y0: i32, part: &Buffer| {
        let pw = part.rect.width() as usize;
        for (row, src) in part.px.chunks_exact(pw).enumerate() {
            let o = ((part.rect.y0 - y0) as usize + row) * w + (part.rect.x0 - rect.x0) as usize;
            band[o..o + pw].copy_from_slice(src);
        }
    };
    let band_len = w.saturating_mul(tile as usize).min(out.px.len()).max(1);
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        let bands = rect.height().div_ceil(tile as u32) as usize;
        if bands >= 2 * rayon::current_num_threads() {
            // Enough bands to keep every core busy: one band per task, its tiles in turn.
            out.px.par_chunks_mut(band_len).enumerate().try_for_each(|(i, band)| {
                let y0 = rect.y0 + i as i32 * tile;
                for t in band_tiles(y0) {
                    let part = run(t)?;
                    put(band, y0, &part);
                }
                Ok::<(), A::Error>(())
            })?;
        } else {
            // Few, wide bands: the tiles of each band in parallel, and the bands too, so a band's
            // slowest tile doesn't leave the other cores idle until the next band starts. Each
            // tile is written as soon as it is done, so only the tiles in flight are held.
            out.px.par_chunks_mut(band_len).enumerate().try_for_each(|(i, band)| {
                let y0 = rect.y0 + i as i32 * tile;
                let band = std::sync::Mutex::new(band);
                band_tiles(y0).into_par_iter().try_for_each(|t| {
                    let part = run(t)?;
                    let mut band = band.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    put(&mut band, y0, &part);
                    Ok::<(), A::Error>(())
                })
            })?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    for (i, band) in out.px.chunks_mut(band_len).enumerate() {
        let y0 = rect.y0 + i as i32 * tile;
        for t in band_tiles(y0) {
            let part = run(t)?;
            put(band, y0, &part);
        }
    }
    Ok(out)
}

/// Runs `f` with this thread's document blend flags set ([`psblend::LAB_MIX`], [`psblend::HDR`]),
/// then restores the values they had (also on unwind): a nested rayon job can run another tile
/// on this thread mid-composite, and clearing the flags there broke the outer tile (#1112).
pub(crate) fn in_blend_space<R>(lab: bool, hdr: bool, f: impl FnOnce() -> R) -> R {
    psblend::with_lab_mix(lab, || psblend::with_hdr(hdr, f))
}

/// The document's own CMYK profile for reading its CMYK pixels (`None`: not a CMYK document,
/// untagged, or the built-in coated CMYK). Enter it with `photocraft_color::convert::with_cmyk_space`
/// around code that converts the document's CMYK pixels or colours to RGB.
pub fn cmyk_space(doc: &Document) -> Option<std::sync::Arc<photocraft_color::convert::CmykSpace>> {
    if doc.mode != photocraft_color::ColorMode::Cmyk {
        return None;
    }
    photocraft_color::convert::CmykSpace::for_profile(doc.icc_profile.as_ref())
}

/// Pixels per band of [`render_bands`] (a 14000 px wide band is ~600 rows, ~130 MB of f32).
pub const BAND_PIXELS: u64 = 8 << 20;

/// Errors reported by [`try_render_bands`]. Allocation errors cover RGBA `Buffer` storage used by
/// compositing and effect-shape construction; non-Buffer temporaries such as masks and effect-map
/// arrays remain infallible.
#[derive(Debug, PartialEq, Eq)]
pub enum RenderBandsError<E> {
    /// The compositor could not reserve or size one of its RGBA buffers. Earlier complete bands
    /// may already have been delivered to the sink.
    Allocation(photocraft_raster::AllocationError),
    /// The caller's sink rejected a completed band.
    Sink(E),
}

enum RenderBandsCoreError<E, A> {
    Allocation(A),
    Sink(E),
}

/// Composite `rect` in horizontal bands, top to bottom, handing each band to `sink` (tiles inside
/// a band render in parallel). Peak memory is one band instead of the whole composite, so huge
/// documents can be exported or displayed without a full-size float copy. `band_rows` of 0 picks
/// about [`BAND_PIXELS`] per band; bands are whole multiples of [`RENDER_TILE`] rows.
pub fn render_bands<E>(doc: &Document, rect: Rect, band_rows: i32, mut sink: impl FnMut(Buffer) -> Result<(), E>) -> Result<(), E> {
    match render_bands_with_alloc(doc, rect, band_rows, None, &InfallibleBufferAlloc, &mut sink) {
        Ok(()) => Ok(()),
        Err(RenderBandsCoreError::Sink(error)) => Err(error),
        Err(RenderBandsCoreError::Allocation(never)) => match never {},
    }
}

/// Fallible `render_bands` variant that reports compositor-owned RGBA buffer allocation failures.
pub fn try_render_bands<E>(doc: &Document, rect: Rect, band_rows: i32, mut sink: impl FnMut(Buffer) -> Result<(), E>) -> Result<(), RenderBandsError<E>> {
    match render_bands_with_alloc(doc, rect, band_rows, None, &FallibleBufferAlloc, &mut sink) {
        Ok(()) => Ok(()),
        Err(RenderBandsCoreError::Allocation(error)) => Err(RenderBandsError::Allocation(error)),
        Err(RenderBandsCoreError::Sink(error)) => Err(RenderBandsError::Sink(error)),
    }
}

/// [`render_bands`] through a [`PrefixCache`] (see [`render_cached`]).
pub fn render_bands_cached<E>(doc: &Document, rect: Rect, band_rows: i32, cache: &PrefixCache, mut sink: impl FnMut(Buffer) -> Result<(), E>) -> Result<(), E> {
    match render_bands_with_alloc(doc, rect, band_rows, Some(cache), &InfallibleBufferAlloc, &mut sink) {
        Ok(()) => Ok(()),
        Err(RenderBandsCoreError::Sink(error)) => Err(error),
        Err(RenderBandsCoreError::Allocation(never)) => match never {},
    }
}

fn render_bands_with_alloc<A: BufferAlloc + Sync, E>(
    doc: &Document,
    rect: Rect,
    band_rows: i32,
    cache: Option<&PrefixCache>,
    alloc: &A,
    sink: &mut impl FnMut(Buffer) -> Result<(), E>,
) -> Result<(), RenderBandsCoreError<E, A::Error>> {
    if rect.is_empty() {
        return Ok(());
    }
    // Keep prepared pixels and compiled vector masks across bands without retaining any rendered band.
    let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(doc);
    let cx = Ctx::for_doc(doc, &patterns);
    let rows = band_rows_for(rect.width(), band_rows);
    let mut y = rect.y0;
    while y < rect.y1 {
        let y1 = y.saturating_add(rows).min(rect.y1);
        let band =
            render_tiled_with_alloc(doc, Rect::new(rect.x0, y, rect.x1, y1), RENDER_TILE, &cx, cache, alloc).map_err(RenderBandsCoreError::Allocation)?;
        sink(band).map_err(RenderBandsCoreError::Sink)?;
        y = y1;
    }
    Ok(())
}

/// Band height for [`render_bands`]: `requested` rounded up to whole tiles, or ~[`BAND_PIXELS`].
pub fn band_rows_for(width: u32, requested: i32) -> i32 {
    let want = if requested > 0 { i64::from(requested) } else { (BAND_PIXELS / u64::from(width.max(1))) as i64 };
    let tiles = (want + i64::from(RENDER_TILE) - 1) / i64::from(RENDER_TILE);
    (tiles.clamp(1, 1 << 16) * i64::from(RENDER_TILE)) as i32
}

/// The document's composite as a pixel surface in `fmt` (straight RGBA converted to its model
/// and depth), optionally flattened over an opaque `background`; rendered and written in bands,
/// so no full-size float composite is held. Tiles equal to the default pixel are pruned.
///
/// Fully transparent pixels are written as the default pixel. Converting transparent black
/// leaves colour behind in CMYK (K = 100%) and Lab (neutral a/b = 0.5), and those pixels would
/// otherwise count as content: the result would span the whole canvas.
///
/// A CMYK document flattened to CMYK is composited in its ink values instead, so flattening
/// doesn't round-trip its pixels through RGB: plain Normal layers by [`native::flatten_cmyk`]
/// (#3778), and masks, groups, clipping, other blend modes and the other layer kinds by [`cmyk`]
/// where its layers mix on their inks (#2220). Otherwise the composite goes back to CMYK through
/// the document's own profile, the one its layers were read through. A Lab document of plain
/// layers is composited in its L, a and b ([`native_lab::flatten_lab`]).
pub fn flatten_to_surface(doc: &Document, fmt: photocraft_color::PixelFormat, background: Option<[f32; 3]>) -> Surface {
    composite_to_surface(doc, doc.bounds(), fmt, background)
}

/// [`flatten_to_surface`] over `rect` only (the rest of the surface stays empty).
pub fn composite_to_surface(doc: &Document, rect: Rect, fmt: photocraft_color::PixelFormat, background: Option<[f32; 3]>) -> Surface {
    let paper = background.is_some_and(|bg| bg == [1.0; 3]);
    if (background.is_none() || paper)
        && let Some(s) = native::flatten_cmyk(doc, rect, fmt, paper)
    {
        return s;
    }
    if (background.is_none() || paper)
        && let Some(s) = native_lab::flatten_lab(doc, rect, fmt, paper)
    {
        return s;
    }
    let space = cmyk_space(doc);
    let to_cmyk = fmt.mode == photocraft_color::ColorMode::Cmyk && doc.mode == photocraft_color::ColorMode::Cmyk;
    if to_cmyk && cmyk::renders_inks(doc) {
        return composite_inks_to_surface(doc, rect, fmt, background, space.as_ref());
    }
    // The composite separates back to CMYK through the document's own profile, the one its
    // pixels were read through.
    let mut s = Surface::new(fmt);
    let n = fmt.channels();
    let empty = s.default_pixel();
    let _ = render_bands(doc, rect, 0, |band| -> Result<(), ()> {
        let band = match background {
            Some(bg) => band.over_background(bg),
            None => band,
        };
        let mut data = photocraft_raster::scratch::take(band.px.len() * n, 0.0f32);
        photocraft_color::convert::with_cmyk_space(space.as_ref(), || {
            for (p, out) in band.px.iter().zip(data.chunks_exact_mut(n)) {
                if fmt.alpha && (p[3] <= 0.0 || p[3].is_nan()) && empty.len() == n {
                    out.copy_from_slice(&empty);
                } else {
                    photocraft_raster::from_rgba_into(&fmt, *p, out);
                }
            }
        });
        s.write_region(band.rect, &data);
        photocraft_raster::scratch::give(data);
        Ok(())
    });
    s.prune();
    s
}

/// One CMYK pixel's output channels into `data`: its inks (over `paper` when given) and alpha.
fn push_ink_pixel(data: &mut Vec<f32>, p: &[f32; 5], paper: Option<[f32; 4]>, fmt: photocraft_color::PixelFormat, empty: &[f32]) {
    if paper.is_none() && fmt.alpha && (p[4] <= 0.0 || p[4].is_nan()) && empty.len() == fmt.channels() {
        data.extend_from_slice(empty);
        return;
    }
    // Over the paper (fully covered pixels keep their inks exactly), or straight.
    let ink = |c: usize| match paper {
        Some(bg) if p[4] < 1.0 => p[c] * p[4] + bg[c] * (1.0 - p[4]),
        _ => p[c],
    };
    data.extend((0..4).map(ink));
    if fmt.alpha {
        data.push(if paper.is_some() { 1.0 } else { p[4] });
    }
}

/// [`composite_to_surface`] for a CMYK document flattened to CMYK, composited in its inks.
fn composite_inks_to_surface(
    doc: &Document,
    rect: Rect,
    fmt: photocraft_color::PixelFormat,
    background: Option<[f32; 3]>,
    space: Option<&std::sync::Arc<photocraft_color::convert::CmykSpace>>,
) -> Surface {
    let mut s = Surface::new(fmt);
    let n = fmt.channels();
    let empty = s.default_pixel();
    let mut data = Vec::new();
    // White paper is no ink; another background colour goes through the profile.
    let paper = background
        .map(|bg| if bg == [1.0; 3] { [0.0; 4] } else { photocraft_color::convert::with_cmyk_space(space, || photocraft_color::convert::rgb_to_cmyk(bg)) });
    let _ = cmyk::render_cmyk_bands(doc, rect, 0, |band| -> Result<(), ()> {
        data.clear();
        data.reserve(band.px.len() * n);
        for p in &band.px {
            push_ink_pixel(&mut data, p, paper, fmt, &empty);
        }
        s.write_region(band.rect, &data);
        Ok(())
    });
    s.prune();
    s
}

/// Composite the full canvas.
pub fn flatten(doc: &Document) -> Buffer {
    render(doc, doc.bounds())
}

/// Render an arbitrary subset: a single layer (e.g. for thumbnails), isolated.
/// Rects past [`MAX_RENDER_PIXELS`] give an empty buffer.
pub fn render_layer(layer: &Layer, rect: Rect) -> Buffer {
    if u64::from(rect.width()) * u64::from(rect.height()) > MAX_RENDER_PIXELS {
        return Buffer::transparent(Rect::EMPTY);
    }
    let mut buf = Buffer::transparent(rect);
    let patterns = pattern::PreparedPatterns::new(&[], pattern::PREPARED_PATTERN_BYTES);
    composite_stack_at(
        std::slice::from_ref(layer),
        &mut buf,
        &Ctx {
            canvas: rect,
            transfer: adjust::Transfer::Srgb,
            light: photocraft_doc::GlobalLight::default(),
            patterns: &patterns,
            mode: photocraft_color::ColorMode::Rgb,
            depth: photocraft_color::SampleType::F32,
            vector_masks: RenderVectorMasks::default(),
            cmyk_shapes: Default::default(),
            fx_maps: Default::default(),
            fx_clip: Default::default(),
            fx_over_budget: false,
            tone_luts: prepare_tones(std::slice::from_ref(layer), 0),
            curve_levels: true,
            doc: None,
            layer_keys: Default::default(),
        },
        advanced::Scope::ROOT,
    );
    buf
}

/// [`render_layer`] in `doc`'s context: the layer alone over `rect`, with the document's patterns,
/// Global Light, colour mode, depth and canvas (fill layers and gradients are laid out on it), as
/// the canvas composites it. Bakes (Scripts › Flatten All Layer Effects) render through this so
/// the pixels match what was on screen (#5719). Rects past [`MAX_RENDER_PIXELS`] give an empty
/// buffer.
pub fn render_layer_in(doc: &Document, layer: &Layer, rect: Rect) -> Buffer {
    if rect.is_empty() {
        return Buffer::transparent(rect);
    }
    if u64::from(rect.width()) * u64::from(rect.height()) > MAX_RENDER_PIXELS {
        return Buffer::transparent(Rect::EMPTY);
    }
    let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(doc);
    // A lone layer: a deep knockout reveals transparency, not the document's Background.
    let cx = Ctx { doc: None, ..Ctx::for_doc(doc, &patterns) };
    let lab = doc.mode == photocraft_color::ColorMode::Lab;
    let hdr = doc.depth == photocraft_color::SampleType::F32;
    let cmyk = cmyk_space(doc);
    photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || {
        let mut buf = Buffer::transparent(rect);
        in_blend_space(lab, hdr, || composite_stack_at(std::slice::from_ref(layer), &mut buf, &cx, advanced::Scope::ROOT));
        buf
    })
}

/// Composite in bounded bands, retaining native colour-model paths, with cancellation.
pub fn composite_to_surface_with_interrupt(
    doc: &Document,
    rect: Rect,
    fmt: photocraft_color::PixelFormat,
    background: Option<[f32; 3]>,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Surface, photocraft_raster::Cancelled> {
    ctl.check()?;
    let mut out = Surface::new(fmt);
    let rows = band_rows_for(rect.width(), 64);
    let mut y = rect.y0;
    while y < rect.y1 {
        ctl.check()?;
        let end = y.saturating_add(rows).min(rect.y1);
        let band = Rect::new(rect.x0, y, rect.x1, end);
        let part = composite_to_surface(doc, band, fmt, background);
        ctl.check()?;
        let mut pixels = Vec::new();
        part.read_region_into(band, &mut pixels);
        out.write_region(band, &pixels);
        y = end;
    }
    out.prune();
    Ok(out)
}

#[cfg(test)]
mod fallible_bands_tests {
    use super::*;
    use photocraft_color::{Color, ColorMode, SampleType};
    use photocraft_doc::{Document, Fill, Knockout, Layer, LayerContent};
    use photocraft_geom::Size;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailBufferAt {
        fail_at: usize,
        attempts: AtomicUsize,
    }

    impl FailBufferAt {
        fn attempt(&self) -> Result<(), usize> {
            let n = self.attempts.fetch_add(1, Ordering::Relaxed) + 1;
            if n == self.fail_at { Err(n) } else { Ok(()) }
        }
    }

    impl BufferAlloc for FailBufferAt {
        type Error = usize;

        fn filled(&self, rect: Rect, color: [f32; 4]) -> Result<Buffer, Self::Error> {
            self.attempt()?;
            Buffer::try_filled(rect, color).map_err(|_| usize::MAX)
        }

        fn clone(&self, buffer: &Buffer) -> Result<Buffer, Self::Error> {
            self.attempt()?;
            buffer.try_clone().map_err(|_| usize::MAX)
        }

        fn scalar_filled(&self, rect: Rect, value: f32) -> Result<Vec<f32>, Self::Error> {
            self.attempt()?;
            let len = (rect.width() as usize).checked_mul(rect.height() as usize).ok_or(usize::MAX)?;
            photocraft_raster::scratch::try_take(len, value).ok_or(usize::MAX)
        }
    }

    fn nested_document() -> Document {
        let mut doc = Document::new("fallible bands", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        let mut fill = Layer::new("fill", LayerContent::Fill(Fill::Solid(Color::BLACK)));
        fill.advanced.knockout = Knockout::Shallow;
        doc.layers.push(Layer::group("nested", vec![fill]));
        doc
    }

    fn outlined_effect_document() -> Document {
        let mut doc = Document::new("fallible outlined effect", Size::new(512, 256), ColorMode::Rgb, SampleType::U8);
        let path = photocraft_doc::vector::Path {
            subpaths: vec![photocraft_doc::vector::Subpath::polygon(&[(12.0, 12.0), (60.0, 12.0), (60.0, 60.0), (12.0, 60.0)])],
            ..Default::default()
        };
        let mut cache = photocraft_doc::Surface::new(photocraft_color::PixelFormat::RGBA8);
        cache.fill_rect(Rect::new(12, 12, 60, 60), &[0.0, 0.0, 0.0, 1.0]);
        let shape = photocraft_doc::vector::ShapeLayer { path, fill: Some(Fill::Solid(Color::BLACK)), cache: Some(cache), ..Default::default() };
        let mut layer = Layer::new("outlined shape", LayerContent::Shape(shape));
        layer.effects.items.push(photocraft_doc::Effect::default_drop_shadow());
        doc.layers.push(layer);
        doc
    }

    #[test]
    fn fail_nth_buffer_constructor_propagates_through_nested_rendering() {
        let doc = nested_document();
        let rect = doc.bounds();
        let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(&doc);
        let ctx = Ctx::for_doc(&doc, &patterns);
        let count = {
            let mut backdrop = Buffer::filled(rect, [0.0; 4]);
            let alloc = FailBufferAt { fail_at: usize::MAX, attempts: AtomicUsize::new(0) };
            composite_stack_at_with(&doc.layers, &mut backdrop, &ctx, advanced::Scope::ROOT, &alloc).unwrap();
            alloc.attempts.load(Ordering::Relaxed)
        };
        assert!(count >= 4, "nested shallow knockout exercises buffers and clones");
        for fail_at in 1..=count {
            let mut backdrop = Buffer::filled(rect, [0.0; 4]);
            let alloc = FailBufferAt { fail_at, attempts: AtomicUsize::new(0) };
            assert!(composite_stack_at_with(&doc.layers, &mut backdrop, &ctx, advanced::Scope::ROOT, &alloc).is_err());
            assert_eq!(alloc.attempts.load(Ordering::Relaxed), fail_at);
        }
        let regular = render_tiled(&doc, rect, 8);
        let mut composited = Buffer::filled(rect, [0.0; 4]);
        composite_stack_at_with(&doc.layers, &mut composited, &ctx, advanced::Scope::ROOT, &InfallibleBufferAlloc).unwrap();
        assert_eq!(composited, regular);
        let alloc = FallibleBufferAlloc;
        assert_eq!(render_tiled_with_alloc(&doc, rect, 8, &ctx, None, &alloc).unwrap(), regular);
    }

    #[test]
    fn render_bands_with_alloc_reports_outer_and_tile_allocations_before_the_sink() {
        let doc = Document::new("fallible tile", Size::new(512, 256), ColorMode::Rgb, SampleType::U8);
        for fail_at in [1, 2] {
            let alloc = FailBufferAt { fail_at, attempts: AtomicUsize::new(0) };
            let mut delivered = 0;
            let result = render_bands_with_alloc(&doc, doc.bounds(), RENDER_TILE, None, &alloc, &mut |_| {
                delivered += 1;
                Ok::<(), ()>(())
            });
            assert!(matches!(result, Err(RenderBandsCoreError::Allocation(error)) if error == fail_at));
            assert_eq!(delivered, 0, "failed output or tile allocation must not deliver a partial band");
            if fail_at == 1 {
                assert_eq!(alloc.attempts.load(Ordering::Relaxed), 1, "the output allocation is sequential");
            } else {
                assert!(alloc.attempts.load(Ordering::Relaxed) >= 2, "parallel tile allocation may have other in-flight attempts");
            }
        }
    }

    #[test]
    fn effect_shape_buffer_failure_is_not_cached_and_retry_uses_the_successful_cache() {
        let mut doc = Document::new("fallible effect shape", Size::new(512, 256), ColorMode::Rgb, SampleType::U8);
        let fill = Layer::new("group fill", LayerContent::Fill(Fill::Solid(Color::BLACK)));
        let mut layer = Layer::group("styled group", vec![fill]);
        layer.effects.items.push(photocraft_doc::Effect::default_drop_shadow());
        doc.layers.push(layer);
        let patterns = pattern::PreparedPatterns::new(&doc.patterns, pattern::PREPARED_PATTERN_BYTES).in_doc(&doc);
        let cx = Ctx::for_doc(&doc, &patterns);

        for _ in 0..2 {
            let alloc = FailBufferAt { fail_at: 1, attempts: AtomicUsize::new(0) };
            let mut delivered = 0;
            let result = render_bands_with_alloc(&doc, doc.bounds(), RENDER_TILE, None, &alloc, &mut |_| {
                delivered += 1;
                Ok::<(), ()>(())
            });
            assert!(matches!(result, Err(RenderBandsCoreError::Allocation(1))));
            assert_eq!(delivered, 0, "failed effect-shape allocation must happen before the sink");
            assert_eq!(alloc.attempts.load(Ordering::Relaxed), 1, "the cold effect shape requests an RGBA buffer before output");
        }

        let alloc = FallibleBufferAlloc;
        render_tiled_with_alloc(&doc, doc.bounds(), RENDER_TILE, &cx, None, &alloc).unwrap();
        let cache_hit_alloc = FailBufferAt { fail_at: 1, attempts: AtomicUsize::new(0) };
        crate::fx_cache::effect_maps_with(&doc.layers[0], doc.bounds(), &cx, &cache_hit_alloc).unwrap();
        assert_eq!(cache_hit_alloc.attempts.load(Ordering::Relaxed), 0, "the successful render-context cache avoids rebuilding its RGBA shape");

        let outlined = outlined_effect_document();
        let alloc = FailBufferAt { fail_at: 1, attempts: AtomicUsize::new(0) };
        let mut delivered = 0;
        let result = render_bands_with_alloc(&outlined, outlined.bounds(), RENDER_TILE, None, &alloc, &mut |_| {
            delivered += 1;
            Ok::<(), ()>(())
        });
        assert!(matches!(result, Err(RenderBandsCoreError::Allocation(1))));
        assert_eq!(delivered, 0, "outline alpha extraction must use the fallible surface buffer path");
    }

    #[test]
    fn fallible_bands_preserves_sink_errors_as_a_separate_variant() {
        let doc = nested_document();
        let result = try_render_bands(&doc, doc.bounds(), 4, |_| Err::<(), _>("sink stopped"));
        assert_eq!(result, Err(RenderBandsError::Sink("sink stopped")));
    }

    #[test]
    fn legacy_and_fallible_band_apis_deliver_the_same_pixels() {
        let doc = nested_document();
        let mut legacy = Vec::new();
        render_bands(&doc, doc.bounds(), 8, |band| {
            legacy.push(band);
            Ok::<(), ()>(())
        })
        .unwrap();
        let mut fallible = Vec::new();
        try_render_bands(&doc, doc.bounds(), 8, |band| {
            fallible.push(band);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(legacy, fallible);
    }
}
