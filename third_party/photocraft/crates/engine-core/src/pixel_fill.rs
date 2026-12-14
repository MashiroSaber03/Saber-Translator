//! Filling and blending pixels into a surface: Edit › Fill's compositing, which Edit › Clear,
//! Edit › Stroke, pastes into masks and channels, a floating selection and the painting tools share.

use photocraft_color::{BlendMode, ColorMode, SampleType};
use photocraft_doc::Document;
use photocraft_geom::{Rect, TILE_SIZE};
use photocraft_raster::{Surface, from_rgba_into, to_rgba};

use crate::{EngineError, Result};

/// The blend modes the reference application greys in its Fill, Stroke and Fade Mode lists for a document of `mode`
/// at `depth` (#13806, #14647, #17477); Duotone and Multichannel 8-bit grey the same as Grayscale 8-bit. Indexed keeps
/// only Normal (listed as Threshold there) and Dissolve, Bitmap also Darken and Lighten (#17476); the Paint.NET modes,
/// which those lists never show, are refused there too. Combinations it wasn't measured in (Grayscale 16/32, Lab 16,
/// CMYK 16, Duotone and Multichannel 16…) grey none.
pub fn greyed_modes(mode: ColorMode, depth: SampleType) -> &'static [BlendMode] {
    use BlendMode::*;
    match (mode, depth) {
        (ColorMode::Indexed, _) => &[
            Darken,
            Multiply,
            ColorBurn,
            LinearBurn,
            DarkerColor,
            Lighten,
            Screen,
            ColorDodge,
            LinearDodge,
            LighterColor,
            Overlay,
            SoftLight,
            HardLight,
            VividLight,
            LinearLight,
            PinLight,
            HardMix,
            Difference,
            Exclusion,
            Subtract,
            Divide,
            Hue,
            Saturation,
            Color,
            Luminosity,
            Reflect,
            Glow,
            Negation,
            Xor,
            PaintNetColorBurn,
            PaintNetColorDodge,
        ],
        (ColorMode::Bitmap, _) => &[
            Multiply,
            ColorBurn,
            LinearBurn,
            DarkerColor,
            Screen,
            ColorDodge,
            LinearDodge,
            LighterColor,
            Overlay,
            SoftLight,
            HardLight,
            VividLight,
            LinearLight,
            PinLight,
            HardMix,
            Difference,
            Exclusion,
            Subtract,
            Divide,
            Hue,
            Saturation,
            Color,
            Luminosity,
            Reflect,
            Glow,
            Negation,
            Xor,
            PaintNetColorBurn,
            PaintNetColorDodge,
        ],
        (ColorMode::Grayscale | ColorMode::Duotone | ColorMode::Multichannel, SampleType::U8) => {
            &[DarkerColor, LighterColor, Hue, Saturation, Color, Luminosity]
        }
        (ColorMode::Lab, SampleType::U8) => &[Darken, ColorBurn, Lighten, ColorDodge, Difference, Exclusion, Subtract, Divide],
        (ColorMode::Rgb, SampleType::F32) => {
            &[ColorBurn, LinearBurn, Screen, ColorDodge, Overlay, SoftLight, HardLight, VividLight, LinearLight, PinLight, HardMix, Exclusion]
        }
        _ => &[],
    }
}

/// The blend modes the reference application greys in its New Layer dialog's Mode list (also the reduced one of
/// Layer › New › Layer from Background…) for a document of `mode` at `depth` (#17369, #18166). RGB 32-bit and Lab 8-bit
/// grey as in [`greyed_modes`]; Grayscale greys the colour modes at every depth, plus the 32-bit set at 32 bits, and
/// Lab 16-bit greys the same as Lab 8-bit. Combinations it wasn't measured in (Duotone, Multichannel, Indexed, Bitmap…)
/// grey none.
pub fn greyed_layer_modes(mode: ColorMode, depth: SampleType) -> &'static [BlendMode] {
    use BlendMode::*;
    match (mode, depth) {
        (ColorMode::Grayscale, SampleType::F32) => &[
            ColorBurn,
            LinearBurn,
            DarkerColor,
            Screen,
            ColorDodge,
            LighterColor,
            Overlay,
            SoftLight,
            HardLight,
            VividLight,
            LinearLight,
            PinLight,
            HardMix,
            Exclusion,
            Hue,
            Saturation,
            Color,
            Luminosity,
        ],
        (ColorMode::Grayscale, _) => greyed_modes(ColorMode::Grayscale, SampleType::U8),
        (ColorMode::Lab, _) => greyed_modes(ColorMode::Lab, SampleType::U8),
        (ColorMode::Rgb, SampleType::F32) => greyed_modes(mode, depth),
        _ => &[],
    }
}

/// An error for `cmd` when `blend` is one of [`greyed_modes`] for `doc`: the dialogs never offer it there.
pub fn check_mode_available(cmd: &str, doc: &Document, blend: BlendMode) -> Result<()> {
    if !greyed_modes(doc.mode, doc.depth).contains(&blend) {
        return Ok(());
    }
    Err(unavailable(cmd, doc, blend))
}

/// An error for `cmd` when `blend` is one of [`greyed_layer_modes`] for `doc`: the New Layer dialogs never offer it.
pub fn check_layer_mode_available(cmd: &str, doc: &Document, blend: BlendMode) -> Result<()> {
    if !greyed_layer_modes(doc.mode, doc.depth).contains(&blend) {
        return Ok(());
    }
    Err(unavailable(cmd, doc, blend))
}

fn unavailable(cmd: &str, doc: &Document, blend: BlendMode) -> EngineError {
    let model = match doc.mode {
        ColorMode::Rgb => "RGB".to_string(),
        ColorMode::Cmyk => "CMYK".to_string(),
        // Their greyed modes hold at every depth, so the depth is not named.
        ColorMode::Indexed => {
            return EngineError::BadParams { cmd: cmd.into(), msg: format!("{} is not available in Indexed Color documents", blend.label()) };
        }
        ColorMode::Bitmap => return EngineError::BadParams { cmd: cmd.into(), msg: format!("{} is not available in Bitmap documents", blend.label()) },
        other => format!("{other:?}"),
    };
    EngineError::BadParams { cmd: cmd.into(), msg: format!("{} is not available in {model} {}-bit documents", blend.label(), doc.depth.bits()) }
}

/// What a pixel of the filled area gets before blending.
pub enum Source<'a> {
    Color([f32; 4]),
    /// An opaque colour that was picked as CMYK inks: `rgba` is its sRGB stand-in (what other
    /// colour models and blend modes use), `cmyk` the inks a CMYK target gets as they are.
    Cmyk {
        rgba: [f32; 4],
        cmyk: [f32; 4],
    },
    /// Straight RGBA per pixel of `rect` (row-major).
    Pixels(Rect, Vec<[f32; 4]>),
    /// Another surface's pixels, as straight RGBA. [`blend_into`] reads them a tile at a time,
    /// so no buffer the size of the filled area is ever held (#9332).
    Surface(&'a Surface),
}

impl Source<'_> {
    /// The straight RGBA the pixel at (`x`, `y`) gets before blending.
    pub fn at(&self, x: i32, y: i32) -> [f32; 4] {
        match self {
            Source::Color(c) => *c,
            Source::Cmyk { rgba, .. } => *rgba,
            Source::Pixels(r, px) => {
                if !r.contains(x, y) {
                    return [0.0; 4];
                }
                let i = (y - r.y0) as usize * r.width() as usize + (x - r.x0) as usize;
                px.get(i).copied().unwrap_or([0.0; 4])
            }
            Source::Surface(src) => src.rgba(x, y),
        }
    }
}

/// `source`'s opaque colour as samples of `fmt` (alpha last, as in [`from_rgba_into`]), or `None`
/// for a source that is not one colour. A CMYK pick keeps its inks in a CMYK target.
pub fn encode_color(fmt: &photocraft_color::PixelFormat, source: &Source, enc: &mut [f32; 8]) -> Option<usize> {
    let (rgba, cmyk) = match source {
        Source::Color(c) if c[3] >= 1.0 => (*c, None),
        Source::Cmyk { rgba, cmyk } => (*rgba, Some(*cmyk)),
        _ => return None,
    };
    let n = from_rgba_into(fmt, rgba, enc);
    if let Some(k) = cmyk
        && fmt.mode == photocraft_color::ColorMode::Cmyk
    {
        enc[..4].copy_from_slice(&k);
    }
    Some(n)
}

/// `src`'s straight RGBA over `tr`, which lies in one tile (so the buffer is at most a tile's).
fn read_tile_rgba(src: &Surface, tr: Rect) -> Result<Vec<[f32; 4]>> {
    let len = tr.width() as usize * tr.height() as usize;
    let mut px = Vec::new();
    px.try_reserve_exact(len).map_err(|_| EngineError::Other("not enough memory while reading a pixel tile; the document was not changed".into()))?;
    px.resize(len, [0.0f32; 4]);
    src.read_rgba_into(tr, &mut px);
    Ok(px)
}

/// `src` over `surf` across `area` (Normal, 100 %), each pixel weighted by `limit` when given:
/// a paste into a layer mask or channel, which keeps the pasted pixels' luminosity (#1035).
pub fn composite_over(surf: &mut Surface, src: &Surface, area: Rect, limit: Option<&Surface>) -> Result<()> {
    blend_into(surf, area, &Source::Surface(src), limit, Blend { mode: BlendMode::Normal, opacity: 1.0, keep_alpha: false, restore: false, threshold: false })
}

/// [`composite_over`] as it read its source before #9332: the whole area as one straight-RGBA
/// buffer. The oracle the per-tile reads are checked against.
#[cfg(test)]
pub(crate) fn composite_over_area_buffer(surf: &mut Surface, src: &Surface, area: Rect, limit: Option<&Surface>) -> Result<()> {
    let mut px = vec![[0.0f32; 4]; area.width() as usize * area.height() as usize];
    src.read_rgba_into(area, &mut px);
    blend_into(
        surf,
        area,
        &Source::Pixels(area, px),
        limit,
        Blend { mode: BlendMode::Normal, opacity: 1.0, keep_alpha: false, restore: false, threshold: false },
    )
}

/// `area` of `surf` filled with an opaque `color` (Normal, 100 %), weighted by `sel` when given:
/// Clear on a targeted alpha channel or the Quick Mask (#2734).
pub fn fill_color(surf: &mut Surface, area: Rect, color: [f32; 4], sel: Option<&Surface>) -> Result<()> {
    blend_into(surf, area, &Source::Color(color), sel, Blend { mode: BlendMode::Normal, opacity: 1.0, keep_alpha: false, restore: false, threshold: false })
}

/// Reuse Edit › Fill's compositing for Edit › Stroke. The stroke's rasterized band
/// is already a grayscale coverage mask; opacity, blend modes and alpha locking
/// must behave identically for both commands at 8/16/32-bit depth.
#[allow(clippy::too_many_arguments)]
pub fn blend_color_mask(
    surf: &mut Surface,
    area: Rect,
    color: [f32; 4],
    picked: Option<[f32; 4]>,
    coverage: &Surface,
    mode: BlendMode,
    opacity: f32,
    preserve_transparency: bool,
) -> Result<()> {
    let source = match picked {
        Some(cmyk) if color[3] >= 1.0 => Source::Cmyk { rgba: color, cmyk },
        _ => Source::Color(color),
    };
    blend_into(surf, area, &source, Some(coverage), Blend { mode, opacity, keep_alpha: preserve_transparency, restore: false, threshold: false })
}

/// How the source goes onto the target.
#[derive(Clone, Copy)]
pub struct Blend {
    pub mode: BlendMode,
    pub opacity: f32,
    /// Leave every pixel's alpha as it was (Preserve Transparency, or locked transparency).
    pub keep_alpha: bool,
    /// Normal mode replaces the pixels, transparency included (History: back to that state).
    pub restore: bool,
    /// Each pixel is either fully painted or left as it is, at a coverage of one half (an Indexed
    /// Color document's fill, which never blends towards a colour outside the table).
    pub threshold: bool,
}

/// `d` moved towards `c` by `k`, in premultiplied space (straight RGBA in and out).
pub fn lerp(d: [f32; 4], c: [f32; 4], k: f32) -> [f32; 4] {
    let a = d[3] * (1.0 - k) + c[3] * k;
    if a <= 0.0 {
        return [0.0; 4];
    }
    let ch = |i: usize| (d[i] * d[3] * (1.0 - k) + c[i] * c[3] * k) / a;
    [ch(0), ch(1), ch(2), a]
}

/// Blend `source` into `surf` over `area`: per pixel, the selection coverage times the opacity,
/// in the blend mode.
/// Works tile by tile in parallel on the encoded pixels (no full-surface f32 round trip).
pub fn blend_into(surf: &mut Surface, area: Rect, source: &Source, sel: Option<&Surface>, b: Blend) -> Result<()> {
    use rayon::prelude::*;
    let fmt = surf.format();
    // An opaque colour in Normal mode at 100 % that may replace alpha: fully covered tiles become
    // one shared solid tile (copy-on-write), which costs nothing per pixel.
    let mut enc = [0.0f32; 8];
    let solid = match encode_color(&fmt, source, &mut enc) {
        Some(n) if b.mode == BlendMode::Normal && b.opacity >= 1.0 && (!b.keep_alpha || !fmt.alpha) => Some(surf.solid_tile(enc.get(..n).unwrap_or(&[]))),
        _ => None,
    };
    let count = area.tiles().count();
    let done = crate::allocation::capacity(count, "blending pixels")?;
    let tiles = surf
        .try_take_tiles(area)
        .map_err(|e| EngineError::Other(format!("not enough memory while preparing pixel tiles ({e}); the document was not changed")))?;
    let done = std::sync::Mutex::new(done);
    tiles.into_par_iter().try_for_each(|(tc, tile)| -> Result<()> {
        let tr = tc.rect().intersect(&area);
        let mask = sel.map(|m| Mask::of(m, tc));
        if let Some(s) = &solid
            && tr == tc.rect()
            // Read the mask tile first so an unreadable scratch copy still invalidates the proof.
            && (sel.and_then(Surface::known_solid_selection).is_some_and(|rect| rect.contains_rect(&tr))
                || mask.as_ref().is_none_or(|m| m.full(tr)))
        {
            done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((tc, s.clone()));
            return Ok(());
        }
        // Nothing selected in this tile (or no opacity): `blend_tile` would leave every pixel as
        // it is, so keep the tile itself rather than a copy the history would hold again (#4517).
        if b.opacity <= 0.0 || mask.as_ref().is_some_and(|m| m.empty(tr)) {
            done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((tc, tile));
            return Ok(());
        }
        let mut tile = match std::sync::Arc::try_unwrap(tile) {
            Ok(tile) => tile,
            Err(tile) => tile
                .try_clone()
                .map_err(|e| EngineError::Other(format!("not enough memory while blending a pixel tile ({e}); the document was not changed")))?,
        };
        // A surface source is read for this tile only.
        let read;
        let source = match source {
            Source::Surface(src) => {
                read = Source::Pixels(tr, read_tile_rgba(src, tr)?);
                &read
            }
            other => other,
        };
        blend_tile(&mut tile.bytes_mut(), &fmt, tc.rect(), tr, source, mask.as_ref(), b);
        done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((tc, std::sync::Arc::new(tile)));
        Ok(())
    })?;
    let done = done.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    surf.put_tiles(done);
    Ok(())
}

/// Map the pixels of `r` that differ from `pre` to their nearest entry of `table`, with no dither,
/// so a fill in an Indexed Color document never leaves the colour table. One tile at a time. With
/// `keep_alpha` (Preserve Transparency, locked transparency) each pixel keeps its alpha and only its
/// colour snaps, as if opaque; otherwise the table's transparent entry may take a mostly clear pixel.
pub fn keep_in_color_table(table: &photocraft_doc::ColorTable, pre: &Surface, surf: &mut Surface, r: Rect, keep_alpha: bool) {
    use photocraft_algo::quantize::{Dither, quantize};
    if table.colors.is_empty() {
        return;
    }
    let fmt = surf.format();
    let n = fmt.channels();
    let mut enc = [0.0f32; 8];
    for tc in r.tiles() {
        let t = tc.rect().intersect(&r);
        if t.is_empty() || !surf.has_tiles_in(t) {
            continue;
        }
        let (before, mut data) = (pre.read_region(t), surf.read_region(t));
        let (mut changed, mut px) = (Vec::new(), Vec::new());
        for (i, (q, b)) in data.chunks_exact(n).zip(before.chunks_exact(n)).enumerate() {
            if q != b {
                changed.push(i);
                px.push(to_rgba(&fmt, q));
            }
        }
        if px.is_empty() {
            continue;
        }
        let w = px.len();
        let alphas: Vec<f32> = if keep_alpha { px.iter_mut().map(|c| std::mem::replace(&mut c[3], 1.0)).collect() } else { Vec::new() };
        quantize(&mut px, w, &table.colors, Dither::None, 0.0, table.transparent.map(usize::from));
        if keep_alpha {
            px.iter_mut().zip(&alphas).for_each(|(c, a)| c[3] = *a);
        }
        let mut mapped = changed.into_iter().zip(px).peekable();
        let mut moved = false;
        for (i, q) in data.chunks_exact_mut(n).enumerate() {
            if let Some((_, c)) = mapped.next_if(|(j, _)| *j == i) {
                let m = from_rgba_into(&fmt, c, &mut enc);
                for (d, v) in q.iter_mut().zip(enc.iter().take(m)) {
                    moved |= (*d - *v).abs() > 1e-6;
                    *d = *v;
                }
            }
        }
        // Already table colours (a snapped fill colour's shared solid tiles): writing them back
        // would copy every shared tile for nothing.
        if moved {
            surf.write_region(t, &data);
        }
    }
}

/// Snap every pixel of `area` that `sel` covers (all of them without one) to black below 50 % grey and to white from
/// it, on the first sample: a Bitmap document's 1-bit pixels after a fill (#17475). Alpha is left as it is.
pub fn snap_black_white(surf: &mut Surface, area: Rect, sel: Option<&Surface>) -> Result<()> {
    let fmt = surf.format();
    let n = fmt.channels();
    let bpp = fmt.bytes_per_pixel();
    let snapped = |pb: &[u8]| {
        let v = photocraft_color::read_sample(pb, fmt.sample, 0);
        if v >= 0.5 { 1.0 } else { 0.0 }
    };
    let selected = |mask: Option<&Mask>, x: i32, y: i32| mask.is_none_or(|m| m.at(x, y) > 0.0);
    let tiles = surf
        .try_take_tiles(area)
        .map_err(|e| EngineError::Other(format!("not enough memory while preparing pixel tiles ({e}); the document was not changed")))?;
    let mut done = crate::allocation::capacity(tiles.len(), "snapping pixels to black or white")?;
    for (tc, tile) in tiles {
        let tr = tc.rect().intersect(&area);
        let mask = sel.map(|m| Mask::of(m, tc));
        let at = |x: i32, y: i32| ((y - tc.rect().y0) as usize * TILE_SIZE as usize + (x - tc.rect().x0) as usize) * bpp;
        // Tiles already black and white (a solid black or white fill, untouched pixels) stay shared.
        let grey = {
            let bytes = tile.bytes();
            (tr.y0..tr.y1).any(|y| {
                (tr.x0..tr.x1).any(|x| {
                    selected(mask.as_ref(), x, y)
                        && bytes.get(at(x, y)..at(x, y) + bpp).is_some_and(|pb| photocraft_color::read_sample(pb, fmt.sample, 0) != snapped(pb))
                })
            })
        };
        if !grey {
            done.push((tc, tile));
            continue;
        }
        let mut tile = match std::sync::Arc::try_unwrap(tile) {
            Ok(tile) => tile,
            Err(tile) => tile
                .try_clone()
                .map_err(|e| EngineError::Other(format!("not enough memory while snapping a pixel tile ({e}); the document was not changed")))?,
        };
        {
            let mut bytes = tile.bytes_mut();
            let mut px = [0.0f32; 8];
            for y in tr.y0..tr.y1 {
                for x in tr.x0..tr.x1 {
                    if !selected(mask.as_ref(), x, y) {
                        continue;
                    }
                    let i = at(x, y);
                    let Some(pb) = bytes.get_mut(i..i + bpp) else { continue };
                    for (c, v) in px.iter_mut().enumerate().take(n) {
                        *v = photocraft_color::read_sample(pb, fmt.sample, c);
                    }
                    px[0] = snapped(pb);
                    photocraft_raster::encode_pixel(&fmt, &px[..n.min(8)], pb);
                }
            }
        }
        done.push((tc, std::sync::Arc::new(tile)));
    }
    surf.put_tiles(done);
    Ok(())
}

/// The selection's coverage over one tile (its channel 0).
pub struct Mask<'a> {
    bytes: Option<photocraft_raster::TileBytes<'a>>,
    default: &'a [u8],
    fmt: photocraft_color::PixelFormat,
    origin: Rect,
}

impl<'a> Mask<'a> {
    /// `sel` over the tile at `tc` (its default pixel where it has no tile there).
    pub fn of(sel: &'a Surface, tc: photocraft_geom::TileCoord) -> Self {
        Mask { bytes: sel.tile(tc).map(|t| t.bytes()), default: sel.default_bytes(), fmt: sel.format(), origin: tc.rect() }
    }
    pub fn at(&self, x: i32, y: i32) -> f32 {
        let bytes = self.bytes.as_deref().unwrap_or(self.default);
        let bpp = self.fmt.bytes_per_pixel();
        // A default-pixel mask is one pixel long: every position reads it.
        let i = if bytes.len() == bpp { 0 } else { ((y - self.origin.y0) as usize * TILE_SIZE as usize + (x - self.origin.x0) as usize) * bpp };
        bytes.get(i..i + bpp).map_or(0.0, |px| photocraft_color::read_sample(px, self.fmt.sample, 0))
    }
    /// Fully selected over `r`?
    pub fn full(&self, r: Rect) -> bool {
        (r.y0..r.y1).all(|y| (r.x0..r.x1).all(|x| self.at(x, y) >= 1.0))
    }
    /// Whether nothing in `r` is selected.
    pub fn empty(&self, r: Rect) -> bool {
        (r.y0..r.y1).all(|y| (r.x0..r.x1).all(|x| self.at(x, y) <= 0.0))
    }
}

/// Blend into one tile's encoded pixels (`bytes`, the tile at `origin`) over `tr`.
pub fn blend_tile(bytes: &mut [u8], fmt: &photocraft_color::PixelFormat, origin: Rect, tr: Rect, source: &Source, mask: Option<&Mask>, b: Blend) {
    let Blend { mode, opacity, keep_alpha, restore, threshold } = b;
    let n = fmt.channels();
    let bpp = fmt.bytes_per_pixel();
    let blend = if mode == BlendMode::Dissolve { BlendMode::Normal } else { mode };
    let mut px = [0.0f32; 8];
    let mut enc = [0.0f32; 8];
    // An opaque colour at full coverage in Normal mode just replaces the colour (and the alpha
    // unless it is kept): copy its encoded bytes.
    let opaque = match encode_color(fmt, source, &mut enc) {
        Some(m) if mode == BlendMode::Normal => {
            let mut bytes = vec![0u8; bpp];
            photocraft_raster::encode_pixel(fmt, enc.get(..m.min(n)).unwrap_or(&[]), &mut bytes);
            // Keeping alpha: copy the colour samples only (alpha is the last sample).
            let keep = if keep_alpha && fmt.alpha { bpp - bpp / n.max(1) } else { bpp };
            Some((bytes, keep))
        }
        _ => None,
    };
    for y in tr.y0..tr.y1 {
        let row = (y - origin.y0) as usize * TILE_SIZE as usize;
        for x in tr.x0..tr.x1 {
            let mut k = mask.map_or(1.0, |m| m.at(x, y)) * opacity;
            if threshold {
                k = if k >= 0.5 { 1.0 } else { 0.0 };
            }
            if k <= 0.0 {
                continue;
            }
            let i = (row + (x - origin.x0) as usize) * bpp;
            let Some(pb) = bytes.get_mut(i..i + bpp) else { continue };
            if k >= 1.0
                && let Some((enc_px, keep)) = &opaque
            {
                if let (Some(dst), Some(src)) = (pb.get_mut(..*keep), enc_px.get(..*keep)) {
                    dst.copy_from_slice(src);
                }
                continue;
            }
            for (c, v) in px.iter_mut().enumerate().take(n) {
                *v = photocraft_color::read_sample(pb, fmt.sample, c);
            }
            // Normal CMYK fills blend the chosen separation directly. Converting
            // through the display RGB would discard it at partial opacity/coverage.
            if fmt.mode == photocraft_color::ColorMode::Cmyk
                && mode == BlendMode::Normal
                && let Source::Cmyk { cmyk, .. } = source
            {
                let alpha = if fmt.alpha { px[4] } else { 1.0 };
                let out_alpha = k + alpha * (1.0 - k);
                let weight = if keep_alpha || !fmt.alpha {
                    k
                } else if out_alpha > 0.0 {
                    k / out_alpha
                } else {
                    0.0
                };
                for (channel, ink) in cmyk.iter().enumerate() {
                    enc[channel] = px[channel] * (1.0 - weight) + ink * weight;
                }
                if fmt.alpha {
                    enc[4] = if keep_alpha { alpha } else { out_alpha };
                }
                photocraft_raster::encode_pixel(fmt, &enc[..n.min(8)], pb);
                continue;
            }
            let d = to_rgba(fmt, &px[..n.min(8)]);
            let mut c = source.at(x, y);
            if mode == BlendMode::Dissolve {
                // Dissolve: each pixel is either fully painted or untouched, with the coverage as odds.
                k = if photocraft_color::dither_noise(x, y) < c[3] * k { 1.0 } else { 0.0 };
                c[3] = 1.0;
                if k <= 0.0 {
                    continue;
                }
            }
            let keep = keep_alpha || !fmt.alpha;
            let mut o = if restore && blend == BlendMode::Normal {
                lerp(d, c, k)
            } else if keep {
                // Alpha kept: source atop, so a half-transparent pixel takes the new colour by the
                // source alpha alone (#5783).
                photocraft_color::blend::composite_atop(blend, d, c, k)
            } else {
                photocraft_color::blend::composite(blend, d, c, k)
            };
            if keep {
                o[3] = d[3];
            }
            let m = from_rgba_into(fmt, o, &mut enc);
            photocraft_raster::encode_pixel(fmt, enc.get(..m.min(n)).unwrap_or(&[]), pb);
        }
    }
}

#[cfg(test)]
mod tests;
