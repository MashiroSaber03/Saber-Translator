//! Float mask inputs meet stored GRAY8 selections at the tile boundary. No dense copy of
//! the previous selection or of the combined result is needed.

use super::{SelectionMode, combine, combine_scaled, coverage8};
use crate::photo_util::par_map;
use photocraft_color::PixelFormat;
use photocraft_geom::{Rect, TILE_SIZE, TileCoord};
use photocraft_raster::{Surface, Tile};
use std::sync::Arc;

/// Combines a mask covering only `band` (zero elsewhere). Add and Subtract retain the old
/// selection outside it, including pixels sharing a tile with the band's edges. Replace
/// and Intersect return only the selection inside the band. Missing mask samples read zero.
pub fn combine_band(old: Option<&Surface>, mask: &[f32], band: Rect, mode: SelectionMode) -> Option<Surface> {
    band_with(old, mask, band, mode, Arithmetic::Extremes)
}

/// [`combine_band`] with the channel arithmetic of [`combine_scaled`]: inside `band` it gives
/// what [`combine_scaled`] gives there, and a zero mask leaves the old coverage unchanged under
/// both arithmetics, so Add and Subtract keep it outside the band as before.
pub fn combine_band_scaled(old: Option<&Surface>, mask: &[f32], band: Rect, mode: SelectionMode) -> Option<Surface> {
    band_with(old, mask, band, mode, Arithmetic::Scaled)
}

fn band_with(old: Option<&Surface>, mask: &[f32], band: Rect, mode: SelectionMode, arithmetic: Arithmetic) -> Option<Surface> {
    let combine: fn(Option<&Surface>, &[f32], Rect, SelectionMode) -> Option<Surface> = match arithmetic {
        Arithmetic::Extremes => combine,
        Arithmetic::Scaled => combine_scaled,
    };
    let keep = matches!(mode, SelectionMode::Add | SelectionMode::Subtract);
    if !keep || old.is_none() {
        return combine(old, mask, band, mode);
    }
    if band.is_empty() {
        return old.cloned();
    }
    if old.is_none_or(|s| s.format() == PixelFormat::GRAY8) {
        return gray8_with(old, mask, band, mode, true, arithmetic);
    }
    // Preserve the format and conversion behavior of unusual selection surfaces. The normal
    // GRAY8 path above never materializes these band-sized buffers.
    let inside = combine(old, mask, band, mode);
    let mut out = old.cloned()?;
    let values = inside.map_or_else(|| vec![0.0; band.width() as usize * band.height() as usize], |s| s.read_region(band));
    if out.channels() == 1 {
        out.write_region(band, &values);
    } else {
        // A selection uses its first channel as coverage. Broadcast it when writing back to
        // an unusual multichannel surface, rather than passing a short buffer to write_region.
        let pixels: Vec<f32> = values.iter().flat_map(|v| std::iter::repeat_n(*v, out.channels())).collect();
        out.write_region(band, &pixels);
    }
    out.prune();
    (out.tile_count() > 0).then_some(out)
}

/// How two 8-bit coverages meet where both are partial. Fully selected and unselected pixels
/// combine the same way under both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Arithmetic {
    /// The selection tools': Add keeps the larger coverage, Subtract takes the clipped
    /// difference and Intersect keeps the smaller.
    Extremes,
    /// A channel loaded as a selection (Photoshop's channel arithmetic): Add screens
    /// (`a + b − a·b`), Subtract keeps what the new coverage leaves (`a·(1 − b)`) and Intersect
    /// multiplies (`a·b`). Intersecting a partial selection with itself narrows it.
    Scaled,
}

impl Arithmetic {
    pub(super) fn apply(self, mode: SelectionMode, prev: u8, new: u8) -> u8 {
        match (self, mode) {
            (_, SelectionMode::Replace) => new,
            (Arithmetic::Extremes, SelectionMode::Add) => prev.max(new),
            (Arithmetic::Extremes, SelectionMode::Subtract) => prev.saturating_sub(new),
            (Arithmetic::Extremes, SelectionMode::Intersect) => prev.min(new),
            (Arithmetic::Scaled, SelectionMode::Add) => u8::MAX - mul8(u8::MAX - prev, u8::MAX - new),
            (Arithmetic::Scaled, SelectionMode::Subtract) => mul8(prev, u8::MAX - new),
            (Arithmetic::Scaled, SelectionMode::Intersect) => mul8(prev, new),
        }
    }
}

/// `a·b / 255` rounded to the nearest byte, exactly, for every pair of bytes.
pub(super) fn mul8(a: u8, b: u8) -> u8 {
    let t = u32::from(a) * u32::from(b) + 128;
    u8::try_from((t + (t >> 8)) >> 8).unwrap_or(u8::MAX)
}

pub(super) fn gray8(old: Option<&Surface>, mask: &[f32], area: Rect, mode: SelectionMode, keep_outside: bool) -> Option<Surface> {
    gray8_with(old, mask, area, mode, keep_outside, Arithmetic::Extremes)
}

pub(super) fn gray8_with(old: Option<&Surface>, mask: &[f32], area: Rect, mode: SelectionMode, keep_outside: bool, arithmetic: Arithmetic) -> Option<Surface> {
    build(old, area, mode, keep_outside, arithmetic, |i| coverage8(mask.get(i).copied().unwrap_or(0.0)))
}

pub(super) fn gray8_bytes(old: Option<&Surface>, mask: &[u8], area: Rect, mode: SelectionMode) -> Option<Surface> {
    let keep = matches!(mode, SelectionMode::Add | SelectionMode::Subtract);
    if area.is_empty() {
        return if keep { old.cloned().filter(|s| !s.content_bounds().is_empty()) } else { None };
    }
    build(old, area, mode, keep, Arithmetic::Extremes, |i| mask.get(i).copied().unwrap_or(0))
}

fn build(
    old: Option<&Surface>,
    area: Rect,
    mode: SelectionMode,
    keep_outside: bool,
    arithmetic: Arithmetic,
    sample: impl Fn(usize) -> u8 + Sync,
) -> Option<Surface> {
    let mut out = if keep_outside { old.cloned().unwrap_or_else(|| Surface::new(PixelFormat::GRAY8)) } else { Surface::new(PixelFormat::GRAY8) };
    let default = old.and_then(|s| s.default_bytes().first()).copied().unwrap_or(0);
    let out_default = out.default_bytes().first().copied().unwrap_or(0);
    let (blank, full) = (out.solid_tile(&[0.0]), out.solid_tile(&[1.0]));
    let untouched = out.solid_tile(&[f32::from(out_default) / 255.0]);
    let coords: Vec<TileCoord> = area.tiles().collect();
    let width = area.width() as usize;
    let ts = TILE_SIZE as usize;
    let built = par_map(coords.len(), |k| {
        let tc = *coords.get(k)?;
        let rect = tc.rect();
        let cut = rect.intersect(&area);
        let previous = old.and_then(|s| s.tile(tc));
        let mut tile = Tile::clone(if keep_outside { previous.unwrap_or(&untouched) } else { &blank });
        for y in cut.y0..cut.y1 {
            let offset = y.abs_diff(rect.y0) as usize * ts + cut.x0.abs_diff(rect.x0) as usize;
            let len = cut.width() as usize;
            let mut data = tile.bytes_mut();
            let Some(dst) = data.get_mut(offset..offset + len) else { continue };
            let previous_bytes = previous.map(|t| t.bytes());
            let src = previous_bytes.as_ref().and_then(|t| t.get(offset..offset + len));
            let start = (y.abs_diff(area.y0) as usize).checked_mul(width).and_then(|i| i.checked_add(cut.x0.abs_diff(area.x0) as usize));
            for (i, d) in dst.iter_mut().enumerate() {
                let new = start.and_then(|j| j.checked_add(i)).map(&sample).unwrap_or(0);
                let prev = src.and_then(|s| s.get(i)).copied().unwrap_or(default);
                *d = arithmetic.apply(mode, prev, new);
            }
        }
        let (lo, hi) = tile.bytes().iter().fold((u8::MAX, 0u8), |(lo, hi), b| (lo.min(*b), hi.max(*b)));
        let tile = if lo == out_default && hi == out_default {
            None
        } else if previous.is_some_and(|p| *p.bytes() == *tile.bytes()) {
            previous.cloned()
        } else if lo == u8::MAX {
            Some(Arc::clone(&full))
        } else {
            Some(Arc::new(tile))
        };
        Some((tc, tile))
    });
    for (tc, tile) in built.into_iter().flatten() {
        match tile {
            Some(tile) => out.put_tiles([(tc, tile)]),
            None if keep_outside && out.tile(tc).is_some() => drop(out.take_tiles(tc.rect())),
            None => {}
        }
    }
    if keep_outside {
        out.prune();
    }
    (out.tile_count() > 0).then_some(out)
}

#[cfg(test)]
mod tests;
