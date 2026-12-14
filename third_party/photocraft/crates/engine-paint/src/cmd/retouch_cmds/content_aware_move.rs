//! The Content-Aware Move Tool as a command: move or duplicate the selected pixels, and let
//! content-aware fill close the gaps.
//!
//! The selection is the content, `offset` how far the user dragged it. At the new place the content
//! is pasted and a band along its edge, inside the selection, is re-synthesised from the surroundings
//! so that it merges in. `color` decides how that pasted middle meets the new surroundings. In `move`
//! mode the place the content left is then filled content-aware (`extend` keeps it). That fill never
//! samples the moved content, so the object doesn't come back as a ghost; the edge band may sample it
//! (it is the context the band blends towards), but not the content's old place.
//!
//! Measured on Photoshop 25.4 (a 60 px selection holding a ring-shaped object, dragged 150 px):
//! * **Structure** 3 to 7 give the same result, bit for bit: the content is copied exactly up to
//!   about 8 px from the selection's edge, and that band blends into the surroundings. 2 widens the
//!   band; 1 re-synthesises the content too, so even its middle is no longer an exact copy.
//! * **Color** 0 pastes the middle as it is. Content-Aware Move keeps that middle through Color 5.
//!   Above 5, when every colour channel's mean shift agrees (a brightness change), the middle moves
//!   toward the new surroundings, the whole way at Color 10. A hue change leaves the middle alone.
//!   The edge band still blends at every Color.
//!
//! The selection moves with the content, as in Photoshop. A soft selection counts wherever it is
//! above zero (as the Patch Tool's); the band does the blending. The fills are PatchMatch
//! completions and can take seconds on large selections, so the command runs as a background job
//! (#210): with progress, cancellable, and the document unchanged until it applies. The Patch
//! Tool's Content-Aware mode fills its selection from the surroundings instead (see `patch`).
//!
//! **Transform On Drop** (the options-bar checkbox): after the drop a transform box lets the user
//! scale and rotate the content before the blend is computed. `scaleX` / `scaleY` (%) and
//! `rotate` (degrees, clockwise) scale and turn the content about the centre of the selection's
//! bounds before `offset` moves it, as `select.transformSelection` does; the selection is
//! transformed with it. A patch, transformed or plain, may reach past the canvas edge (Photoshop
//! lets the box go there): what lands outside is dropped, and the selection that follows the
//! content is cut off at the edge too. Only a move that leaves nothing on the canvas is refused.

use photocraft_algo::content_aware::{FillOptions, color_amount, color_level, fill_with};
use photocraft_algo::transform::{Homography, Interp};

use super::patch::{coverage, offset, selection_area, target_layer};
use super::{
    Document, EngineError, LayerContent, LayerId, Rect, Region, Result, SampleLayers, Session, Surface, Value, alpha_index, bad, clamp_samples,
    composite_region, damage_json, flag, has_pixel_layer, json, string, targets_pixels,
};

const CMD: &str = "paint.contentAwareMove";

/// Largest selection, in pixels of its bounding box (as the Patch Tool's). Each fill window is the
/// selection plus a margin; at this size one window holds about 37 M pixels and the completion's
/// working set stays within a few GB.
const MAX_PIXELS: u64 = 16 << 20;

/// Cap on the sampling margin around the content (the window grows with the selection).
const MAX_MARGIN: i32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// The content leaves its place, which is filled from the surroundings.
    Move,
    /// The content is duplicated; its place stays.
    Extend,
}

/// A pixel target and a selection to move.
pub(super) fn enabled(s: &Session) -> std::result::Result<(), String> {
    has_pixel_layer(s)?;
    let d = s.active().ok_or("no document open")?;
    if d.doc.selection.is_some() { Ok(()) } else { Err("select the area to move first".into()) }
}

/// Optional whole-number param in `lo..=hi`; absent or null gives `default`.
fn level(p: &Value, k: &str, default: u8, lo: u8, hi: u8) -> Result<u8> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && (f64::from(lo)..=f64::from(hi)).contains(&x) => Ok(x.round() as u8),
            _ => Err(bad(CMD, format!("`{k}` must be a number {lo}..{hi}"))),
        },
    }
}

/// The pixels a step reads and writes: a layer (or, with `None`, the channel `p` targets), and
/// whether reading samples the visible composite (Sample All Layers).
#[derive(Clone, Copy, Debug)]
pub(super) struct Target {
    pub id: Option<LayerId>,
    pub all_layers: bool,
}

/// What a move does, checked before any work starts.
#[derive(Clone, Copy, Debug)]
struct Plan {
    target: Target,
    canvas: Rect,
    /// The selected area (where the content comes from).
    area: Rect,
    offset: (i32, i32),
    /// Transform On Drop: where a source point lands (scale and rotation about the area's centre,
    /// then the offset); `None` for a plain move by `offset`.
    map: Option<Homography>,
    /// Where the content lands (the moved area, or the transformed one's bounds), on the canvas.
    dest: Rect,
    mode: Mode,
    structure: u8,
    color: u8,
    /// Most pixels the fills may sample around the content ([`MAX_MARGIN`], less for a preview).
    margin: i32,
}

/// Transform On Drop's `scaleX` / `scaleY` (%) and `rotate` (degrees): the map from a source point
/// to where it lands, about the centre of `area` and then moved by `offset`. `None` when the params
/// leave the content as it is (a plain move).
fn placement(p: &Value, area: Rect, (dx, dy): (i32, i32)) -> Result<Option<Homography>> {
    let num = |k: &str, default: f64| -> Result<f64> {
        match p.get(k) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(CMD, format!("`{k}` must be a finite number"))),
        }
    };
    let scale = |k: &str| -> Result<f64> {
        let v = num(k, 100.0)?;
        // 1% to 10000% either way (a negative scale flips): beyond that the content collapses to
        // nothing or outgrows any selection the move can take.
        if (1.0..=10_000.0).contains(&v.abs()) { Ok(v / 100.0) } else { Err(bad(CMD, format!("`{k}` must be 1..10000 % (or -10000..-1 to flip)"))) }
    };
    let (sx, sy) = (scale("scaleX")?, scale("scaleY")?);
    let deg = num("rotate", 0.0)?;
    if deg.abs() > 36_000.0 {
        return Err(bad(CMD, "`rotate` must be -36000..36000 degrees"));
    }
    let deg = deg.rem_euclid(360.0);
    if sx == 1.0 && sy == 1.0 && deg == 0.0 {
        return Ok(None);
    }
    let (cx, cy) = (f64::from(area.x0 + area.x1) / 2.0, f64::from(area.y0 + area.y1) / 2.0);
    let t = |x: f64, y: f64| Homography([1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0]);
    let (sa, ca) = deg.to_radians().sin_cos();
    let rot = Homography([ca, -sa, 0.0, sa, ca, 0.0, 0.0, 0.0, 1.0]);
    let scale = Homography([sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0]);
    Ok(Some(t(cx + f64::from(dx), cy + f64::from(dy)).mul(&rot).mul(&scale).mul(&t(-cx, -cy))))
}

/// The pixel bounds of `r` mapped by `h`.
fn mapped_bounds(h: &Homography, r: Rect) -> Rect {
    let corners = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)].map(|(x, y)| h.apply(f64::from(x), f64::from(y)));
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (x, y) in corners {
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return Rect::EMPTY;
    }
    // Rounded inwards by a hair so an exact scale doesn't grow the bounds by a pixel.
    let clamp = |v: f64| v.clamp(-1e8, 1e8) as i32;
    Rect::new(clamp((x0 + 1e-6).floor()), clamp((y0 + 1e-6).floor()), clamp((x1 - 1e-6).ceil()), clamp((y1 - 1e-6).ceil()))
}

/// `src` resampled (bilinear, edges clamped) through `inv` (destination → source) over `rect`:
/// the content as it lands. Works on float samples, so at any depth; rows in parallel.
fn resample(src: &Region, inv: &Homography, rect: Rect) -> Region {
    use rayon::prelude::*;
    let (sw, sh, n) = (src.rect.width() as usize, src.rect.height() as usize, src.ch);
    let w = rect.width() as usize;
    let mut out = Region { rect, ch: n, data: vec![0.0; w * rect.height() as usize * n] };
    if sw == 0 || sh == 0 || w == 0 || n == 0 {
        return out;
    }
    let px = |x: usize, y: usize, c: usize| src.data.get((y * sw + x) * n + c).copied().unwrap_or(0.0);
    out.data.par_chunks_mut(w * n).enumerate().for_each(|(row, line)| {
        let qy = rect.y0 + row as i32;
        for (col, dst) in line.chunks_exact_mut(n).enumerate() {
            let qx = rect.x0 + col as i32;
            let (sx, sy) = inv.apply(f64::from(qx) + 0.5, f64::from(qy) + 0.5);
            let fx = (sx - 0.5 - f64::from(src.rect.x0)).clamp(0.0, (sw - 1) as f64);
            let fy = (sy - 0.5 - f64::from(src.rect.y0)).clamp(0.0, (sh - 1) as f64);
            if !(fx.is_finite() && fy.is_finite()) {
                continue;
            }
            let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(sw - 1), (y0 + 1).min(sh - 1));
            let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
            for (c, d) in dst.iter_mut().enumerate() {
                let top = px(x0, y0, c) * (1.0 - tx) + px(x1, y0, c) * tx;
                let bottom = px(x0, y1, c) * (1.0 - tx) + px(x1, y1, c) * tx;
                *d = top * (1.0 - ty) + bottom * ty;
            }
        }
    });
    out
}

/// Which pixels of `rect` the content of `area` covers once mapped (`inv`: destination to source, nearest): the shape
/// [`landed_mask`] samples a full-coverage selection through, without building that coverage.
fn mapped_area_mask(area: Rect, inv: &Homography, rect: Rect) -> Vec<bool> {
    let w = rect.width() as usize;
    (0..w * rect.height() as usize)
        .map(|i| {
            let (qx, qy) = (rect.x0 + (i % w) as i32, rect.y0 + (i / w) as i32);
            let (sx, sy) = inv.apply(f64::from(qx) + 0.5, f64::from(qy) + 0.5);
            (f64::from(area.x0)..f64::from(area.x1)).contains(&sx.floor()) && (f64::from(area.y0)..f64::from(area.y1)).contains(&sy.floor())
        })
        .collect()
}

/// The selection's shape as it lands over `rect`: `cov` (coverage over `area`) sampled through
/// `inv` (destination → source), nearest, set wherever it is above zero (as [`mask`]).
fn landed_mask(cov: &[f32], area: Rect, inv: &Homography, rect: Rect) -> Vec<bool> {
    let w = rect.width() as usize;
    (0..w * rect.height() as usize)
        .map(|i| {
            let (qx, qy) = (rect.x0 + (i % w) as i32, rect.y0 + (i / w) as i32);
            let (sx, sy) = inv.apply(f64::from(qx) + 0.5, f64::from(qy) + 0.5);
            let (x, y) = (sx.floor(), sy.floor());
            if !(f64::from(area.x0)..f64::from(area.x1)).contains(&x) || !(f64::from(area.y0)..f64::from(area.y1)).contains(&y) {
                return false;
            }
            let j = (y as i32 - area.y0) as usize * area.width() as usize + (x as i32 - area.x0) as usize;
            cov.get(j).is_some_and(|c| *c > 0.0)
        })
        .collect()
}

/// Everything a move is checked for except that a selected pixel lands on the canvas ([`check_lands`]),
/// which can read a whole large selection: cheap, so a caller can plan on the UI thread and run the
/// scan in its job.
fn plan_unchecked(s: &Session, p: &Value, margin: i32) -> Result<Plan> {
    let mode = match string(p, "mode", "move") {
        "move" => Mode::Move,
        "extend" => Mode::Extend,
        o => return Err(bad(CMD, format!("unknown mode `{o}` (move|extend)"))),
    };
    let structure = level(p, "structure", 4, 1, 7)?;
    let color = level(p, "color", 0, 0, 10)?;
    let (dx, dy) = offset(CMD, p)?;
    let id = target_layer(s, p)?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let canvas = d.doc.bounds();
    let sel = d.doc.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to move first"))?;
    let area = selection_area(sel, canvas);
    if area.is_empty() {
        return Err(bad(CMD, "the selection is empty"));
    }
    let pixels = u64::from(area.width()) * u64::from(area.height());
    if pixels > MAX_PIXELS {
        return Err(bad(CMD, format!("the selection is too large to move ({pixels} pixels, at most {MAX_PIXELS})")));
    }
    let map = placement(p, area, (dx, dy))?;
    if map.is_none() && (dx, dy) == (0, 0) {
        return Err(bad(CMD, "drag the selection to where the content should go"));
    }
    let dest = landing(map.as_ref(), area, (dx, dy), canvas)?;
    let all_layers = flag(p, "sampleAllLayers", false) && targets_pixels(p);
    Ok(Plan { target: Target { id, all_layers }, canvas, area, offset: (dx, dy), map, dest, mode, structure, color, margin })
}

/// The error of a move whose selection lands on no canvas pixel (see [`selected_pixel_lands`]).
fn check_lands(sel: &Surface, plan: &Plan) -> Result<()> {
    if selected_pixel_lands(sel, plan.area, plan.map.as_ref(), plan.offset, plan.dest) {
        Ok(())
    } else {
        Err(bad(CMD, "no selected pixel of the moved selection lands on the canvas"))
    }
}

/// Whether any selected pixel of the moved (or transformed) selection falls inside `dest`, the
/// part of its bounds that is on the canvas. A round selection dragged towards a corner can keep
/// only a corner of its bounding box there; moving that would erase the old place and paste nothing.
/// Always scanned, never assumed from the bounds: a heavily scaled-down selection can land on no
/// pixel centre although its whole bounds are on the canvas. The plain path reads in 64-row bands,
/// the transformed path reads the coverage of the inverse-mapped sub-rect once; both stop at the
/// first selected pixel.
fn selected_pixel_lands(sel: &Surface, area: Rect, map: Option<&Homography>, (dx, dy): (i32, i32), dest: Rect) -> bool {
    match map {
        None => any_selected(sel, dest.translate(-dx, -dy)),
        Some(h) => {
            // `run_move` reports the collapsed transform.
            let Some(inv) = h.inverse() else { return true };
            let corners = [(dest.x0, dest.y0), (dest.x1, dest.y0), (dest.x0, dest.y1), (dest.x1, dest.y1)].map(|(x, y)| inv.apply(f64::from(x), f64::from(y)));
            if corners.iter().any(|(x, y)| !(x.is_finite() && y.is_finite())) {
                return true;
            }
            let lo = |f: fn(f64, f64) -> f64, pick: fn(&(f64, f64)) -> f64| corners.iter().map(pick).fold(pick(&corners[0]), f);
            let clamp = |v: f64| v.clamp(-1e8, 1e8) as i32;
            let sub = Rect::new(
                clamp(lo(f64::min, |c| c.0).floor() - 1.0),
                clamp(lo(f64::min, |c| c.1).floor() - 1.0),
                clamp(lo(f64::max, |c| c.0).ceil() + 1.0),
                clamp(lo(f64::max, |c| c.1).ceil() + 1.0),
            )
            .intersect(&area);
            if sub.is_empty() {
                return false;
            }
            let cov = coverage(sel, sub);
            let w = sub.width() as usize;
            (dest.y0..dest.y1).any(|qy| {
                (dest.x0..dest.x1).any(|qx| {
                    let (sx, sy) = inv.apply(f64::from(qx) + 0.5, f64::from(qy) + 0.5);
                    let (x, y) = (sx.floor(), sy.floor());
                    if !(f64::from(sub.x0)..f64::from(sub.x1)).contains(&x) || !(f64::from(sub.y0)..f64::from(sub.y1)).contains(&y) {
                        return false;
                    }
                    let j = (y as i32 - sub.y0) as usize * w + (x as i32 - sub.x0) as usize;
                    cov.get(j).is_some_and(|c| *c > 0.0)
                })
            })
        }
    }
}

/// Whether any pixel of `sel` over `rect` is above zero: read in bands of 64 rows (one buffer),
/// stopping at the first hit.
fn any_selected(sel: &Surface, rect: Rect) -> bool {
    let n = sel.channels().max(1);
    let mut buf = Vec::new();
    let mut y = rect.y0;
    while y < rect.y1 {
        let band = Rect::new(rect.x0, y, rect.x1, y.saturating_add(64).min(rect.y1));
        sel.read_region_into(band, &mut buf);
        if buf.chunks_exact(n).any(|px| px.first().is_some_and(|c| *c > 0.0)) {
            return true;
        }
        y = band.y1;
    }
    false
}

/// Whether `s` selects anything: its default pixel (outside every tile) is set, as for an
/// inverted selection, or some pixel differs from it.
fn selects_something(s: &Surface) -> bool {
    s.default_pixel().first().copied().unwrap_or(0.0) > 0.0 || !s.content_bounds().is_empty()
}

/// The parts of `r` outside `keep`: above, below, left of and right of it.
fn outside_of(r: Rect, keep: Rect) -> impl Iterator<Item = Rect> {
    let (y0, y1) = (keep.y0.clamp(r.y0, r.y1), keep.y1.clamp(r.y0, r.y1));
    [
        Rect::new(r.x0, r.y0, r.x1, y0),
        Rect::new(r.x0, y1, r.x1, r.y1),
        Rect::new(r.x0, y0, keep.x0.clamp(r.x0, r.x1), y1),
        Rect::new(keep.x1.clamp(r.x0, r.x1), y0, r.x1, y1),
    ]
    .into_iter()
    .filter(|piece| !piece.is_empty())
}

/// `sel` (the selection after the move) kept only where the content landed: `dest` for a plain move, the part of it the
/// mapped area covers (`shape(r)`: which pixels of `r` the area covers) for a transformed one. Whatever the selection's
/// default pixel: what was shifted or warped past the canvas edge, onto pixels nothing was pasted on, or (inverted
/// selection) the default pixel's strip the move vacated or the corners outside a rotated landing is not selected.
/// Sparse: zeros are written over existing tiles and, for an inverted selection, over the canvas outside `dest`
/// (a solid fill shares one tile however large it is); no canvas-sized surface is built, and the selection stays
/// inverted.
fn clip_to_landed(mut sel: Surface, canvas: Rect, dest: Rect, shape: Option<&dyn Fn(Rect) -> Vec<bool>>) -> Surface {
    let default = sel.default_pixel();
    let inverted = default.first().copied().unwrap_or(0.0) > 0.0;
    let zero = vec![0.0; sel.channels().max(1)];
    let content = sel.content_bounds().intersect(&dest);
    // Only the tiles it holds have anything outside `dest` to clear in a selection that selects nothing by default.
    // What is outside `dest` but on the canvas is cleared; past the canvas edge the plane stays what it was (the default
    // pixel), so an inverted selection is not left patchy there for a later Transform Selection to warp in.
    let held: Vec<Rect> = sel.tiles().map(|(tc, _)| tc.rect()).collect();
    for t in held {
        let on_canvas = t.intersect(&canvas);
        for piece in outside_of(on_canvas, dest) {
            sel.fill_rect(piece, &zero);
        }
        for piece in outside_of(t, canvas) {
            sel.fill_rect(piece, &default);
        }
    }
    if inverted {
        for piece in outside_of(canvas, dest) {
            sel.fill_rect(piece, &zero);
        }
    }
    // Tiles that are now all default read the same as none.
    sel.prune();
    let Some(shape) = shape else { return sel };
    let bpp = sel.format().bytes_per_pixel();
    let span = if inverted { dest } else { content };
    for tc in span.tiles() {
        // A selection that selects nothing by default has nothing to clear where it holds no tile.
        if !inverted && sel.tile(tc).is_none() {
            continue;
        }
        let tr = tc.rect().intersect(&span);
        let landed = shape(tr);
        if landed.iter().all(|l| *l) {
            continue;
        }
        if landed.iter().all(|l| !*l) {
            sel.fill_rect(tr, &zero);
            continue;
        }
        // A tile the shape's edge crosses: only its pixels outside the shape are cleared (value 0 is all-zero
        // bytes in every pixel format).
        let mut px = sel.to_interleaved(tr);
        for (i, _) in landed.iter().enumerate().filter(|(_, l)| !**l) {
            if let Some(out) = px.get_mut(i * bpp..(i + 1) * bpp) {
                out.fill(0);
            }
        }
        sel.write_interleaved(tr, &px);
    }
    sel
}

/// The followed selection `f` (the plan's moved selection) kept only where the content landed ([`clip_to_landed`]).
/// Cannot fail, so a finished move is never lost to it: a transform that cannot be inverted (it was inverted when the
/// move ran) falls back to the landed box.
fn follow_landed(f: Surface, plan: &Plan) -> Surface {
    match plan.map.as_ref().and_then(Homography::inverse) {
        Some(inv) => {
            let shape = |r: Rect| mapped_area_mask(plan.area, &inv, r);
            clip_to_landed(f, plan.canvas, plan.dest, Some(&shape))
        }
        None => clip_to_landed(f, plan.canvas, plan.dest, None),
    }
}

/// Where the content of `area` lands on `canvas`: moved by `offset`, or (Transform On Drop) the
/// bounds of the area mapped by `map`; either way clipped to the canvas (what lands outside is
/// dropped).
fn landing(map: Option<&Homography>, area: Rect, (dx, dy): (i32, i32), canvas: Rect) -> Result<Rect> {
    match map {
        None => {
            // A plain move may reach past the edge, as a transformed one does: what lands outside
            // the canvas is dropped. Only a move that leaves nothing on the canvas is refused.
            let dest = area.translate(dx, dy).intersect(&canvas);
            if dest.is_empty() {
                return Err(bad(CMD, "the moved selection must land on the canvas"));
            }
            Ok(dest)
        }
        Some(h) => {
            let landed = mapped_bounds(h, area);
            let pixels = u64::from(landed.width()) * u64::from(landed.height());
            if pixels > MAX_PIXELS {
                return Err(bad(CMD, format!("the transformed selection is too large to move ({pixels} pixels, at most {MAX_PIXELS})")));
            }
            let dest = landed.intersect(&canvas);
            if dest.is_empty() {
                return Err(bad(CMD, "the transformed selection must land on the canvas"));
            }
            Ok(dest)
        }
    }
}

/// Width in pixels of the edge band re-synthesised at the new place, for Structure 1..7 and content
/// `min_side` pixels across. Photoshop gives the same result for 3 to 7: the band is about a patch
/// wide whatever the content's size; 2 and 1 widen it (1 so far that the content itself is
/// re-synthesised).
pub(super) fn band_width(structure: u8, min_side: u32) -> usize {
    let side = min_side as f32;
    let w = match structure {
        0 | 1 => (side * 0.3).max(12.0),
        2 => (side * 0.18).max(9.0),
        _ => 6.0,
    };
    (w.round() as usize).min(128)
}

/// The cells of a `w × h` mask whose whole `(2r+1)²` neighbourhood, as far as it lies on the grid,
/// is set (a square erosion in O(w·h) through a summed-area table). The grid's border doesn't erode:
/// a selection reaching the canvas edge keeps its content there.
fn erode(w: usize, h: usize, m: &[bool], r: usize) -> Vec<bool> {
    if r == 0 {
        return m.to_vec();
    }
    let w1 = w + 1;
    let mut sat = vec![0u32; w1 * (h + 1)];
    for y in 0..h {
        let mut row = 0u32;
        for x in 0..w {
            row += u32::from(m.get(y * w + x).copied().unwrap_or(false));
            sat[(y + 1) * w1 + x + 1] = sat[y * w1 + x + 1] + row;
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        for x in 0..w {
            if !m.get(y * w + x).copied().unwrap_or(false) {
                continue;
            }
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
            let set = sat[y1 * w1 + x1] + sat[y0 * w1 + x0] - sat[y0 * w1 + x1] - sat[y1 * w1 + x0];
            out[y * w + x] = set as usize == (x1 - x0) * (y1 - y0);
        }
    }
    out
}

/// Where a fill samples from around `r`: Photoshop's Content-Aware window
/// ([`crate::content_sampling::sampling_window`]), at most [`MAX_MARGIN`] pixels around `r`.
pub(super) fn window(r: Rect, canvas: Rect) -> Rect {
    window_within(r, canvas, MAX_MARGIN)
}

/// [`window`] with at most `margin` pixels around `r`.
fn window_within(r: Rect, canvas: Rect, margin: i32) -> Rect {
    crate::content_sampling::sampling_window(r, canvas).intersect(&r.inflate(margin))
}

/// The pixels a step works on: the targeted surface, or with Sample All Layers the visible
/// composite (encoded in the target's format).
pub(super) fn read(doc: &mut Document, t: Target, p: &Value, rect: Rect) -> Result<Region> {
    let (surf, _) = crate::channel_cmds::target_surface(doc, t.id, p)?;
    if t.all_layers {
        let fmt = surf.format();
        return Ok(composite_region(doc, None, SampleLayers::All, rect, fmt));
    }
    Ok(Region::read(surf, rect))
}

/// Write `out` over `mask` into the target, replacing the pixels (the result already holds what
/// should show there). With the transparency lock, alpha is kept and transparent pixels stay as
/// they are. Returns the written rectangle. Shared with the Remove Tool.
pub(super) fn replace(doc: &mut Document, t: Target, p: &Value, out: &Region, mask: &[bool]) -> Result<Rect> {
    let (surf, lock) = crate::channel_cmds::target_surface(doc, t.id, p)?;
    let fmt = surf.format();
    let a = alpha_index(&fmt);
    let rect = out.rect;
    let mut px = surf.read_region(rect);
    let n = out.ch;
    if px.len() != out.data.len() || mask.len() * n != px.len() {
        return Err(EngineError::Other("internal error: fill buffers disagree in size".into()));
    }
    for ((dst, src), m) in px.chunks_exact_mut(n).zip(out.data.chunks_exact(n)).zip(mask) {
        if !*m {
            continue;
        }
        match a.filter(|_| lock) {
            Some(ai) => {
                if dst.get(ai).is_some_and(|v| *v > 0.0) {
                    for (c, (d, s)) in dst.iter_mut().zip(src).enumerate() {
                        if c != ai {
                            *d = *s;
                        }
                    }
                }
            }
            None => dst.copy_from_slice(src),
        }
    }
    surf.write_region(rect, &px);
    Ok(rect)
}

/// Selection coverage over `rect` as a mask (set wherever it is above zero).
pub(super) fn mask(sel: &Surface, rect: Rect) -> Vec<bool> {
    coverage(sel, rect).into_iter().map(|c| c > 0.0).collect()
}

/// [`mask`] over `rect`, but only inside `area` (the selected area): past it the selection's
/// default pixel says nothing, and for an inverted selection it reads as selected.
fn mask_within(sel: &Surface, rect: Rect, area: Rect) -> Vec<bool> {
    let w = (rect.width() as usize).max(1);
    mask(sel, rect)
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            let (x, y) = (rect.x0 + (i % w) as i32, rect.y0 + (i / w) as i32);
            m && x >= area.x0 && x < area.x1 && y >= area.y0 && y < area.y1
        })
        .collect()
}

/// Fill options: the fill's own colour adaptation (Edit › Content-Aware Fill's default), seeded so
/// the result is reproducible.
pub(super) fn fill_options() -> FillOptions {
    FillOptions { seed: 0x00ca_4e00, ..FillOptions::default() }
}

/// A ring of `w` pixels just outside `m` (within the grid).
fn outer_ring(gw: usize, gh: usize, m: &[bool], w: usize) -> Vec<bool> {
    let inside: Vec<bool> = m.iter().map(|v| !*v).collect();
    erode(gw, gh, &inside, w).iter().zip(m).map(|(keep, sel)| !*keep && !*sel).collect()
}

/// Mean of channel `c` over interleaved samples, or `None` when there is no finite sample.
fn channel_mean(samples: &[f32], ch: usize, c: usize) -> Option<f32> {
    if ch == 0 || c >= ch {
        return None;
    }
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for px in samples.chunks_exact(ch) {
        let v = px.get(c).copied()?;
        if !v.is_finite() {
            return None;
        }
        sum += f64::from(v);
        n = n.saturating_add(1);
    }
    if n == 0 { None } else { Some((sum / n as f64) as f32) }
}

/// Gain and bias for Content-Aware Move's kept middle. Colour channels copy as they are, except
/// when `color` is above 5 and the surroundings differ by a brightness change: then each channel
/// gets gain 1 and a share of that mean difference, the whole of it at Color 10. A hue change
/// (the channels disagree) stays a plain copy at every Color. Alpha is always copied.
///
/// The means are the ring just outside the selection. On the measured moves that ring has the
/// same mean as the content, so the middle moves by about the
/// difference between the new surroundings and the content.
fn cam_core_fit(ch: usize, from: &[f32], to: &[f32], color: u8, alpha: Option<usize>) -> Vec<(f32, f32)> {
    let identity = vec![(1.0f32, 0.0f32); ch];
    if ch == 0 || color <= 5 {
        return identity;
    }
    let mut diffs = Vec::new();
    for c in 0..ch {
        if Some(c) == alpha {
            continue;
        }
        let (Some(from_mean), Some(to_mean)) = (channel_mean(from, ch, c), channel_mean(to, ch, c)) else {
            return identity;
        };
        let d = to_mean - from_mean;
        if !d.is_finite() {
            return identity;
        }
        diffs.push((c, d));
    }
    if diffs.is_empty() {
        return identity;
    }
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for &(_, d) in &diffs {
        lo = lo.min(d);
        hi = hi.max(d);
    }
    // Within about 8 levels the channels agree: a brightness change. Further apart is a hue
    // change, and the middle stays. Grey (one colour channel) always agrees with itself.
    if hi - lo > 8.0 / 255.0 {
        return identity;
    }
    let weight = f32::from(color.saturating_sub(5).min(5)) / 5.0;
    let mut gb = identity;
    for (c, d) in diffs {
        if let Some(slot) = gb.get_mut(c) {
            *slot = (1.0, weight * d);
        }
    }
    gb
}

/// Content landing at `dst_area`: the pixels of the window around it, with `selected` (the
/// selection's shape there) to be replaced by the content found `shift` away (`content` = that
/// window, so `content` pixel = window pixel + `shift`). The content's middle is copied and
/// fitted by [`cam_core_fit`]; a `band_width(structure)` band inside the selection's edge is
/// re-synthesised from the surroundings and that middle, never sampling `avoid`. Writes the
/// result into the target and returns the rectangle it changed.
#[allow(clippy::too_many_arguments)]
fn land_at(
    doc: &mut Document,
    t: Target,
    p: &Value,
    win: Rect,
    selected: &[bool],
    content: &Region,
    avoid: &[bool],
    structure: u8,
    color: u8,
    stage: (f32, f32),
    ctx: &crate::jobs::JobCtx,
    label: &str,
) -> Result<Rect> {
    let (w, h) = (win.width() as usize, win.height() as usize);
    let here = read(doc, t, p, win)?;
    let n = here.ch;
    let (sx0, sy0, sx1, sy1) = selected.iter().enumerate().filter(|(_, s)| **s).fold((w, h, 0, 0), |b, (i, _)| {
        let (x, y) = (i % w, i / w);
        (b.0.min(x), b.1.min(y), b.2.max(x + 1), b.3.max(y + 1))
    });
    let side = (sx1.saturating_sub(sx0)).min(sy1.saturating_sub(sy0)) as u32;
    let core = erode(w, h, selected, band_width(structure, side));
    ctx.check()?;
    // Colour: the content's surroundings (where it came from) against the new ones, both just
    // outside the selection's shape.
    let ring = outer_ring(w, h, selected, 6);
    let pick = |r: &Region| -> Vec<f32> { ring.iter().enumerate().filter(|(_, k)| **k).flat_map(|(i, _)| r.data[i * n..(i + 1) * n].to_vec()).collect() };
    let fmt = crate::channel_cmds::target_surface(doc, t.id, p)?.0.format();
    let alpha = alpha_index(&fmt);
    let from = pick(content);
    let to = pick(&here);
    let gb = cam_core_fit(n, &from, &to, color, alpha);
    let mut buf = here;
    for (i, _) in core.iter().enumerate().filter(|(_, c)| **c) {
        for (c, &(g, b)) in gb.iter().enumerate() {
            let v = content.data[i * n + c];
            // Colour channels are fitted; alpha is copied.
            buf.data[i * n + c] = if Some(c) == alpha { v } else { g * v + b };
        }
    }
    clamp_samples(&fmt, &mut buf.data);
    // Structure: the band between the kept core and the selection's edge comes from the
    // surroundings and the kept core, never from what `avoid` marks.
    let band: Vec<bool> = selected.iter().zip(&core).map(|(m, c)| *m && !*c).collect();
    if band.iter().any(|b| *b) {
        let allowed: Vec<bool> = avoid.iter().map(|o| !*o).collect();
        let opts = FillOptions { color_adaptation: if color == 0 { color_level("default") } else { color_amount(color) }, ..fill_options() };
        buf.data = ctx.stage(stage.0, stage.1, label, |ctl| fill_with(w, h, n, &buf.data, &band, &allowed, &opts, ctl)).map_err(|_| EngineError::Cancelled)?;
    }
    replace(doc, t, p, &buf, selected)
}

/// The new target surface, the rectangle it changed and (Transform On Drop) the transformed
/// selection: the content pasted at the offset, then (`move`) its old place filled. Works on `doc`,
/// a copy of the document.
fn run_move(doc: &mut Document, sel: &Surface, plan: &Plan, p: &Value, ctx: &crate::jobs::JobCtx, label: &str) -> Result<(Surface, Rect, Option<Surface>)> {
    let (dx, dy) = plan.offset;
    let opts = fill_options();
    let split = if plan.mode == Mode::Move { 0.4 } else { 1.0 };
    let cancelled = |_| EngineError::Cancelled;
    let inv = match &plan.map {
        Some(h) => Some(h.inverse().ok_or_else(|| bad(CMD, "the transform collapses the selection"))?),
        None => None,
    };
    // The selection's coverage over the area, which the transformed shape is sampled from.
    let cov = if inv.is_some() { coverage(sel, plan.area) } else { Vec::new() };

    // 1. The content at its new place: the content with its original surroundings laid over the
    // window there; never sampling the content's old place.
    let win = window_within(plan.dest, plan.canvas, plan.margin);
    let (content, moved) = match &inv {
        None => {
            let mut content = read(doc, plan.target, p, win.translate(-dx, -dy))?;
            content.rect = win;
            (content, mask_within(sel, win.translate(-dx, -dy), plan.area))
        }
        Some(inv) => {
            // Only the content and a ring around it (the colour fit's reference) matter: read
            // the source behind that, a few pixels past the area, and resample it.
            let src = mapped_bounds(inv, plan.dest.inflate(8)).intersect(&plan.area.inflate(plan.margin)).intersect(&plan.canvas);
            let src = if src.is_empty() { plan.area } else { src };
            (resample(&read(doc, plan.target, p, src)?, inv, win), landed_mask(&cov, plan.area, inv, win))
        }
    };
    let old_place = mask(sel, win);
    let mut damage = land_at(doc, plan.target, p, win, &moved, &content, &old_place, plan.structure, plan.color, (0.0, split), ctx, label)?;

    // 2. Move: fill the place the content left (where the content didn't land on it).
    if plan.mode == Mode::Move {
        ctx.check()?;
        let win = window_within(plan.area, plan.canvas, plan.margin);
        let (w, h) = (win.width() as usize, win.height() as usize);
        let img = read(doc, plan.target, p, win)?;
        let landed = match &inv {
            None => mask_within(sel, win.translate(-dx, -dy), plan.area),
            Some(inv) => landed_mask(&cov, plan.area, inv, win),
        };
        let hole: Vec<bool> = mask(sel, win).iter().zip(&landed).map(|(s, l)| *s && !*l).collect();
        if hole.iter().any(|h| *h) {
            let allowed: Vec<bool> = landed.iter().map(|l| !*l).collect();
            let data = ctx.stage(split, 1.0, label, |ctl| fill_with(w, h, img.ch, &img.data, &hole, &allowed, &opts, ctl)).map_err(cancelled)?;
            damage = damage.union(&replace(doc, plan.target, p, &Region { rect: win, ch: img.ch, data }, &hole)?);
        }
    }
    let surf = crate::channel_cmds::target_surface(doc, plan.target.id, p)?.0.clone();
    // The selection follows the transformed content, as Select › Transform Selection moves it.
    let moved_sel = match &plan.map {
        Some(h) => Some(crate::transform_cmds::warp_gray(sel, h, Interp::Bilinear)?),
        None => None,
    };
    Ok((surf, damage, moved_sel))
}

pub(super) fn content_aware_move(s: &mut Session, p: &Value) -> Result<Value> {
    let plan = plan_unchecked(s, p, MAX_MARGIN)?;
    let label = if plan.mode == Mode::Move { "Content-Aware Move" } else { "Content-Aware Extend" };
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let doc = d.doc.clone();
    let p = p.clone();
    crate::jobs::run(
        s,
        label,
        true,
        {
            let p = p.clone();
            move |ctx| {
                ctx.progress(0.0, label);
                let sel = doc.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to move first"))?;
                // The landing scan runs here, off the UI thread (`plan_unchecked` leaves it out).
                check_lands(sel, &plan)?;
                let mut work = (*doc).clone();
                run_move(&mut work, sel, &plan, &p, ctx, label)
            }
        },
        move |s, (surf, damage, moved_sel)| {
            let (dx, dy) = plan.offset;
            // The History step is named as the reference names it, in Move and Extend mode alike;
            // `label` stays the job's own progress text.
            s.edit("Content-Aware Move Selection", |doc, _| {
                *crate::channel_cmds::target_surface(doc, plan.target.id, &p)?.0 = surf;
                // The selection follows the content, ready for another drag.
                let followed = if let Some(moved) = moved_sel {
                    Some(moved).filter(selects_something)
                } else {
                    doc.selection.as_ref().map(|sel| crate::layer_multi_cmds::shift_surface(sel, dx, dy))
                };
                // The selection is only where the content landed: what was dragged past the canvas edge is
                // dropped, and so is what no content reached (an inverted selection's default pixel selects
                // the strip the move vacates, which holds nothing of the moved content). Plain or
                // transformed; nothing left means no selection.
                doc.selection = followed.map(|f| follow_landed(f, &plan)).filter(selects_something);
                Ok(())
            })?;
            s.hint_damage(damage);
            let mode = if plan.mode == Mode::Move { "move" } else { "extend" };
            let mut out = json!({ "damage": damage_json(damage), "offset": [dx, dy], "mode": mode });
            if plan.map.is_some() {
                out["transformed"] = json!(true);
            }
            Ok(out)
        },
    )
}

/// Largest area (the selection's bounding box, or where it lands if that is larger, in pixels) a
/// preview solves at full resolution. A larger one is solved on a copy scaled down to about this
/// size ([`ContentAwarePreview::is_coarse`]).
const PREVIEW_MAX_PIXELS: u64 = 256 * 256;
/// Sampling margin of a preview: a fraction of the command's, so a preview is a small solve.
const PREVIEW_MARGIN: i32 = 48;

/// A live preview of `paint.contentAwareMove` that can run on any thread: the document as of
/// [`preview`], with the move's params. Cheaper than the command: a small sampling margin, and a
/// selection larger than [`PREVIEW_MAX_PIXELS`] is solved scaled down and enlarged back (coarse).
/// The result is close to, not the same as, what the command makes; [`Self::refine`] gives the
/// command's own result for a coarse one.
pub struct ContentAwarePreview {
    colors: Option<crate::color_channels::ColorChannels>,
    doc: std::sync::Arc<Document>,
    plan: Plan,
    params: Value,
    /// Below 1: the scale the move is solved at before it is enlarged back.
    scale: f64,
    /// The landing scan has already passed for this document and plan (a refinement of a checked preview).
    checked: bool,
}

impl ContentAwarePreview {
    /// The active document with the move applied (nothing is recorded, the session is not
    /// touched) and the rectangle it changed. Fails as the command does when no selected pixel of the
    /// moved selection lands on the canvas: that check runs here, on the worker, not in [`preview`].
    /// Stops with `Cancelled` once `ctx` is cancelled.
    pub fn run(&self, ctx: &crate::jobs::JobCtx) -> Result<(Document, Rect)> {
        let sel = self.doc.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to move first"))?;
        // The scan for a selected pixel on the canvas runs here, off the UI thread (`preview` leaves it out);
        // the full-resolution refinement of a coarse preview that passed it skips the repeat.
        if !self.checked {
            check_lands(sel, &self.plan)?;
        }
        let mut work = (*self.doc).clone();
        let damage = if self.is_coarse() {
            run_scaled(&mut work, sel, &self.plan, &self.params, self.scale, ctx)?
        } else {
            run_move(&mut work, sel, &self.plan, &self.params, ctx, "Content-Aware Move preview")?.1
        };
        if let (Some(colors), Some(id)) = (self.colors, self.plan.target.id) {
            crate::channel_cmds::restrict_to_color(&self.doc, &mut work, id, colors)?;
        }
        Ok((work, damage))
    }

    /// Whether the preview is solved on a scaled-down copy (a selection larger than a preview
    /// solves at full resolution): fast, but softer than the result.
    pub fn is_coarse(&self) -> bool {
        self.scale < 1.0
    }

    /// For a coarse preview, the full-resolution one: exactly what `paint.contentAwareMove` makes
    /// (the command's sampling margin), and as slow. `None` when this preview already is at full
    /// resolution.
    pub fn refine(&self) -> Option<ContentAwarePreview> {
        self.is_coarse().then(|| ContentAwarePreview {
            colors: self.colors,
            doc: self.doc.clone(),
            plan: Plan { margin: MAX_MARGIN, ..self.plan },
            params: self.params.clone(),
            scale: 1.0,
            checked: true,
        })
    }
}

/// Prepare the preview of `paint.contentAwareMove` with params `p` on the active document. Errors
/// as the command does (bad params, nothing to move, a selection larger than the command takes); the
/// landing check (a selected pixel on the canvas, which can scan the whole selection) runs in the job, as
/// the command's does ([`ContentAwarePreview::run`]), off the UI thread.
pub fn preview(s: &Session, p: &Value) -> Result<ContentAwarePreview> {
    preview_with_pixel_budget(s, p, PREVIEW_MAX_PIXELS)
}

/// Prepare a preview with a bound on the number of pixels solved at full resolution.
pub(crate) fn preview_with_pixel_budget(s: &Session, p: &Value, max_pixels: u64) -> Result<ContentAwarePreview> {
    let captured = crate::channel_cmds::inject_target(s, CMD, p.clone());
    let p = &captured;
    let plan = plan_unchecked(s, p, PREVIEW_MARGIN)?;
    let px = |r: Rect| u64::from(r.width()) * u64::from(r.height());
    let pixels = px(plan.area).max(px(plan.dest));
    let max_pixels = max_pixels.max(1);
    let scale = if pixels > max_pixels { (max_pixels as f64 / pixels as f64).sqrt() } else { 1.0 };
    let d = s.active().ok_or(EngineError::NoDocument)?;
    Ok(ContentAwarePreview { colors: crate::color_channels::target(s, p)?, doc: d.doc.clone(), plan, params: p.clone(), scale, checked: false })
}

/// The surface's tiles over `r` (shared, not copied) on a surface of their own: what a resize of
/// that part reads.
fn crop(surf: &Surface, r: Rect) -> Surface {
    let mut all = surf.clone();
    let mut out = Surface::with_default(surf.format(), &surf.default_pixel());
    out.put_tiles(all.take_tiles(r));
    out
}

/// A translation by `(dx, dy)`.
fn shift(dx: f64, dy: f64) -> Homography {
    Homography([1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0])
}

/// [`run_move`] solved `scale` times smaller (`scale` < 1) and enlarged back: the area around the
/// selection and where it lands is scaled down (area average), moved there with a preview's
/// sampling margin, and the result enlarged (bilinear) over the selection's shape where it lands
/// and, for a move, where it left. The landed content is sampled where the scaled solve put it, so
/// rounding the scaled offset doesn't shift it. Writes into `doc` (a copy) and returns the
/// rectangle it changed.
fn run_scaled(doc: &mut Document, sel: &Surface, plan: &Plan, p: &Value, scale: f64, ctx: &crate::jobs::JobCtx) -> Result<Rect> {
    use photocraft_algo::resample::{Resample, resize_surface_in_canvas, scaled_rect};
    let f = scale;
    if !(f > 0.0 && f < 1.0) {
        return Err(EngineError::Other("internal error: a coarse preview needs a scale below 1".into()));
    }
    let (dx, dy) = plan.offset;
    let full_map = plan.map.unwrap_or_else(|| shift(f64::from(dx), f64::from(dy)));
    let full_inv = full_map.inverse().ok_or_else(|| bad(CMD, "the transform collapses the selection"))?;
    // What the scaled solve reads: both windows, with two scaled pixels to spare for the filter.
    let reach = (f64::from(PREVIEW_MARGIN + 2) / f).ceil().min(1e6) as i32;
    let reach_rect = plan.area.union(&plan.dest).inflate(reach).intersect(&plan.canvas);
    ctx.check()?;

    // 1. The pixels and the selection scaled down, on a document of their own (one layer).
    let fmt = crate::channel_cmds::target_surface(doc, plan.target.id, p)?.0.format();
    let src = if plan.target.all_layers {
        let region = read(doc, plan.target, p, reach_rect)?;
        let mut s = Surface::new(fmt);
        s.write_region(reach_rect, &region.data);
        s
    } else {
        crop(crate::channel_cmds::target_surface(doc, plan.target.id, p)?.0, reach_rect)
    };
    let small = resize_surface_in_canvas(&src, f, f, Resample::Bilinear, plan.canvas);
    // The selection is scaled in 32-bit float: in 8 bits a faint, sparse one (scattered 1/255
    // pixels) averages to 0 and the scaled solve would find nothing selected.
    let sel_f32 = photocraft_color::PixelFormat { sample: photocraft_color::SampleType::F32, ..sel.format() };
    let small_sel = resize_surface_in_canvas(&crop(sel, reach_rect).convert(sel_f32), f, f, Resample::Bilinear, plan.canvas);
    ctx.check()?;
    let canvas = scaled_rect(plan.canvas, f, f);
    let size = photocraft_geom::Size { width: canvas.width(), height: canvas.height() };
    let mut mini = Document::new("Content-Aware Move preview", size, doc.mode, doc.depth);
    let layer = photocraft_doc::Layer::new("preview", LayerContent::Raster(small));
    let id = layer.id;
    mini.layers.push(layer);

    // 2. The move, scaled.
    let area = selection_area(&small_sel, canvas);
    if area.is_empty() {
        return Err(bad(CMD, "the selection is empty"));
    }
    let mut offset = ((f64::from(dx) * f).round() as i32, (f64::from(dy) * f).round() as i32);
    if plan.map.is_none() {
        // Rounding may push a patch that barely reaches the canvas off it: keep one pixel on it.
        let moved = area.translate(offset.0, offset.1);
        offset.0 += (canvas.x0 + 1 - moved.x1).max(0) - (moved.x0 - (canvas.x1 - 1)).max(0);
        offset.1 += (canvas.y0 + 1 - moved.y1).max(0) - (moved.y0 - (canvas.y1 - 1)).max(0);
    }
    let map = match plan.map {
        Some(_) => placement(p, area, offset)?,
        None => None,
    };
    let dest = landing(map.as_ref(), area, offset, canvas)?;
    let small_plan = Plan { target: Target { id: Some(id), all_layers: false }, canvas, area, offset, map, dest, margin: PREVIEW_MARGIN, ..*plan };
    // The small document's layer is the target: no channel or mask targeting there.
    let mut small_p = p.clone();
    if let Some(o) = small_p.as_object_mut() {
        o.remove("target");
    }
    let (solved, _, _) = run_move(&mut mini, &small_sel, &small_plan, &small_p, ctx, "Content-Aware Move preview")?;
    ctx.check()?;

    // 3. Enlarged back over the selection's shape: where it lands (through the scaled placement)
    // and, for a move, where it left (in place).
    let solved = Region::read(&solved, scaled_rect(reach_rect, f, f).inflate(1).intersect(&canvas));
    let to_small = Homography([f, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 1.0]);
    let small_map = map.unwrap_or_else(|| shift(f64::from(offset.0), f64::from(offset.1)));
    let cov = if plan.map.is_some() { coverage(sel, plan.area) } else { Vec::new() };
    let landed_in = |r: Rect| -> Vec<bool> {
        match &plan.map {
            None => mask_within(sel, r.translate(-dx, -dy), plan.area),
            Some(_) => landed_mask(&cov, plan.area, &full_inv, r),
        }
    };
    let landed = landed_in(plan.dest);
    let content = resample(&solved, &small_map.mul(&to_small).mul(&full_inv), plan.dest);
    let mut damage = replace(doc, plan.target, p, &content, &landed)?;
    if plan.mode == Mode::Move {
        ctx.check()?;
        let hole: Vec<bool> = mask(sel, plan.area).iter().zip(landed_in(plan.area)).map(|(s, l)| *s && !l).collect();
        if hole.iter().any(|h| *h) {
            damage = damage.union(&replace(doc, plan.target, p, &resample(&solved, &to_small, plan.area), &hole)?);
        }
    }
    Ok(damage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::JobCtx;

    fn textured(w: u32, h: u32) -> Session {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": w, "height": h})).unwrap();
        s.edit("setup", |doc, active| {
            let b = doc.bounds();
            let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            let fmt = surf.format();
            let mut data = Vec::new();
            for y in b.y0..b.y1 {
                for x in b.x0..b.x1 {
                    let v = ((x * 7 + y * 13) % 17) as f32 / 17.0;
                    data.extend(photocraft_raster::from_rgba(&fmt, [v, 1.0 - v, 0.5, 1.0]));
                }
            }
            surf.write_region(b, &data);
            Ok(())
        })
        .unwrap();
        s
    }

    #[test]
    fn clipping_leaves_the_plane_past_the_canvas_edge_as_it_was() {
        let canvas = Rect::new(0, 0, 300, 100);
        let mut sel = Surface::with_default(photocraft_color::PixelFormat::GRAY8, &[1.0]);
        // Unselected patches left by an earlier move: one wholly past the canvas edge, one across it.
        sel.fill_rect(Rect::new(520, 0, 600, 50), &[0.0]);
        sel.fill_rect(Rect::new(280, 0, 330, 50), &[0.0]);
        let out = clip_to_landed(sel, canvas, Rect::new(20, 0, 300, 100), None);
        assert!(out.sample_channel(550, 10, 0) > 0.0 && out.sample_channel(310, 10, 0) > 0.0, "past the edge the plane is the default again");
        assert_eq!(out.sample_channel(10, 10, 0), 0.0, "the vacated strip is cleared");
        assert!(out.tiles().all(|(tc, _)| !tc.rect().intersect(&canvas).is_empty()), "no tile is held wholly past the canvas");
    }

    #[test]
    fn clipping_an_inverted_selection_stores_only_the_vacated_tiles() {
        let canvas = Rect::new(0, 0, 8192, 8192);
        let sel = Surface::with_default(photocraft_color::PixelFormat::GRAY8, &[1.0]);
        // The canvas moved 20 px right: its first 20 columns are vacated.
        let out = clip_to_landed(sel, canvas, Rect::new(20, 0, 8192, 8192), None);
        let all = canvas.tiles().count();
        assert!(out.tile_count() * 8 < all, "{} of {all} tiles stored", out.tile_count());
        assert!(out.default_pixel()[0] > 0.0, "the selection stays inverted");
        assert_eq!(out.sample_channel(10, 100, 0), 0.0, "vacated");
        assert!(out.sample_channel(100, 100, 0) > 0.0, "landed");
    }

    #[test]
    fn a_preview_within_the_full_resolution_budget_is_the_plain_solve_bit_for_bit() {
        // The solves are short on a small canvas and selection; the budget edge is checked on a
        // canvas that holds a 256 × 256 selection and its move.
        let mut s = textured(110, 90);
        s.execute("select.rect", json!({"x": 10, "y": 10, "width": 24, "height": 20})).unwrap();
        for p in [json!({"offset": [60, 50]}), json!({"offset": [60, 50], "rotate": 30, "mode": "extend"})] {
            let job = preview(&s, &p).unwrap();
            assert!(!job.is_coarse());
            let (got, damage) = job.run(&JobCtx::new()).unwrap();
            // What the preview has always computed: the move at full resolution, with the
            // preview's margin.
            let plan = plan_unchecked(&s, &p, PREVIEW_MARGIN).unwrap();
            check_lands(s.active().unwrap().doc.selection.as_ref().unwrap(), &plan).unwrap();
            let d = s.active().unwrap();
            let mut want = (*d.doc).clone();
            let (_, want_damage, _) = run_move(&mut want, d.doc.selection.as_ref().unwrap(), &plan, &p, &JobCtx::new(), "test").unwrap();
            let b = want.bounds();
            assert_eq!(damage, want_damage);
            assert!(got.layers[0].surface().unwrap().read_region(b) == want.layers[0].surface().unwrap().read_region(b), "{p}");
        }
        // 256 × 256 is the largest selection solved at full resolution.
        let mut s = textured(300, 300);
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 256, "height": 256})).unwrap();
        assert!(!preview(&s, &json!({"offset": [20, 20]})).unwrap().is_coarse());
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 257, "height": 256})).unwrap();
        assert!(preview(&s, &json!({"offset": [20, 20]})).unwrap().is_coarse());
    }

    #[test]
    fn a_coarse_preview_keeps_a_faint_sparse_selection() {
        // An 8-bit selection of scattered 1/255 pixels: scaled down in 8 bits it averaged to 0
        // everywhere, so the coarse preview failed with "the selection is empty" while the
        // command itself moves it.
        // Just over four times the preview budget still averages each isolated 1/255
        // sample below half an 8-bit level, reproducing the loss without a 0.77 MP solve.
        let mut s = textured(600, 600);
        s.edit("faint selection", |doc, _| {
            let mut sel = Surface::new(photocraft_color::PixelFormat::GRAY8);
            let r = Rect::new(20, 20, 536, 536);
            // Two clusters at opposite corners: the bounds are what scale the preview, and the few
            // selected pixels keep the solve short.
            let near = |v: i32| v < r.x0 + 40 || v >= r.x1 - 40;
            let data: Vec<f32> = (r.y0..r.y1)
                .flat_map(|y| {
                    (r.x0..r.x1).map(move |x| if x % 4 == 0 && y % 4 == 0 && near(x) && near(y) && (x < 300) == (y < 300) { 1.0 / 255.0 } else { 0.0 })
                })
                .collect();
            sel.write_region(r, &data);
            doc.selection = Some(sel);
            Ok(())
        })
        .unwrap();
        let p = json!({"offset": [40, 40]});
        let job = preview(&s, &p).unwrap();
        assert!(job.is_coarse());
        assert!(job.scale < 0.51, "the sparse mask must actually be averaged down");
        let (got, damage) = job.run(&JobCtx::new()).unwrap();
        assert!(!damage.is_empty());
        let b = got.bounds();
        let before = s.active().unwrap().doc.layers[0].surface().unwrap().read_region(b);
        assert!(got.layers[0].surface().unwrap().read_region(b) != before, "the preview moves something");
        // That the command takes this selection too is shown by `preview` above: it runs the
        // command's own `plan`, which rejects an empty selection, at full resolution. The
        // command's full-resolution solve is left out: nothing here checked its result.
    }
}

#[cfg(test)]
#[path = "content_aware_move_color_tests.rs"]
mod color_tests;
