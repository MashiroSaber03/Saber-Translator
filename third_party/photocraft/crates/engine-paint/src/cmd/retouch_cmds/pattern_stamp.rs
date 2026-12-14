//! Pattern Stamp: paint with the current pattern through a brush stroke.
//!
//! Aligned strokes lock the tile origin in document space. Unaligned strokes derive a new origin
//! from the tile size and the first point of each stroke. Impressionist paints each dab in one
//! flat colour: the pattern pixel, as the stroke places it, one pixel up and left of the dab's
//! centre, as the reference does (#12884). It has no randomness, so a replay is identical.
//!
//! `"mode": "behind"` is the painting-only Behind mode, as the Brush's: the pattern goes beneath
//! the layer's pixels, so it shows only where the layer is transparent (#12879). Behind with
//! Impressionist was not measured: those strokes lay their dabs over the pixels in Normal, as
//! they did before Behind existed.

use photocraft_color::{BlendMode, ColorMode, PixelFormat};
use photocraft_compose::pattern::{Placement, Tile, render};
use photocraft_doc::{LayerId, Pattern};
use photocraft_geom::Rect;
use photocraft_paint::retouch::{Footprint, Region, alpha_index, apply_coverage, apply_dab_stroke, over_native};
use photocraft_paint::{Stroke, StrokePoint};
use photocraft_raster::{Surface, from_rgba_into, to_rgba};
use serde_json::{Value, json};

use super::{bad, blend_param, damage_json, flag, has_pixel_layer, parse_brush, reject_huge_stroke};
use crate::{EngineError, Result, Session};

/// The reference's alert for a Pattern Stamp stroke in an Indexed Color document (#12887).
pub const INDEXED_REFUSAL: &str = "Could not fill because the pattern and image have different color modes.";

/// The reference refuses a pattern whose source is not an Indexed image in an Indexed Color
/// document (#12887): an RGB one, and Grayscale, CMYK and Lab ones. A pattern Edit › Define
/// Pattern took from an Indexed document keeps painting there (#13071) only when it carries the
/// document's own colour table: one defined in another Indexed document, with a different table,
/// is refused too (#16726), as the reference refuses it. An Indexed-source pattern saved before
/// the table was recorded has none to compare and paints as before. A pattern whose source mode
/// was never recorded (the library's built-ins, a `.pat` or PSD block) counts as not Indexed, so
/// those keep being refused. Bitmap, Duotone and Multichannel documents weren't measured and
/// paint as before.
fn mode_refusal(s: &Session, pat: &Pattern) -> Result<()> {
    let Some(doc) = s.active().map(|st| &st.doc).filter(|d| d.mode == ColorMode::Indexed) else { return Ok(()) };
    let foreign_table = match (&pat.source_table, &doc.color_table) {
        (Some(source), Some(own)) => source.colors != own.colors,
        (Some(_), None) => true,
        (None, _) => false,
    };
    if pat.source_mode != Some(ColorMode::Indexed) || foreign_table { Err(EngineError::Other(INDEXED_REFUSAL.into())) } else { Ok(()) }
}

/// [`mode_refusal`] for a press with the stroke's `p`, so the canvas can alert before the stroke
/// starts: `None` when the pattern paints, or when `p` names no pattern (the stroke reports that).
pub fn press_refusal(s: &Session, p: &Value) -> Option<String> {
    // Outside Indexed Color nothing is refused, so the pattern is not resolved twice.
    if s.active().is_none_or(|st| st.doc.mode != ColorMode::Indexed) {
        return None;
    }
    let pat = crate::pattern_cmds::resolve_param(s, "paint.patternStamp", p).ok()?;
    mode_refusal(s, &pat).err().map(|_| INDEXED_REFUSAL.into())
}

pub(super) fn enabled(s: &Session) -> std::result::Result<(), String> {
    has_pixel_layer(s)?;
    if crate::pattern_cmds::resolve_id(s, "").is_none() { Err("no pattern selected".into()) } else { Ok(()) }
}

/// A parsed `paint.patternStamp`: shared by the command and its live preview, so both paint the
/// same stroke (seeded the same way) with the same tile and placement.
pub(super) struct Setup {
    pub(super) stroke: Stroke,
    pub(super) id: Option<LayerId>,
    pub(super) mode: BlendMode,
    /// Behind: paint beneath the layer's pixels (`mode` is then Normal). Aligned strokes only:
    /// Impressionist dabs are laid in `mode`.
    pub(super) behind: bool,
    aligned: bool,
    pub(super) impressionist: bool,
    pat: Pattern,
    pub(super) tile: std::sync::Arc<Tile>,
    phase: (f32, f32),
    scale: f32,
    angle: f32,
}

impl Setup {
    pub(super) fn parse(s: &Session, p: &Value) -> Result<Self> {
        const CMD: &str = "paint.patternStamp";
        let (mut stroke, id) = parse_brush(s, p, CMD)?;
        // Behind is a painting mode, not a blend mode: the pattern itself is laid in Normal.
        let behind = p.get("mode").and_then(Value::as_str).is_some_and(|m| m.eq_ignore_ascii_case("behind"));
        let mode = if behind { BlendMode::Normal } else { blend_param(p, CMD)? };
        let aligned = flag(p, "aligned", true);
        let impressionist = flag(p, "impressionist", false);
        let pat = crate::pattern_cmds::resolve_param(s, CMD, p)?;
        mode_refusal(s, &pat)?;
        if pat.is_empty() {
            return Err(bad(CMD, "the pattern is empty"));
        }
        let scale = stamp_scale(p, CMD)?;
        let angle = stamp_angle(p, CMD)?;
        let Some(first) = stroke.points.first() else {
            return Err(bad(CMD, "`points` is empty"));
        };
        let phase = stamp_phase(p, CMD, aligned, first, (pat.width, pat.height))?;
        let tile = std::sync::Arc::new(Tile::new(&pat).ok_or_else(|| bad(CMD, "the pattern is empty or too large to paint"))?);
        reject_huge_stroke(CMD, &stroke)?;
        let seed = p.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
            let bytes = p.get("points").map(std::string::ToString::to_string).unwrap_or_default();
            photocraft_paint::rng::seed_from_bytes(bytes.as_bytes())
        });
        stroke.brush.seed = seed;
        Ok(Self { stroke, id, mode, behind, aligned, impressionist, pat, tile, phase, scale, angle })
    }

    /// Where the pattern sits (aligned strokes; Impressionist jitters it per dab).
    pub(super) fn placement(&self) -> Placement {
        placement(self.phase, self.scale, self.angle)
    }

    /// One Impressionist dab's edit of a working copy in `fmt`.
    fn impressionist_effect(&self, fmt: PixelFormat) -> super::DabEffect {
        let (tile, place, mode) = (self.tile.clone(), self.placement(), self.mode);
        Box::new(move |work, fp| stamp_dab(work, &fmt, &tile, fp, &place, mode))
    }
}

/// `src` beneath `dst` at coverage `k`, in native channels with alpha at `a`: the Brush's Behind.
/// Opaque pixels are unchanged; partly transparent ones keep their colour's share.
fn under_native(a: usize, dst: &mut [f32], src: &[f32], k: f32) {
    let (Some(&da), Some(&sa)) = (dst.get(a), src.get(a)) else { return };
    if da >= 1.0 {
        return;
    }
    let under = sa * k * (1.0 - da);
    let alpha = da + under;
    if alpha <= 0.0 {
        return;
    }
    for (d, s) in dst.iter_mut().zip(src).take(a) {
        *d = (*d * da + *s * under) / alpha;
    }
    if let Some(d) = dst.get_mut(a) {
        *d = alpha;
    }
}

/// [`apply_coverage`], or with `behind` the same weights (`cov × opacity × selection`) laid
/// beneath the pixels of `target`: shared by the commit and the live preview. Behind paints
/// nothing where there is no transparency to paint into: a target without alpha (the Background,
/// a mask, a channel) or with transparency locked.
#[allow(clippy::too_many_arguments)]
pub(super) fn lay_coverage(
    target: &mut Surface,
    rect: Rect,
    cov: &[f32],
    opacity: f32,
    sel: Option<&Surface>,
    lock: bool,
    paint: &Region,
    mode: BlendMode,
    behind: bool,
) -> Rect {
    if !behind {
        return apply_coverage(target, rect, cov, opacity, sel, lock, paint, mode);
    }
    let fmt = target.format();
    let (Some(a), false, false) = (alpha_index(&fmt), lock, rect.is_empty()) else { return Rect::EMPTY };
    let n = fmt.channels();
    let w = rect.width() as usize;
    let mut region = target.read_region(rect);
    // The selection row under the current coverage row.
    let mut sel_row = vec![1.0f32; if sel.is_some() { w } else { 0 }];
    for (row, (pixels, cov)) in region.chunks_exact_mut(w.saturating_mul(n)).zip(cov.chunks_exact(w)).enumerate() {
        let y = rect.y0.saturating_add(row as i32);
        if let Some(s) = sel {
            s.sample_row_strided(y, rect.x0, 1, 0, &mut sel_row);
        }
        for (col, (px, c)) in pixels.chunks_exact_mut(n).zip(cov).enumerate() {
            let k = (c * opacity * sel_row.get(col).copied().unwrap_or(1.0)).min(1.0);
            if k > 0.0 {
                under_native(a, px, paint.px(rect.x0.saturating_add(col as i32), y), k);
            }
        }
    }
    target.write_region(rect, &region);
    rect
}

pub(super) fn run(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "paint.patternStamp";
    let st = Setup::parse(s, p)?;
    let dmg = s.edit("Pattern Stamp", |doc, _| {
        crate::pattern_cmds::ensure_in_doc(doc, &st.pat);
        let pre = doc.clone();
        let (surf, lock) = crate::channel_cmds::target_surface(doc, st.id, p)?;
        let sel = pre.selection.as_ref();
        if st.impressionist {
            // Halo is the dab footprint only: Impressionist jitters phase, it does not blur.
            let effect = st.impressionist_effect(surf.format());
            apply_dab_stroke(surf, &st.stroke, sel, lock, 0, effect).map_err(|e| bad(CMD, e.to_string()))
        } else {
            paint_aligned(surf, &st, sel, lock, CMD)
        }
    })?;
    s.hint_damage(dmg);
    Ok(json!({
        "damage": damage_json(dmg),
        "phase": [st.phase.0, st.phase.1],
        "aligned": st.aligned,
        "pattern": st.pat.id,
    }))
}

/// A Pattern Stamp stroke with Impressionist on, shown while it is drawn: the same jittered dabs,
/// laid one by one as the commit lays them (`apply_dab_stroke`), so the preview at the last point
/// is the committed result. Aligned strokes are live through [`super::LiveRetouch`].
pub fn live_impressionist(s: &Session, p: &Value) -> Result<super::LiveDab> {
    const CMD: &str = "paint.patternStamp";
    has_pixel_layer(s).map_err(crate::EngineError::Other)?;
    let st = Setup::parse(s, p)?;
    if !st.impressionist {
        return Err(bad(CMD, "only Impressionist strokes are laid dab by dab; aligned strokes preview through LiveRetouch"));
    }
    let (stroke, id) = (st.stroke.clone(), st.id);
    let doc = (*s.active().ok_or(crate::EngineError::NoDocument)?.doc).clone();
    super::LiveDab::with_effect_on(doc, CMD, p, stroke, id, 0, |pre| st.impressionist_effect(pre.format()))?.with_tail_preview()
}

/// The pattern under destination `rect` in `fmt` (native channels): what an aligned stroke paints
/// through its coverage.
pub(super) fn paint_region(tile: &Tile, place: &Placement, fmt: &PixelFormat, rect: Rect) -> Region {
    rgba_to_region(fmt, rect, &render(tile, place, rect))
}

fn stamp_scale(p: &Value, cmd: &str) -> Result<f32> {
    match p.get("scale") {
        None => Ok(1.0),
        Some(v) => {
            let s = v.as_f64().ok_or_else(|| bad(cmd, "`scale` must be a number (1..1000 %)"))?;
            if !s.is_finite() || !(1.0..=1000.0).contains(&s) {
                return Err(bad(cmd, "scale must be 1..1000 %"));
            }
            Ok((s as f32) / 100.0)
        }
    }
}

fn stamp_angle(p: &Value, cmd: &str) -> Result<f32> {
    match p.get("angle") {
        None => Ok(0.0),
        Some(v) => {
            let a = v.as_f64().ok_or_else(|| bad(cmd, "`angle` must be a number (degrees)"))?;
            if !a.is_finite() {
                return Err(bad(cmd, "`angle` must be finite"));
            }
            Ok(a as f32)
        }
    }
}

fn stamp_phase(p: &Value, cmd: &str, aligned: bool, first: &StrokePoint, size: (u32, u32)) -> Result<(f32, f32)> {
    match p.get("phase") {
        None => {
            if aligned {
                Ok((0.0, 0.0))
            } else {
                // Each axis starts from half its tile plus one pixel, mirrored about the
                // stroke's first point. Keep one phase for the complete stroke, independent
                // of its brush tip. Empty patterns have already been rejected by Setup.
                let origin = |first: f64, edge: u32| (f64::from(edge / 2 + 1) - first).rem_euclid(f64::from(edge)) as f32;
                Ok((origin(first.x, size.0), origin(first.y, size.1)))
            }
        }
        Some(v) => {
            let a = v.as_array().ok_or_else(|| bad(cmd, "`phase` must be [px, py]"))?;
            let x = a.first().and_then(Value::as_f64).ok_or_else(|| bad(cmd, "`phase` must be [px, py]"))?;
            let y = a.get(1).and_then(Value::as_f64).ok_or_else(|| bad(cmd, "`phase` must be [px, py]"))?;
            if !x.is_finite() || !y.is_finite() {
                return Err(bad(cmd, "`phase` coordinates must be finite"));
            }
            Ok((x as f32, y as f32))
        }
    }
}

fn placement(phase: (f32, f32), scale: f32, angle: f32) -> Placement {
    Placement::new(Rect::EMPTY, false, phase, scale, angle)
}

fn rgba_to_region(fmt: &PixelFormat, rect: Rect, rgba: &[[f32; 4]]) -> Region {
    let n = fmt.channels();
    let mut paint = Region::new(rect, n);
    let mut enc = [0.0f32; 8];
    for (i, px) in rgba.iter().enumerate() {
        from_rgba_into(fmt, *px, &mut enc);
        let Some(start) = i.checked_mul(n) else { continue };
        let Some(end) = start.checked_add(n) else { continue };
        if let (Some(dst), Some(src)) = (paint.data.get_mut(start..end), enc.get(..n)) {
            dst.copy_from_slice(src);
        }
    }
    paint
}

fn paint_aligned(surf: &mut Surface, st: &Setup, sel: Option<&Surface>, lock: bool, cmd: &str) -> Result<Rect> {
    let (bounds, cov) = super::coverage(cmd, &st.stroke)?;
    if bounds.is_empty() {
        return Ok(Rect::EMPTY);
    }
    let paint = paint_region(&st.tile, &st.placement(), &surf.format(), bounds);
    Ok(lay_coverage(surf, bounds, &cov, st.stroke.brush.opacity, sel, lock, &paint, st.mode, st.behind))
}

fn footprint_cov(fp: &Footprint, x: i32, y: i32) -> f32 {
    if x < fp.rect.x0 || y < fp.rect.y0 {
        return 0.0;
    }
    let dx = x.wrapping_sub(fp.rect.x0) as u32;
    let dy = y.wrapping_sub(fp.rect.y0) as u32;
    let w = fp.rect.width();
    let idx = (dy as usize).saturating_mul(w as usize).saturating_add(dx as usize);
    fp.cov.get(idx).copied().unwrap_or(0.0)
}

/// One Impressionist dab: the dab in one flat colour, the pattern pixel `place` puts one pixel up
/// and left of the dab's centre (#12884). A single-pixel lookup, never a mix, so a centre on a
/// quadrant edge still gives a pure colour.
fn stamp_dab(work: &mut Region, fmt: &PixelFormat, tile: &Tile, fp: &Footprint, place: &Placement, mode: BlendMode) {
    let r = fp.rect.intersect(&work.rect);
    if r.is_empty() {
        return;
    }
    let at = |c: f64| (c.floor() as i32).saturating_sub(1);
    let (sx, sy) = (at(fp.dab.center.x), at(fp.dab.center.y));
    // The one tile pixel under that point: mapped through the placement, then snapped to a pixel centre, so a scale or
    // rotation can't blend neighbours or average several taps (CodeRabbit on #16226).
    let (u, v) = place.map(f64::from(sx) + 0.5, f64::from(sy) + 0.5);
    let px = tile.sample(u.floor() + 0.5, v.floor() + 0.5);
    let n = work.ch;
    let mut enc = [0.0f32; 8];
    from_rgba_into(fmt, px, &mut enc);
    let src = enc;
    for y in r.y0..r.y1 {
        for x in r.x0..r.x1 {
            let k = footprint_cov(fp, x, y);
            if k <= 0.0 {
                continue;
            }
            let dst = work.px_mut(x, y);
            if mode == BlendMode::Normal {
                if let Some(src) = src.get(..n) {
                    over_native(fmt, dst, src, k, false);
                }
            } else {
                let d = to_rgba(fmt, dst);
                let o = photocraft_color::blend::composite(mode, d, px, k);
                from_rgba_into(fmt, o, &mut enc);
                if let Some(out) = enc.get(..n) {
                    dst.copy_from_slice(out);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "pattern_stamp_origin_tests.rs"]
mod pattern_stamp_origin_tests;

#[cfg(test)]
#[path = "pattern_stamp_behind_tests.rs"]
mod pattern_stamp_behind_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn stroke(points: &[(f64, f64)], size: f32) -> Stroke {
        let brush = photocraft_paint::BrushSettings { size, ..Default::default() };
        Stroke { brush, points: points.iter().map(|&(x, y)| StrokePoint::new(x, y, 1.0)).collect() }
    }

    #[test]
    fn a_diagonal_across_a_24_mp_canvas_is_not_too_large() {
        let across = stroke(&[(0.0, 0.0), (6015.0, 3999.0)], 100.0);
        assert!(reject_huge_stroke("t", &across).is_ok());
        assert!(super::super::coverage("t", &across).is_ok(), "the rendered extent fits too");
        assert!(reject_huge_stroke("t", &stroke(&[(0.0, 0.0), (9000.0, 9000.0)], 100.0)).is_err());
    }
}

#[cfg(test)]
#[path = "pattern_stamp_indexed_tests.rs"]
mod pattern_stamp_indexed_tests;
