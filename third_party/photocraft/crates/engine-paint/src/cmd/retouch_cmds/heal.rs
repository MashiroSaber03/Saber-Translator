use super::clone::{apply_clone_coverage, blend_param, clamp_samples, clone_mapping, clone_result, clone_sample};
use super::periodic;
use super::sampling::{SampleLayers, composite_region, sample_all_layers, sample_layers};
use super::{
    BlendMode, CompleteParams, Document, EngineError, LayerId, MAX_STROKE_PIXELS, PixelFormat, Rect, Region, Result, Session, Stroke, Surface, Value,
    apply_coverage, bad, coverage, damage_json, flag, inpaint, json, parse_brush, poisson, reject_huge_stroke, restore_coverage, run_stroke, string,
};

/// Grow a stroke's coverage map by `m` pixels of zero coverage (a Dirichlet boundary for the solve).
fn pad_coverage(bounds: Rect, cov: &[f32], m: i32) -> (Rect, Vec<f32>) {
    let g = bounds.inflate(m);
    let (w, gw) = (bounds.width() as usize, g.width() as usize);
    let mut out = vec![0.0f32; gw * g.height() as usize];
    for (i, c) in cov.iter().enumerate() {
        let (x, y) = (i % w + m as usize, i / w + m as usize);
        out[y * gw + x] = *c;
    }
    (g, out)
}

/// Seamless-clone `src` into `dst` over the mask (both regions cover the same rect). The solve runs
/// only on the mask's bounding box plus a one-pixel Dirichlet ring; the rest is `dst`.
pub(super) fn heal_region(fmt: &PixelFormat, src: &Region, dst: &Region, mask: &[bool]) -> Region {
    let w = dst.width();
    let bbox = mask.iter().enumerate().filter(|(_, m)| **m).fold(Rect::EMPTY, |r, (i, _)| {
        let (x, y) = (dst.rect.x0 + (i % w) as i32, dst.rect.y0 + (i / w) as i32);
        r.union(&Rect::new(x, y, x + 1, y + 1))
    });
    let mut out = dst.clone();
    if bbox.is_empty() {
        return out;
    }
    let r = bbox.inflate(1).intersect(&dst.rect);
    let (s, d) = (src.crop(r), dst.crop(r));
    let m: Vec<bool> = (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).map(move |x| (x, y))).map(|(x, y)| mask[dst.index(x, y)]).collect();
    let mut data = poisson::seamless_clone(d.width(), d.height(), d.ch, &s.data, &d.data, &m);
    clamp_samples(fmt, &mut data);
    let (n, rw) = (dst.ch, r.width() as usize);
    for y in r.y0..r.y1 {
        let o = out.index(r.x0, y) * n;
        let i = (y - r.y0) as usize * rw * n;
        out.data[o..o + rw * n].copy_from_slice(&data[i..i + rw * n]);
    }
    out
}

/// The reference's alert for the Healing Brush in an Indexed Color document (#12112). Bitmap,
/// Duotone and Multichannel weren't measured and heal as before.
const INDEXED_REFUSAL: &str = "Could not set the clone source because it does not work with Indexed Color images (convert image to RGB Color mode to edit).";

pub(super) fn healing_brush(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "paint.healingBrush";
    if s.active().is_some_and(|st| st.doc.mode == photocraft_color::ColorMode::Indexed) {
        return Err(EngineError::Other(INDEXED_REFUSAL.into()));
    }
    // Shared Clone Source mapping defaults to the Clone Stamp's Aligned setting. Apply
    // Healing's default to both resolution and successful-anchor bookkeeping. The UI
    // supplies a bool, so its ordinary stroke path does not copy the parameter object.
    let defaulted = p.as_object().filter(|fields| fields.get("aligned").and_then(Value::as_bool).is_none()).map(|fields| {
        let mut fields = fields.clone();
        fields.insert("aligned".into(), Value::Bool(false));
        Value::Object(fields)
    });
    let p = defaulted.as_ref().unwrap_or(p);
    let (stroke, id) = parse_brush(s, p, CMD)?;
    reject_huge_stroke(CMD, &stroke)?;
    let which = sample_layers(p, CMD)?;
    let source = super::clone_sampling::resolve(s, p, CMD)?;
    let mode = blend_param(p, CMD)?;
    // The options bar's Replace row (#12101): the stroke copies the source pixels without the
    // healing solve, composited through `mode` (Normal). It is the command's word, not a blend
    // mode; `blend_param` already accepted it for this command alone.
    let replace = p.get("mode").and_then(Value::as_str) == Some("replace");
    let aligned = flag(p, "aligned", false);
    let map = clone_mapping(s, p, &stroke, CMD)?;
    let off = map.offset();
    let dmg = run_stroke(s, "Healing Brush", id, p, |pre, surf, sel, lock| {
        // Pattern Preview: source and destination repeat across the canvas edges, so a stroke over
        // a seam heals as one patch and goes on wherever it repeats.
        let wrap = flag(p, "wrap", false);
        let (bounds, cov) = coverage(CMD, &stroke)?;
        let (g, cov) = pad_coverage(bounds, &cov, 2);
        let fmt = source.sample_format(surf);
        let src = clone_sample(pre, id, surf, which, &source, g, &map, wrap, CMD)?;
        // The solver can reconstruct positive alpha from the destination boundary even where
        // no source pixel exists. Keep source availability separate from the solved channels.
        let alpha = super::alpha_index(&fmt);
        let has_source = |pixel: &[f32]| alpha.is_none_or(|a| pixel.get(a).is_some_and(|value| *value > 0.0));
        let healed = if replace {
            // Replace (#12101): the sampled source as it stands, no solve against the
            // destination. Pixels with no source stay transparent, as they do through the solver.
            src
        } else {
            // The destination the texture is fitted to: the layer itself, or what the user sees when
            // sampling several layers (so healing onto an empty layer matches the composite).
            let dst = if wrap {
                periodic::sample(pre, id, surf, which, g, CMD)?
            } else if which == SampleLayers::Current {
                Region::read(surf, g)
            } else {
                composite_region(pre, id, which, g, surf.format())
            };
            let dst = if fmt.alpha && !surf.format().alpha { super::clone_sampling::opaque_alpha(dst, surf.format()) } else { dst };
            let mask: Vec<bool> = cov.iter().zip(src.data.chunks_exact(fmt.channels())).map(|(c, pixel)| *c > 0.0 && has_source(pixel)).collect();
            let mut healed = heal_region(&fmt, &src, &dst, &mask);
            for (pixel, sample) in healed.data.chunks_exact_mut(fmt.channels()).zip(src.data.chunks_exact(fmt.channels())) {
                if !has_source(sample) {
                    pixel.fill(0.0);
                }
            }
            healed
        };
        if wrap {
            return periodic::stroke(pre, surf, &stroke, sel, lock, mode, CMD, fmt, |_, r| {
                let part = healed.crop(r);
                if part.rect == r { Ok(part) } else { Err(bad(CMD, "the healed patch does not cover the stroke")) }
            });
        }
        Ok(apply_clone_coverage(surf, g, &cov, stroke.brush.opacity, sel, lock, &healed, mode))
    })?;
    crate::presets::clone_source::remember_mapping(s, p, &map);
    Ok(clone_result(dmg, off, aligned, p, &stroke))
}

/// The regular History Brush cannot find the masked layer in its selected history state.
pub const HISTORY_BRUSH_MISSING_LAYER: &str = "The selected history state has no matching layer for the History Brush.";
/// The regular History Brush cannot find the targeted mask or channel in its selected history state.
pub const HISTORY_BRUSH_MISSING_CHANNEL: &str = "The selected history state has no matching channel for the History Brush.";

/// The History Brush's source: the targeted surface (pixels, mask, channel) as it was in History
/// panel row `state` or snapshot `snapshot` (default: the source set in the History panel,
/// `history.setSource`, else the oldest state still held, the "Open" state unless trimmed).
/// A layer that did not exist in that state has no pixels there. From a state holding a single
/// pixel layer, Background or not, the History Brush and the Art History Brush paint such a layer
/// with that layer's pixels at the same document coordinates (#12620, observed in Photoshop
/// 28.0.0); from any other state they refuse it as Photoshop's do. `eraseToHistory` (the Eraser's
/// Erase to History option) paints such a layer with that layer's own pixels (its opacity not
/// applied) from a state holding a single layer, Background or not, or past its path with a
/// shape's solid colour, else white, and refuses it from any other state: observed in Photoshop
/// 27.11.0, where a state with a second layer, even an empty one, gives an error. For the two
/// brushes, a single group, type layer, shape or smart object, or a source in another colour mode
/// or bit depth (Image › Mode › Indexed Color flattens into a new layer), wasn't measured and is
/// refused as before.
pub(super) fn history_source(s: &Session, id: Option<LayerId>, p: &Value, cmd: &str) -> Result<Surface> {
    use crate::channel_cmds::{Target, target_of};

    let st = s.active().ok_or(EngineError::NoDocument)?;
    let source_doc = crate::history_source::paint_source(st, p, cmd)?;
    let target = target_of(p);
    let erase = flag(p, "eraseToHistory", false);
    // Check before looking up the layer: an Indexed conversion can replace it.
    if cmd == "paint.historyBrush" {
        if erase {
            if source_doc.mode != st.doc.mode {
                return Err(EngineError::Other(crate::history_source::ERASER_MODE_MISMATCH.into()));
            }
        } else {
            crate::history_source::refuse_other_format(st, &source_doc)?;
        }
    }
    let missing = || EngineError::Other("the target did not exist (as pixels, a mask or a channel) in that history state".into());
    match crate::channel_cmds::read_target_surface(source_doc.as_ref(), id, p) {
        Ok(surf) => Ok(surf.clone()),
        Err(_)
            if cmd == "paint.historyBrush"
                && erase
                && target == Target::Mask
                && id.is_some_and(|id| source_doc.layer(id).is_none() && st.doc.layer(id).is_some_and(|layer| layer.mask.is_some())) =>
        {
            // A missing layer is distinct from an existing layer without a mask. Only the former
            // was measured for the History Eraser.
            Err(EngineError::Other("Cannot erase to history because the source history state has no matching layer.".into()))
        }
        Err(_)
            if target == Target::Pixels
                && source_doc.layers.len() == 1
                && (erase
                    || (matches!(cmd, "paint.historyBrush" | "paint.artHistoryBrush")
                        && (source_doc.mode, source_doc.depth) == (st.doc.mode, st.doc.depth)
                        && source_doc.layers.first().is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_))))) =>
        {
            let fmt = id.and_then(|id| st.doc.layer(id)).and_then(|l| l.surface()).map(Surface::format).ok_or_else(missing)?;
            let only = source_doc.layers.first().ok_or_else(missing)?;
            // A shape paints past its path, as in Photoshop: a solid fill its colour, and a gradient,
            // a pattern or no fill plain white, whatever its outline.
            if let photocraft_doc::LayerContent::Shape(shape) = &only.content {
                let color = match &shape.fill {
                    Some(photocraft_doc::Fill::Solid(color)) => *color,
                    _ => photocraft_color::Color::WHITE,
                };
                let c = color.in_mode(fmt.mode);
                let mut pixel = c.c.get(..fmt.mode.color_channels()).unwrap_or_default().to_vec();
                if fmt.alpha {
                    pixel.push(c.alpha);
                }
                return Ok(Surface::with_default(fmt, &pixel));
            }
            let only = only.surface().ok_or_else(missing)?;
            Ok(if only.format() == fmt { only.clone() } else { only.convert(fmt) })
        }
        Err(_) if cmd == "paint.historyBrush" && !erase => {
            let message = match target {
                Target::Mask if id.is_some_and(|id| st.doc.layer(id).is_some_and(|layer| layer.mask.is_some())) => {
                    if id.is_some_and(|id| source_doc.layer(id).is_none()) { HISTORY_BRUSH_MISSING_LAYER } else { HISTORY_BRUSH_MISSING_CHANNEL }
                }
                Target::Alpha(i) if st.doc.channels.get(i).is_some_and(|channel| channel.spot.is_none()) => HISTORY_BRUSH_MISSING_CHANNEL,
                Target::QuickMask if st.doc.quick_mask.is_some() => HISTORY_BRUSH_MISSING_CHANNEL,
                _ => return Err(missing()),
            };
            Err(EngineError::Other(message.into()))
        }
        Err(_) => Err(missing()),
    }
}

/// The History Brush has the same restricted blend modes as Fill in Indexed and Bitmap documents.
pub fn history_brush_greyed_modes(mode: photocraft_color::ColorMode) -> &'static [BlendMode] {
    use photocraft_color::{ColorMode, SampleType};
    match mode {
        ColorMode::Indexed | ColorMode::Bitmap => crate::pixel_fill::greyed_modes(mode, SampleType::U8),
        _ => &[],
    }
}

pub(super) fn history_mode(s: &Session, p: &Value) -> Result<BlendMode> {
    const CMD: &str = "paint.historyBrush";
    let mode = blend_param(p, CMD)?;
    if !flag(p, "eraseToHistory", false)
        && let Some(st) = s.active()
        && history_brush_greyed_modes(st.doc.mode).contains(&mode)
    {
        return Err(bad(CMD, format!("{} is unavailable for the History Brush in this color mode", mode.label())));
    }
    Ok(mode)
}

/// `paint.historyBrush`: paints the stroke from the `history_source` surface. With `eraseToHistory`
/// it is the Eraser's Erase to History, and its History row says History Eraser.
pub(super) fn history_brush(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "paint.historyBrush";
    let (stroke, id) = parse_brush(s, p, CMD)?;
    let mode = history_mode(s, p)?;
    // The coverage and the source region below are both dense over the stroke's bounds, so a
    // thin stroke across a large canvas would still ask for the whole box. Refuse it from the
    // points and brush size, before the source surface is cloned or anything is rendered (#4961).
    reject_huge_stroke(CMD, &stroke)?;
    let erase = flag(p, "eraseToHistory", false);
    // #17837: in Indexed Color and Bitmap documents, History Brush works as Threshold: a hard
    // aliased disc regardless of hardness, opacity < 50 % changes nothing while still recording
    // "History Brush", >= 50 % copies full source pixels, and a single click ignores low Flow.
    // A drag of low-flow dabs was not measured and keeps today's blended restore.
    let doc_mode = s.active().map(|st| st.doc.mode);
    let threshold = !erase
        && super::targets_pixels(p)
        && mode != BlendMode::Dissolve
        && matches!(doc_mode, Some(photocraft_color::ColorMode::Indexed | photocraft_color::ColorMode::Bitmap))
        && (stroke.points.len() == 1 || stroke.brush.flow >= 1.0);
    // The live preview blends through the ordinary coverage, so a Threshold stroke renders itself
    // instead of committing the previewed pixels.
    let live = s.live_commit.take().filter(|l| !threshold && l.matches(s, CMD, p, &stroke.points));
    let from_live = live.is_some();
    let src_surface = history_source(s, id, p, CMD)?;
    let label = if erase { "History Eraser" } else { "History Brush" };
    let dmg = run_stroke(s, label, id, p, |pre, surf, sel, lock| {
        if let Some(l) = live {
            *surf = l.surface;
            return Ok(l.bounds);
        }
        let fmt = surf.format();
        let src = if src_surface.format() == fmt { src_surface } else { src_surface.convert(fmt) };
        let (bounds, cov) = if erase {
            coverage(CMD, &stroke)?
        } else if threshold {
            let mut ts = stroke.clone();
            ts.brush.aliased = true;
            ts.brush.hardness = 1.0;
            if ts.points.len() == 1 {
                ts.brush.flow = 1.0;
            }
            photocraft_paint::retouch::history_brush_coverage_within(&ts, MAX_STROKE_PIXELS)
                .ok_or_else(|| bad(CMD, format!("stroke too large (at most {MAX_STROKE_PIXELS} px)")))?
        } else {
            photocraft_paint::retouch::history_brush_coverage_within(&stroke, MAX_STROKE_PIXELS)
                .ok_or_else(|| bad(CMD, format!("stroke too large (at most {MAX_STROKE_PIXELS} px)")))?
        };
        let paint = Region::read(&src, bounds);
        if threshold {
            let mut before = surf.clone();
            let mix =
                photocraft_paint::retouch::CoverageMix { rect: bounds, cov: &cov, opacity: stroke.brush.opacity, selection: sel, lock_transparency: lock };
            let dmg = photocraft_paint::retouch::restore_coverage_threshold(surf, &mix, &paint, mode);
            // The colour-table pass sets alpha to 0 or 1 and sends alpha below 0.5 to the
            // transparent entry. Lock Transparent Pixels keeps the alpha the compositor left,
            // partial alpha included, so map the colours as opaque and put that alpha back after.
            let composited = lock.then(|| surf.clone());
            if composited.is_some() {
                // Both sides, so pixels the stroke left alone still read as unchanged.
                set_alpha(surf, dmg, None);
                set_alpha(&mut before, dmg, None);
            }
            match pre.mode {
                photocraft_color::ColorMode::Indexed => {
                    if let Some(table) = &pre.color_table {
                        crate::brush_cmds::keep_in_color_table(table, &before, surf, dmg);
                    }
                }
                photocraft_color::ColorMode::Bitmap => {
                    let bw = photocraft_doc::ColorTable { colors: vec![[0, 0, 0], [255, 255, 255]], transparent: None };
                    crate::brush_cmds::keep_in_color_table(&bw, &before, surf, dmg);
                }
                _ => {}
            }
            if let Some(kept) = &composited {
                set_alpha(surf, dmg, Some(kept));
            }
            Ok(dmg)
        } else {
            Ok(restore_coverage(surf, bounds, &cov, stroke.brush.opacity, sel, lock, &paint, mode))
        }
    })?;
    let mut r = json!({ "damage": damage_json(dmg) });
    if from_live {
        r["fromLive"] = json!(true);
    }
    Ok(r)
}

/// Set the alpha of `surf` over `r` to the alpha of `kept`, or to opaque without one, leaving the
/// colour channels alone.
fn set_alpha(surf: &mut Surface, r: Rect, kept: Option<&Surface>) {
    let fmt = surf.format();
    if !fmt.alpha || r.is_empty() {
        return;
    }
    let n = fmt.channels();
    for tc in r.tiles() {
        let t = tc.rect().intersect(&r);
        if t.is_empty() || !surf.has_tiles_in(t) {
            continue;
        }
        let mut data = surf.read_region(t);
        match kept {
            Some(kept) => {
                let src = kept.read_region(t);
                for (q, k) in data.chunks_exact_mut(n).zip(src.chunks_exact(n)) {
                    q[n - 1] = k[n - 1];
                }
            }
            None => data.chunks_exact_mut(n).for_each(|q| q[n - 1] = 1.0),
        }
        surf.write_region(t, &data);
    }
}

// ---------------------------------------------------------------------------------------------
// Spot Healing
// ---------------------------------------------------------------------------------------------

/// Dilate a mask by `r` pixels (square structuring element).
fn dilate(w: usize, h: usize, m: &[bool], r: usize) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if m[y * w + x] {
                for xx in x.saturating_sub(r)..(x + r + 1).min(w) {
                    tmp[y * w + xx] = true;
                }
            }
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if tmp[y * w + x] {
                for yy in y.saturating_sub(r)..(y + r + 1).min(h) {
                    out[yy * w + x] = true;
                }
            }
        }
    }
    out
}

/// Copy a translated Proximity Match patch from the *pre-healing* pixels. Reading
/// `out` here would make overlapping offsets repeatedly copy the pixels just written,
/// leaving streaks instead of the selected source texture.
pub(super) fn proximity_source_patch(img: &[f32], w: usize, h: usize, ch: usize, mask: &[bool], dx: i32, dy: i32) -> Option<Vec<f32>> {
    if w == 0 || h == 0 || ch == 0 || mask.len() != w.checked_mul(h)? || img.len() != mask.len().checked_mul(ch)? {
        return None;
    }
    let mut out = img.to_vec();
    for (p, masked) in mask.iter().enumerate() {
        if !masked {
            continue;
        }
        let x = i32::try_from(p % w).ok()?.checked_add(dx)?;
        let y = i32::try_from(p / w).ok()?.checked_add(dy)?;
        if x < 0 || y < 0 || x >= i32::try_from(w).ok()? || y >= i32::try_from(h).ok()? {
            return None;
        }
        let src = (usize::try_from(y).ok()?.checked_mul(w)? + usize::try_from(x).ok()?).checked_mul(ch)?;
        let dst = p.checked_mul(ch)?;
        out.get_mut(dst..dst + ch)?.copy_from_slice(img.get(src..src + ch)?);
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpotType {
    ContentAware,
    CreateTexture,
    ProximityMatch,
}

/// Fill the stroke area with no source, then gradient-domain blend it into its surroundings. With
/// `all` (Sample All Layers) it heals what is visible, so it works on an empty layer above the image.
///
/// Photoshop 25.4 (measured): a dab changes exactly the brush's footprint, and Content-Aware takes
/// its texture from around it, as Edit › Fill does from its window
/// ([`crate::content_sampling::sampling_window`] of the stroke's bounds), which is what this samples.
fn spot_heal_surface(surf: &mut Surface, pre: &Document, stroke: &Stroke, kind: SpotType, all: bool, sel: Option<&Surface>, lock: bool) -> Result<Rect> {
    let (bounds, cov) = coverage("paint.spotHealing", stroke)?;
    let size = stroke.brush.size;
    let region_rect = crate::content_sampling::sampling_window(bounds, pre.bounds());
    if region_rect.is_empty() {
        return Ok(Rect::EMPTY);
    }
    // Proximity Match looks for its source anywhere in that window.
    let margin = (region_rect.width().max(region_rect.height()) / 2) as i32;
    let fmt = surf.format();
    let img = if all { composite_region(pre, None, SampleLayers::All, region_rect, fmt) } else { Region::read(surf, region_rect) };
    let (w, h, ch) = (img.width(), img.height(), img.ch);
    let bw = bounds.width() as usize;
    let mut stroke_cov = vec![0.0f32; w * h];
    for (i, c) in cov.iter().enumerate() {
        let (x, y) = (bounds.x0 + (i % bw) as i32, bounds.y0 + (i / bw) as i32);
        if region_rect.contains(x, y) {
            stroke_cov[img.index(x, y)] = *c;
        }
    }
    let hole: Vec<bool> = stroke_cov.iter().map(|c| *c > 0.0).collect();
    if !hole.iter().any(|h| *h) {
        return Ok(Rect::EMPTY);
    }
    // Synthesise over a slightly larger domain than the Poisson region, so the solve's boundary pixels
    // carry synthesised values that differ from the untouched surroundings: that mismatch is what the
    // membrane corrects (otherwise the Dirichlet data would be all zero and the blend a no-op).
    let domain = dilate(w, h, &hole, 2);
    let heal_mask = dilate(w, h, &hole, 1);
    let content_aware =
        |img: &[f32]| inpaint::complete(w, h, ch, img, &domain, &CompleteParams::default()).unwrap_or_else(|| poisson::membrane_fill(w, h, ch, img, &domain));
    let filled = match kind {
        SpotType::ContentAware => content_aware(&img.data),
        SpotType::CreateTexture => inpaint::synthesize(w, h, ch, &img.data, &domain, (size / 4.0).clamp(6.0, 32.0) as usize, 0x5eed),
        SpotType::ProximityMatch => {
            let ring = (size / 8.0).clamp(3.0, 16.0) as usize;
            match inpaint::best_offset(w, h, ch, &img.data, &domain, ring, margin) {
                Some((dx, dy)) => proximity_source_patch(&img.data, w, h, ch, &domain, dx, dy).unwrap_or_else(|| content_aware(&img.data)),
                None => content_aware(&img.data),
            }
        }
    };
    let src = Region { rect: region_rect, ch, data: filled };
    let healed = heal_region(&fmt, &src, &img, &heal_mask);
    let dmg = bounds.intersect(&region_rect);
    let dmg_cov: Vec<f32> = (dmg.y0..dmg.y1).flat_map(|y| (dmg.x0..dmg.x1).map(move |x| (x, y))).map(|(x, y)| stroke_cov[img.index(x, y)]).collect();
    Ok(apply_coverage(surf, dmg, &dmg_cov, stroke.brush.opacity, sel, lock, &healed, BlendMode::Normal))
}

pub(super) fn spot_healing(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "paint.spotHealing";
    let (stroke, id) = parse_brush(s, p, CMD)?;
    reject_huge_stroke(CMD, &stroke)?;
    let kind = match string(p, "type", "contentAware") {
        "contentAware" => SpotType::ContentAware,
        "createTexture" => SpotType::CreateTexture,
        "proximityMatch" => SpotType::ProximityMatch,
        o => return Err(bad(CMD, format!("unknown type `{o}` (contentAware|createTexture|proximityMatch)"))),
    };
    let all = sample_all_layers(p);
    let dmg = run_stroke(s, "Spot Healing Brush", id, p, |pre, surf, sel, lock| spot_heal_surface(surf, pre, &stroke, kind, all, sel, lock))?;
    Ok(json!({ "damage": damage_json(dmg) }))
}

#[cfg(test)]
#[path = "heal_indexed_tests.rs"]
mod heal_indexed_tests;

#[cfg(test)]
#[path = "history_brush_transparency_tests.rs"]
mod history_brush_transparency_tests;

#[cfg(test)]
#[path = "heal_replace_tests.rs"]
mod heal_replace_tests;

#[cfg(test)]
#[path = "history_brush_single_layer_source_tests.rs"]
mod history_brush_single_layer_source_tests;

#[cfg(test)]
#[path = "history_brush_indexed_threshold_tests.rs"]
mod history_brush_indexed_threshold_tests;

#[cfg(test)]
#[path = "history_brush_mask_channel_refusal_tests.rs"]
mod history_brush_mask_channel_refusal_tests;
