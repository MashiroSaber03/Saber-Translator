//! The Patch Tool as a command: heal the selected area with texture from another place.
//!
//! The selection is the patch, `offset` is how far the user dragged it. In `source` mode (the
//! default) the selected area is repaired with the pixels under the dragged outline; in
//! `destination` mode the selected pixels are copied to the dragged outline and repair it. Either way the copied texture is seamless-cloned (`heal_region`, as the Healing Brush), so it
//! takes the colour and lighting around the repaired area. A feathered selection blends the result
//! in by its coverage. Only the targeted surface is read and written: in Normal mode the patch
//! samples the current layer.
//!
//! With `contentAware` (Photoshop's Patch: Content-Aware) the selected area is filled to match
//! its surroundings, as Edit › Content-Aware Fill: the fill copies pieces from the sampling window
//! around the selection ([`super::content_aware_move::window`], Photoshop's square) and never
//! pastes the dragged-to area as it stands — that area only joins the window it is sampled from.
//! Measured on Photoshop 25.4 (the document of #12118): a black spot on grey dragged onto a
//! checker stays grey 128 (128/129 at Structure 7 / Color 5); a white spot on green dragged onto
//! a red stripe becomes green 40..42, 160..161, 60..62; both for Structure 1 to 7 and Color 0 to
//! 10 within 3 levels of the surroundings. `color` sets the copies' colour adaptation; Structure
//! has no measured effect here (the whole selection is re-synthesised), but is still validated.
//! Only the selected area changes and the selection stays. It runs as a background job, like the
//! move.

use photocraft_algo::content_aware::{FillOptions, color_amount, color_level, fill_with};

use super::{
    BlendMode, Document, EngineError, LayerId, PixelFormat, Rect, Region, Result, Session, Surface, Value, apply_coverage, bad, clamp_samples, damage_json,
    flag, has_pixel_layer, heal_region, json, point, poisson, run_stroke, string, targets_pixels,
};

const CMD: &str = "paint.patch";
/// The History step of applying a patch, in every mode.
const HISTORY_NAME: &str = "Patch Selection";

/// Largest patch, in pixels of the selection's bounding box. The solve holds the two regions, the
/// result and per-channel float planes of it (on the order of 150 bytes per pixel with four
/// channels), so this keeps a patch to about 2.5 GB at worst instead of risking an allocation abort.
const MAX_PIXELS: u64 = 16 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatchMode {
    /// The selection is repaired with texture from the dragged-to place.
    Source,
    /// The dragged-to place is repaired with texture from the selection.
    Destination,
}

/// A pixel target and a selection to patch with.
pub(super) fn enabled(s: &Session) -> std::result::Result<(), String> {
    has_pixel_layer(s)?;
    let d = s.active().ok_or("no document open")?;
    if d.doc.selection.is_some() { Ok(()) } else { Err("select the area to patch first".into()) }
}

/// The layer `p` targets (`None` for an alpha channel or the Quick Mask), as `parse_brush`.
pub(super) fn target_layer(s: &Session, p: &Value) -> Result<Option<LayerId>> {
    if crate::channel_cmds::is_channel_target(p) {
        return Ok(None);
    }
    crate::commands::layer_param(s, p).map(Some)
}

/// Integer drag offset, rejecting non-finite and absurd values.
pub(super) fn offset(cmd: &str, p: &Value) -> Result<(i32, i32)> {
    let (dx, dy) = point(p, "offset").ok_or_else(|| bad(cmd, "missing `offset` ([dx, dy])"))?;
    let ok = |v: f64| v.is_finite() && v.abs() < 1e7;
    if !ok(dx) || !ok(dy) {
        return Err(bad(cmd, "`offset` must be two finite numbers"));
    }
    Ok((dx.round() as i32, dy.round() as i32))
}

/// Selected area within the canvas: the selection's content bounds, or the whole canvas when the
/// selection covers everything outside its tiles (an inverted selection).
pub(super) fn selection_area(sel: &Surface, canvas: Rect) -> Rect {
    let outside = sel.default_pixel().first().copied().unwrap_or(0.0);
    let b = if outside > 0.0 { canvas } else { sel.content_bounds() };
    b.intersect(&canvas)
}

/// Selection coverage over `rect` (row-major, 0..1).
pub(super) fn coverage(sel: &Surface, rect: Rect) -> Vec<f32> {
    // Read tile by tile (a per-pixel lookup costs a tile search each).
    let n = sel.channels().max(1);
    sel.read_region(rect).chunks_exact(n).map(|px| px[0].clamp(0.0, 1.0)).collect()
}

/// Seamless clone with the membrane solved `step` times coarser: the Poisson result is the source
/// plus a harmonic (smooth) correction `h` of the boundary mismatch, so `h` is solved on a grid of
/// `step`×`step` cells and interpolated back, while the texture stays the full-resolution source.
/// The live preview's approximation of [`heal_region`] (`step` 1 is exactly it).
fn heal_region_coarse(fmt: &PixelFormat, src: &Region, dst: &Region, mask: &[bool], step: usize) -> Region {
    if step <= 1 {
        return heal_region(fmt, src, dst, mask);
    }
    let (w, h, n) = (dst.width(), dst.height(), dst.ch);
    let (cw, chh) = (w.div_ceil(step), h.div_ceil(step));
    // A cell is unknown when every pixel in it is patched; otherwise it holds the mean mismatch
    // `dst - src` of its unpatched pixels (the Dirichlet data of the coarse problem).
    let mut diff = vec![0.0f32; cw * chh * n];
    let mut hole = vec![true; cw * chh];
    let mut count = vec![0u32; cw * chh];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] {
                continue;
            }
            let c = (y / step) * cw + x / step;
            hole[c] = false;
            count[c] += 1;
            for k in 0..n {
                diff[c * n + k] += dst.data[i * n + k] - src.data[i * n + k];
            }
        }
    }
    for (c, m) in count.iter().enumerate() {
        if *m > 0 {
            diff[c * n..(c + 1) * n].iter_mut().for_each(|v| *v /= *m as f32);
        }
    }
    let membrane = poisson::membrane_fill(cw, chh, n, &diff, &hole);
    // Bilinear lookup of the membrane (cell centres at (c + 0.5) · step): the two cells and the
    // weight along one axis, per pixel coordinate.
    let lerp_at = |p: usize, cells: usize| {
        let f = ((p as f32 + 0.5) / step as f32 - 0.5).clamp(0.0, (cells - 1) as f32);
        let c0 = f.floor() as usize;
        (c0, (c0 + 1).min(cells - 1), f - c0 as f32)
    };
    let xs: Vec<(usize, usize, f32)> = (0..w).map(|x| lerp_at(x, cw)).collect();
    let mut out = dst.clone();
    let fill_row = |(y, row): (usize, &mut [f32])| {
        let (y0, y1, ty) = lerp_at(y, chh);
        for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
            let i = y * w + x;
            if !mask[i] {
                continue;
            }
            for k in 0..n {
                let v = |cx: usize, cy: usize| membrane[(cy * cw + cx) * n + k];
                let m = (v(x0, y0) * (1.0 - tx) + v(x1, y0) * tx) * (1.0 - ty) + (v(x0, y1) * (1.0 - tx) + v(x1, y1) * tx) * ty;
                row[x * n + k] = src.data[i * n + k] + m;
            }
        }
    };
    {
        use rayon::prelude::*;
        out.data.par_chunks_mut(w * n).enumerate().for_each(fill_row);
    }
    clamp_samples(fmt, &mut out.data);
    out
}

/// What a patch does, checked: the target layer, the selected area, and where it heals from and to.
struct Plan {
    id: Option<LayerId>,
    canvas: Rect,
    area: Rect,
    /// Shift of the repaired area from the selection, and of the texture from the repaired area.
    dst_shift: (i32, i32),
    src_shift: (i32, i32),
    /// Destination mode: a hard rectangular selection moves with the patch.
    destination: bool,
    offset: (i32, i32),
}

fn plan(s: &Session, p: &Value) -> Result<Plan> {
    // Normal Diffusion defaults to 5. All accepted levels use the existing solve until their effects are measured.
    if let Some(diffusion) = p.get("diffusion")
        && !diffusion.as_f64().is_some_and(|level| (1.0..=7.0).contains(&level) && level.fract() == 0.0)
    {
        return Err(bad(CMD, "`diffusion` must be a whole number from 1 to 7"));
    }
    let mode = match string(p, "mode", "source") {
        "source" => PatchMode::Source,
        "destination" => PatchMode::Destination,
        o => return Err(bad(CMD, format!("unknown mode `{o}` (source|destination)"))),
    };
    let (dx, dy) = offset(CMD, p)?;
    let id = target_layer(s, p)?;
    let d = s.active().ok_or(EngineError::Other("no document open".into()))?;
    let canvas = d.doc.bounds();
    let sel = d.doc.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to patch first"))?;
    let area = selection_area(sel, canvas);
    if area.is_empty() {
        return Err(bad(CMD, "the selection is empty"));
    }
    let pixels = u64::from(area.width()) * u64::from(area.height());
    if pixels > MAX_PIXELS {
        return Err(bad(CMD, format!("the selection is too large to patch ({pixels} pixels, at most {MAX_PIXELS})")));
    }
    if (dx, dy) == (0, 0) {
        return Err(bad(CMD, "drag the selection to the area to sample from"));
    }
    // Both the texture and the repaired area must lie on the canvas: off-canvas pixels are empty.
    if !canvas.contains_rect(&area.translate(dx, dy)) {
        return Err(bad(CMD, "the dragged patch must stay inside the canvas"));
    }
    let (dst_shift, src_shift) = match mode {
        PatchMode::Source => ((0, 0), (dx, dy)),
        PatchMode::Destination => ((dx, dy), (-dx, -dy)),
    };
    Ok(Plan { id, canvas, area, dst_shift, src_shift, destination: mode == PatchMode::Destination, offset: (dx, dy) })
}

/// Heal `surf` at the selection (shifted by `dst_shift`) with texture read `src_shift` away, the
/// membrane solved `step` times coarser (1 = exact). Returns the damaged rectangle.
fn patch_surface(surf: &mut Surface, sel: &Surface, plan: &Plan, lock: bool, step: usize) -> Rect {
    let Plan { canvas, area, dst_shift, src_shift, .. } = *plan;
    // The repaired area plus a two-pixel ring: the ring is the Dirichlet boundary of the solve. It is
    // clipped to where both the repaired and the sampled pixels lie on the canvas, so a patch at the
    // canvas edge sees a free (Neumann) boundary there instead of the empty pixels beyond it.
    let dst_area = area.translate(dst_shift.0, dst_shift.1);
    let g = dst_area.inflate(2).intersect(&canvas).intersect(&canvas.translate(-src_shift.0, -src_shift.1));
    if g.is_empty() {
        return Rect::EMPTY;
    }
    let fmt = surf.format();
    let dst = Region::read(surf, g);
    let mut src = Region::read(surf, g.translate(src_shift.0, src_shift.1));
    src.rect = g;
    // Selection coverage moved to the repaired place.
    let cov = coverage(sel, g.translate(-dst_shift.0, -dst_shift.1));
    let mask: Vec<bool> = cov.iter().map(|c| *c > 0.0).collect();
    let healed = heal_region_coarse(&fmt, &src, &dst, &mask, step);
    apply_coverage(surf, g, &cov, 1.0, None, lock, &healed, BlendMode::Normal)
}

/// Rows scanned per band by [`is_hard_rect_within`], so the coverage buffer stays small.
const RECT_BAND_ROWS: i32 = 64;

/// Whether `sel` is a hard-edged rectangle: nothing selected outside its own `bounds` and every pixel
/// inside fully selected (the only Destination selection measured to move with the patch). The
/// bounds may reach past the canvas; the patched area is then only the part on the canvas. Bounds
/// of more than [`MAX_PIXELS`] pixels (the patch's own cap) are never classified as a hard
/// rectangle, so a huge selection moved mostly off the canvas is not scanned and stays in place.
fn is_hard_rect(sel: &Surface, bounds: Rect) -> bool {
    is_hard_rect_within(sel, bounds, MAX_PIXELS)
}

/// [`is_hard_rect`] with the pixel `limit` given. Scans `bounds` in bands of [`RECT_BAND_ROWS`] rows
/// and stops at the first pixel that is not fully selected.
fn is_hard_rect_within(sel: &Surface, bounds: Rect, limit: u64) -> bool {
    let (w, h) = ((i64::from(bounds.x1) - i64::from(bounds.x0)).max(0) as u64, (i64::from(bounds.y1) - i64::from(bounds.y0)).max(0) as u64);
    if w.saturating_mul(h) > limit || sel.default_pixel().first().copied().unwrap_or(0.0) > 0.0 {
        return false;
    }
    let mut y = bounds.y0;
    while y < bounds.y1 {
        let y1 = y.saturating_add(RECT_BAND_ROWS).min(bounds.y1);
        if !coverage(sel, Rect::new(bounds.x0, y, bounds.x1, y1)).iter().all(|c| *c >= 1.0) {
            return false;
        }
        y = y1;
    }
    true
}

pub(super) fn patch(s: &mut Session, p: &Value) -> Result<Value> {
    // The Normal options bar records this value, but its effect on the solve is unmeasured.
    if p.get("transparent").is_some_and(|value| !value.is_boolean()) {
        return Err(bad(CMD, "transparent must be true or false"));
    }
    if flag(p, "contentAware", false) {
        return patch_content_aware(s, p);
    }
    let plan = plan(s, p)?;
    let label = HISTORY_NAME;
    let dmg = if plan.destination {
        // Destination: a plain rectangular selection moves with the patch, in the same history state.
        let dmg = s.edit(label, |doc, _| {
            let sel = doc.selection.clone().ok_or_else(|| bad(CMD, "select the area to patch first"))?;
            let (surf, lock) = crate::channel_cmds::target_surface(doc, plan.id, p)?;
            let dmg = patch_surface(surf, &sel, &plan, lock, 1);
            let bounds = sel.content_bounds();
            if is_hard_rect(&sel, bounds) {
                let (dx, dy) = plan.offset;
                doc.selection = Some(sel.translated(dx, dy, bounds));
            }
            Ok(dmg)
        })?;
        s.hint_damage(dmg);
        dmg
    } else {
        run_stroke(s, label, plan.id, p, |pre, surf, _, lock| {
            let sel = pre.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to patch first"))?;
            Ok(patch_surface(surf, sel, &plan, lock, 1))
        })?
    };
    Ok(json!({ "damage": damage_json(dmg), "offset": [plan.offset.0, plan.offset.1] }))
}

/// The live preview of `paint.patch` with params `p`: the active document with the patch applied
/// (nothing is recorded), and the rectangle it changed. For large patches the membrane is solved
/// coarser, so the preview costs about the same whatever the selection's size: the texture is
/// exact, the colour fit approximate. `max_cells` caps the coarse grid, `min_step` sets a floor on
/// the coarsening (the view's zoom-out factor: finer detail wouldn't show).
pub fn preview(s: &Session, p: &Value, max_cells: u64, min_step: u32) -> Result<(Document, Rect)> {
    let captured = crate::channel_cmds::inject_target(s, CMD, p.clone());
    let p = &captured;
    let plan = plan(s, p)?;
    let d = s.active().ok_or(EngineError::Other("no document open".into()))?;
    let pixels = u64::from(plan.area.width() + 4) * u64::from(plan.area.height() + 4);
    // Smallest step whose grid fits `max_cells`: step² · cells ≥ pixels.
    let need = (pixels as f64 / max_cells.max(1) as f64).sqrt().ceil() as usize;
    let step = need.max(min_step as usize).clamp(1, 64);
    let mut doc = (*d.doc).clone();
    let sel = d.doc.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to patch first"))?;
    let (surf, lock) = crate::channel_cmds::target_surface(&mut doc, plan.id, p)?;
    let dmg = patch_surface(surf, sel, &plan, lock, step);
    if let (Some(colors), Some(id)) = (crate::color_channels::target(s, p)?, plan.id) {
        crate::channel_cmds::restrict_to_color(&d.doc, &mut doc, id, colors)?;
    }
    Ok((doc, dmg))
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

/// Patch: Content-Aware. The selection is filled to match its surroundings (see the module
/// docs), as a background job.
fn patch_content_aware(s: &mut Session, p: &Value) -> Result<Value> {
    use super::content_aware_move::{Target, fill_options, mask, read, replace, window};
    // The job's progress text; its History step is `HISTORY_NAME`.
    const LABEL: &str = "Patch (Content-Aware)";
    let plan = plan(s, p)?;
    // The options bar sends both levels, and they are validated as the Content-Aware Move
    // Tool's are. `color` becomes the fill's colour adaptation; Structure has no measured
    // effect on this fill (the whole selection is re-synthesised), so it only gates what is
    // accepted.
    level(p, "structure", 4, 1, 7)?;
    let color = level(p, "color", 0, 0, 10)?;
    let target = Target { id: plan.id, all_layers: flag(p, "sampleAllLayers", false) && targets_pixels(p) };
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let doc = d.doc.clone();
    let p = p.clone();
    let (dx, dy) = plan.offset;
    let (area, canvas) = (plan.area, plan.canvas);
    crate::jobs::run(
        s,
        LABEL,
        true,
        {
            let p = p.clone();
            move |ctx| {
                ctx.progress(0.0, LABEL);
                let mut work = (*doc).clone();
                let sel = doc.selection.as_ref().ok_or_else(|| bad(CMD, "select the area to patch first"))?;
                // Photoshop's Rectangular sampling area: the window around the selection and
                // every pixel in it outside the selection. The dragged-to place belongs to that
                // pool when it lies in the window — a texture source among the surroundings,
                // never pasted in.
                let win = window(area, canvas);
                let here = read(&mut work, target, &p, win)?;
                let (w, h, n) = (win.width() as usize, win.height() as usize, here.ch);
                let hole = mask(sel, win);
                let source: Vec<bool> = hole.iter().map(|m| !*m).collect();
                let opts = FillOptions { color_adaptation: if color == 0 { color_level("default") } else { color_amount(color) }, ..fill_options() };
                let data = ctx.stage(0.0, 1.0, LABEL, |ctl| fill_with(w, h, n, &here.data, &hole, &source, &opts, ctl)).map_err(|_| EngineError::Cancelled)?;
                let damage = replace(&mut work, target, &p, &Region { rect: win, ch: n, data }, &hole)?;
                let surf = crate::channel_cmds::target_surface(&mut work, target.id, &p)?.0.clone();
                Ok((surf, damage))
            }
        },
        move |s, (surf, damage)| {
            s.edit(HISTORY_NAME, |doc, _| {
                *crate::channel_cmds::target_surface(doc, target.id, &p)?.0 = surf;
                Ok(())
            })?;
            s.hint_damage(damage);
            Ok(json!({ "damage": damage_json(damage), "offset": [dx, dy], "contentAware": true }))
        },
    )
}

#[cfg(test)]
#[path = "patch_content_aware_fill_tests.rs"]
mod patch_content_aware_fill_tests;

#[cfg(test)]
#[path = "patch_destination_selection_tests.rs"]
mod patch_destination_selection_tests;

#[cfg(test)]
#[path = "patch_transparent_tests.rs"]
mod patch_transparent_tests;
