//! The Remove Tool as a command: paint over something and it is replaced by its surroundings.
//!
//! The stroke's footprint is the hole. A stroke that closes around an object also removes what it
//! encloses (`closeLoops`), and the hole grows by [`GROW`] pixels so the object's soft edge and
//! halo go with it. The hole is completed from a window around the stroke by patch-based
//! completion with texture features (`photocraft_algo::remove`, `photocraft_algo::nonlocal`). The
//! selection, when there is one, limits what changes. Large holes take seconds, so the command
//! runs as a background job (#210): with progress, cancellable, and the document unchanged until
//! it applies, in one undo step.
//!
//! Several strokes can go in one removal (`strokes`): Photoshop's *Remove after each stroke*
//! off, where the strokes collect and are applied together, so the fill sees every hole at once
//! instead of sampling from an area the next stroke is about to remove. An entry can carry
//! `"subtract": true` (Photoshop's *Subtract from brushed area*, and what an Alt-drag of the Remove
//! tool sends, #12543): its footprint comes back out of the hole, so those pixels stay as they were.
//! With `newLayer` the fill lands on a new layer above the target, only where the hole is, and the
//! target stays as it was (Photoshop's *Create a new layer*; with Sample All Layers it fills from the
//! composite). A Smart Object layer is never painted into: its fill goes to a new layer above it, with
//! the option on or off, and the smart object keeps its content (#12555).

use super::content_aware_move::{Target, replace};
use super::patch::coverage;
use super::{
    Document, EngineError, LayerId, PixelFormat, Rect, Region, Result, SampleLayers, Session, Stroke, Surface, Value, alpha_index, bad, clamp_samples,
    composite_region, damage_json, flag, json, parse_brush, reject_huge_stroke, targets_pixels,
};
use photocraft_doc::{Layer, LayerContent};

const CMD: &str = "paint.remove";

/// The History step of an applied removal, as Photoshop names it (#12541). The job and its
/// progress keep the command's label.
const HISTORY: &str = "Remove Tool";

/// Largest stroke, in pixels of its bounding box (as the Patch Tool's and Content-Aware Move's).
/// Checked before the stroke's coverage is rendered, which allocates its whole bounding box, also
/// where it leaves the canvas.
const MAX_PIXELS: u64 = 16 << 20;

/// Cap on the sampling margin around the stroke (the window grows with the stroke).
const MAX_MARGIN: i32 = 512;

/// How far the hole grows beyond the stroke, in pixels.
const GROW: usize = 2;

/// Seed of the completion, so a removal is reproducible.
const SEED: u64 = 0x0052_e30e;

/// The sampling margin around the stroke: three quarters of its larger side, at least 32 pixels
/// (in u64, so a huge extent can't overflow; a margin beyond i32 saturates).
fn sampling_margin(area: Rect) -> i32 {
    let ext = u64::from(area.width().max(area.height()));
    i32::try_from(ext * 3 / 4).unwrap_or(i32::MAX).max(32)
}

/// What a removal does, checked before any work starts.
struct Plan {
    id: Option<LayerId>,
    /// One stroke (`points`), or several applied together (`strokes`).
    strokes: Vec<Stroke>,
    /// The `strokes` entries marked `"subtract": true` (#12543): their footprints come out of the
    /// hole the ones above built, so those pixels stay as they were.
    subtracts: Vec<Stroke>,
    /// Where the fill samples from: the strokes plus a margin, on the canvas.
    window: Rect,
    close_loops: bool,
    all_layers: bool,
    /// The fill goes to a new layer above the target instead of into it.
    new_layer: bool,
    /// The target is a Smart Object with pixels to sample: its own content is only read, so
    /// `new_layer` is on whatever the options bar says (#12555).
    smart: bool,
}

/// The layer the stroke addresses, when it is a Smart Object whose rendered pixels can be sampled.
/// A Smart Object has no writable surface, so this is also what lets the command past the shared
/// "needs a pixel layer" precondition (#12555).
fn smart_object(doc: &Document, id: Option<LayerId>) -> bool {
    id.and_then(|id| doc.layer(id)).is_some_and(|l| matches!(l.content, LayerContent::Smart(_)) && l.surface().is_some())
}

/// `paint.remove` runs where a stroke can go: the shared pixel-layer check, plus a Smart Object
/// layer, whose fill lands on a new layer above it (#12555).
pub(super) fn enabled(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(d) if smart_object(&d.doc, d.active_layer) => Ok(()),
        _ => super::has_pixel_layer(s),
    }
}

/// The stroke's bounding box (points ± the brush radius), before any coverage is rendered.
fn stroke_bounds(stroke: &Stroke) -> Rect {
    let r = f64::from(stroke.brush.size) / 2.0 + 2.0;
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for q in &stroke.points {
        (x0, y0, x1, y1) = (x0.min(q.x), y0.min(q.y), x1.max(q.x), y1.max(q.y));
    }
    // `check_coords` keeps points within ±MAX_COORD and sizes are capped, so these fit an i32.
    Rect::new((x0 - r).floor() as i32, (y0 - r).floor() as i32, (x1 + r).ceil() as i32, (y1 + r).ceil() as i32)
}

/// The strokes of the request: `strokes` (several, each a list of points, sharing the brush
/// and the target) or the one in `points`. An entry may carry `"subtract": true`; its stroke goes
/// in the second list, whose footprints come out of the hole again (#12543).
fn parse_strokes(s: &Session, p: &Value) -> Result<(Vec<Stroke>, Vec<Stroke>, Option<LayerId>)> {
    let Some(list) = p.get("strokes") else {
        let (stroke, id) = parse_brush(s, p, CMD)?;
        reject_huge_stroke(CMD, &stroke)?;
        return Ok((vec![stroke], Vec::new(), id));
    };
    const ENTRY: &str = "each `strokes` entry is a point list or {\"points\", \"size\"?, \"hardness\"?, \"spacing\"?, \"subtract\"?}";
    let list = list.as_array().ok_or_else(|| bad(CMD, ENTRY))?;
    if list.is_empty() {
        return Err(bad(CMD, "`strokes` is empty"));
    }
    let mut strokes = Vec::with_capacity(list.len());
    let mut subtracts = Vec::new();
    let mut id = None;
    for entry in list {
        let mut one = p.clone();
        let Some(o) = one.as_object_mut() else { return Err(bad(CMD, "params must be an object")) };
        o.remove("strokes");
        let mut subtract = false;
        match entry {
            // A stroke drawn with another brush than the rest (the waiting strokes of Remove after
            // each stroke off keep the size, hardness and spacing each was drawn with).
            Value::Object(e) => {
                let points = e.get("points").ok_or_else(|| bad(CMD, ENTRY))?;
                o.insert("points".into(), points.clone());
                for k in ["size", "hardness", "spacing"] {
                    if let Some(v) = e.get(k) {
                        o.insert(k.into(), v.clone());
                    }
                }
                // A `subtract` that is no boolean is a malformed entry: an error, never a guess.
                subtract = match e.get("subtract") {
                    None => false,
                    Some(Value::Bool(on)) => *on,
                    Some(v) => return Err(bad(CMD, format!("\"subtract\" must be true or false, not {v}"))),
                };
            }
            points => {
                o.insert("points".into(), points.clone());
            }
        }
        let (stroke, layer) = parse_brush(s, &one, CMD)?;
        reject_huge_stroke(CMD, &stroke)?;
        if subtract {
            subtracts.push(stroke);
        } else {
            strokes.push(stroke);
        }
        id = layer;
    }
    Ok((strokes, subtracts, id))
}

fn plan(s: &Session, p: &Value) -> Result<Plan> {
    let (strokes, subtracts, id) = parse_strokes(s, p)?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let canvas = d.doc.bounds();
    // The Add strokes span the work: a Subtract footprint only cuts into theirs (stamped inside the window, `hole`), so
    // one far away neither widens the window nor makes the removal too large.
    if strokes.is_empty() {
        return Err(bad(CMD, "nothing to remove: every stroke subtracts"));
    }
    let bounds = strokes.iter().map(stroke_bounds).reduce(|a, b| a.union(&b)).ok_or_else(|| bad(CMD, "`strokes` is empty"))?;
    let pixels = u64::from(bounds.width()) * u64::from(bounds.height());
    if pixels > MAX_PIXELS {
        return Err(bad(CMD, format!("the stroke is too large to remove ({pixels} pixels, at most {MAX_PIXELS})")));
    }
    let area = bounds.intersect(&canvas);
    if area.is_empty() {
        return Err(bad(CMD, "the stroke is outside the canvas"));
    }
    let window = area.inflate(sampling_margin(area).min(MAX_MARGIN)).intersect(&canvas);
    let close_loops = flag(p, "closeLoops", true);
    let all_layers = flag(p, "sampleAllLayers", false) && targets_pixels(p);
    // A mask or channel has no "above": the fill goes where the stroke went. A Smart Object is never
    // painted into, so its fill goes to a new layer above it whatever the option says (#12555).
    let smart = targets_pixels(p) && smart_object(&d.doc, id);
    let new_layer = (flag(p, "newLayer", false) || smart) && targets_pixels(p);
    Ok(Plan { id, strokes, subtracts, window, close_loops, all_layers, new_layer, smart })
}

/// The footprints of `strokes` over `win`, in `m` (the window's rows are `w` pixels wide): every
/// pixel a dab of the stroke covers.
fn stamp_footprints(win: &Rect, w: usize, strokes: &[Stroke], m: &mut [bool]) -> Result<()> {
    for stroke in strokes {
        let (bounds, cov) = super::coverage(CMD, stroke)?;
        let bw = bounds.width() as usize;
        for (i, c) in cov.iter().enumerate() {
            let (x, y) = (bounds.x0 + (i % bw.max(1)) as i32, bounds.y0 + (i / bw.max(1)) as i32);
            if *c > 0.0 && win.contains(x, y) {
                let j = (y - win.y0) as usize * w + (x - win.x0) as usize;
                if let Some(v) = m.get_mut(j) {
                    *v = true;
                }
            }
        }
    }
    Ok(())
}

/// The hole over the plan's window: the Add strokes' footprints and their enclosed areas grown by
/// GROW, less the Subtract strokes' footprints (#12543) and limited to the selection. The
/// Subtract strokes' footprints do not grow themselves: the difference comes out after the Add
/// area has grown, so no grown edge reaches into them and their pixels stay as they were. Empty
/// when nothing would change.
fn hole(plan: &Plan, sel: Option<&Surface>) -> Result<Vec<bool>> {
    let win = plan.window;
    let (w, h) = (win.width() as usize, win.height() as usize);
    let mut m = vec![false; w * h];
    stamp_footprints(&win, w, &plan.strokes, &mut m)?;
    if plan.close_loops {
        m = photocraft_algo::remove::close_loops(w, h, &m);
    }
    m = photocraft_algo::remove::dilate(w, h, &m, GROW);
    if !plan.subtracts.is_empty() {
        let mut cut = vec![false; w * h];
        stamp_footprints(&win, w, &plan.subtracts, &mut cut)?;
        for (keep, gone) in m.iter_mut().zip(&cut) {
            *keep &= !gone;
        }
    }
    if let Some(sel) = sel {
        for (v, c) in m.iter_mut().zip(coverage(sel, win)) {
            *v &= c > 0.0;
        }
    }
    Ok(m)
}

/// The filled window and the hole it fills, computed on `doc` (a snapshot). `None` when the
/// layer's own window is fully transparent: nothing to remove and nothing to fill from.
fn run_remove(doc: &mut Document, plan: &Plan, p: &Value, ctx: &crate::jobs::JobCtx, label: &str) -> Result<Option<(Region, Vec<bool>)>> {
    let hole = hole(plan, doc.selection.as_ref())?;
    if !hole.iter().any(|m| *m) {
        return Err(bad(CMD, "the stroke doesn't cover anything that can change (check the selection)"));
    }
    if hole.iter().all(|m| *m) {
        return Err(bad(CMD, "nothing is left around the stroke to fill it from"));
    }
    ctx.check()?;
    let win = plan.window;
    let (img, fmt) = {
        // The sample comes from the layer the stroke addresses. A Smart Object has no writable
        // surface, so its rendered pixels are read instead; the locks that keep a stroke off a
        // Smart Object are the ones that keep it off a pixel layer (#12555).
        let surf = if plan.smart {
            if let Some(id) = plan.id {
                crate::commands::check_pixels_unlocked(doc, id)?;
            }
            crate::channel_cmds::read_target_surface(doc, plan.id, p)?
        } else {
            let (surf, _) = crate::channel_cmds::target_surface(doc, plan.id, p)?;
            surf
        };
        let fmt = surf.format();
        let img = if plan.all_layers { composite_region(doc, None, SampleLayers::All, win, fmt) } else { Region::read(surf, win) };
        (img, fmt)
    };
    // A no-op without the fill or a history step, as the other retouch tools on an empty layer.
    if !plan.all_layers && alpha_index(&fmt).is_some_and(|a| img.data.chunks_exact(img.ch).all(|px| px.get(a).is_none_or(|v| *v <= 0.0))) {
        return Ok(None);
    }
    let (w, h) = (win.width() as usize, win.height() as usize);
    let mut data = ctx
        .stage(0.0, 1.0, label, |ctl| photocraft_algo::remove::remove_with(w, h, img.ch, &img.data, &hole, SEED, ctl))
        .map_err(|_| EngineError::Cancelled)?;
    // The fill's seam blending can step slightly past the storable range.
    clamp_samples(&fmt, &mut data);
    Ok(Some((Region { rect: win, ch: img.ch, data }, hole)))
}

/// The fill on a new layer above `id`: the hole's pixels (opaque where the source had no alpha),
/// transparent elsewhere. Returns the damage and the new layer.
fn fill_to_new_layer(doc: &mut Document, id: Option<LayerId>, out: &Region, hole: &[bool]) -> Result<(Rect, LayerId)> {
    let base = doc.pixel_format();
    let fmt = PixelFormat::new(base.mode, base.sample, true);
    let n = fmt.channels();
    let colours = n.saturating_sub(1);
    if out.ch != n && out.ch != colours {
        return Err(EngineError::Other("internal error: the fill's channels don't match the document".into()));
    }
    let mut data = vec![0.0f32; hole.len().saturating_mul(n)];
    for ((dst, src), m) in data.chunks_exact_mut(n).zip(out.data.chunks_exact(out.ch)).zip(hole) {
        if !*m {
            continue;
        }
        for (d, s) in dst.iter_mut().zip(src.iter().take(colours)) {
            *d = *s;
        }
        if let Some(a) = dst.last_mut() {
            *a = if out.ch == n { src.last().copied().unwrap_or(1.0) } else { 1.0 };
        }
    }
    let mut l = Layer::raster(result_layer_name(doc), fmt);
    crate::pixels_mut(&mut l)?.write_region(out.rect, &data);
    // Above the sampled layer and in its clipping mask, like Layer via Copy.
    let nid = crate::layer_place::insert_new(doc, id, l, crate::layer_place::Place::Above);
    Ok((out.rect, nid))
}

/// The new layer's name, as Photoshop names it (#12542): "Remove tool edits" while it is free,
/// then the first free "Remove tool edits N" from 1.
fn result_layer_name(doc: &Document) -> String {
    const BASE: &str = "Remove tool edits";
    if doc.walk().into_iter().any(|(_, _, l)| l.name == BASE) { doc.next_layer_name(BASE) } else { BASE.to_string() }
}

pub(super) fn remove(s: &mut Session, p: &Value) -> Result<Value> {
    let plan = plan(s, p)?;
    let label = "Remove";
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let doc = d.doc.clone();
    let p = p.clone();
    let id = plan.id;
    let new_layer = plan.new_layer;
    let smart = plan.smart;
    crate::jobs::run(
        s,
        label,
        true,
        {
            let p = p.clone();
            move |ctx| {
                ctx.progress(0.0, label);
                let mut work = (*doc).clone();
                run_remove(&mut work, &plan, &p, ctx, label)
            }
        },
        move |s, filled| {
            let Some((out, hole)) = filled else { return Ok(json!({"changed": false})) };
            if new_layer {
                let (damage, nid) = s.edit(HISTORY, |doc, active| {
                    let r = fill_to_new_layer(doc, id, &out, &hole)?;
                    *active = Some(r.1);
                    Ok(r)
                })?;
                s.hint_damage(damage);
                // The caller runs this as a job, so the result is the only place the interface can
                // learn what landed: `smartObject` says the new layer holds a Smart Object's edits
                // and the smart object itself was left alone (#12555).
                let edits = if smart {
                    json!({ "damage": damage_json(damage), "layer": nid.0, "smartObject": true })
                } else {
                    json!({ "damage": damage_json(damage), "layer": nid.0 })
                };
                return Ok(edits);
            }
            let damage = s.edit(HISTORY, |doc, _| replace(doc, Target { id, all_layers: false }, &p, &out, &hole))?;
            s.hint_damage(damage);
            Ok(json!({ "damage": damage_json(damage) }))
        },
    )
}

#[cfg(test)]
#[path = "remove_new_layer_name_tests.rs"]
mod remove_new_layer_name_tests;

#[cfg(test)]
#[path = "remove_smart_object_tests.rs"]
mod remove_smart_object_tests;

#[cfg(test)]
#[path = "remove_subtract_grow_tests.rs"]
mod remove_subtract_grow_tests;
