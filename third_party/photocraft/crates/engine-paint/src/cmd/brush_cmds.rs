//! Brush engine commands: the Brush/Pencil/Mixer Brush/Color Replacement tools, brush presets and
//! the session brush (`tools.setBrush`). The UI's options bar and Brush Settings panel call these.
//!
//! Brushes are [`BrushSettings`] serialised as camelCase JSON; any command taking a `"brush"`
//! object deep-merges it onto the session brush, so partial objects work
//! (`{"scattering": {"enabled": true}}`). Strokes are deterministic: the jitter seed is the `seed`
//! param or a hash of the points, so a journaled command replays to identical pixels.

use crate::preset_store::PresetStoreExt;
use photocraft_geom::Rect;
use photocraft_paint::mixer::MixerSettings;
use photocraft_paint::replace::{Limits, ReplaceMode, ReplaceSettings, Sampling, ToleranceControl, apply_color_replacement, color_replacement_effect};
use photocraft_paint::tile::PREVIEW_SIDE;
use photocraft_paint::{BrushPreset, BrushSettings, Pattern, PresetCaptures, StoredTile, Stroke, StrokePoint, StrokeRenderer, TipShape, render_stroke_clipped};
// The sampled-tip tile type, which the tests build tips from.
#[cfg(test)]
use photocraft_paint::GrayTile;
use photocraft_raster::Surface;
use serde_json::{Value, json};

pub use crate::brush_defs::{MAX_DEFINED_TIP, MAX_TIP};
use crate::brush_defs::{sampled_brush, validate_brush};
use crate::cmd::has_paintable;
use crate::commands::{CommandSpec, is_mask_target, paint_surface};
use crate::preset_store::forget_deleted_preset;
use crate::{EngineError, Result, Session};

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}
fn num(p: &Value, k: &str) -> Option<f32> {
    p.get(k).and_then(Value::as_f64).map(|v| v as f32)
}
fn flag(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn color(v: Option<&Value>, d: [f32; 4]) -> [f32; 4] {
    match v {
        Some(Value::Array(a)) if a.len() >= 3 => {
            let c: Vec<f32> = a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            [c[0], c[1], c[2], c.get(3).copied().unwrap_or(1.0)]
        }
        Some(Value::String(h)) => {
            let h = h.trim_start_matches('#');
            let c = |i: usize| h.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).map(|v| f32::from(v) / 255.0);
            match (c(0), c(2), c(4)) {
                (Some(r), Some(g), Some(b)) if h.len() == 6 || h.len() == 8 => [r, g, b, c(6).unwrap_or(1.0)],
                _ => d,
            }
        }
        _ => d,
    }
}
fn always(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

/// Largest stroke coordinate accepted (a few times the largest document side, 300 000 px).
pub(crate) const MAX_COORD: f64 = 1_000_000.0;

/// Parse `points`: arrays `[x, y, pressure?, tiltX?, tiltY?, rotation?, timeMs?, wheel?, pressurePresent?]` or
/// objects `{"x":…, "y":…, "pressure":…, "tiltX":…, …, "time":…}`.
/// The optional presence marker is 0/1 in arrays or `pressurePresent: false/true` in objects.
pub fn parse_points(p: &Value, cmd: &str) -> Result<Vec<StrokePoint>> {
    let arr = p.get("points").and_then(Value::as_array).ok_or_else(|| bad(cmd, "missing `points`"))?;
    // Invalid pressure or provenance must not silently become a mouse sample or be discarded.
    if arr.iter().any(|v| match v {
        Value::Array(a) => a.get(2).is_some_and(|v| v.as_f64().is_none()) || a.get(8).is_some_and(|v| !matches!(v.as_f64(), Some(0.0 | 1.0))),
        Value::Object(o) => o.get("pressure").is_some_and(|v| v.as_f64().is_none()) || o.get("pressurePresent").is_some_and(|v| v.as_bool().is_none()),
        _ => false,
    }) {
        return Err(bad(cmd, "point pressure must be numeric and its presence marker must be 0 or 1 in arrays or boolean in objects"));
    }
    let pts: Vec<StrokePoint> = arr
        .iter()
        .filter_map(|v| match v {
            Value::Array(a) => {
                let g = |i: usize| a.get(i).and_then(Value::as_f64);
                let mut sp = match g(2) {
                    Some(pressure) => StrokePoint::new(g(0)?, g(1)?, pressure as f32),
                    None => StrokePoint::without_pressure(g(0)?, g(1)?),
                };
                if let Some(present) = g(8) {
                    sp.pressure_present = present == 1.0;
                }
                sp.tilt_x = g(3).unwrap_or(0.0) as f32;
                sp.tilt_y = g(4).unwrap_or(0.0) as f32;
                sp.rotation = g(5).unwrap_or(0.0) as f32;
                sp.time = g(6).unwrap_or(0.0);
                sp.wheel = g(7).unwrap_or(1.0) as f32;
                Some(sp)
            }
            Value::Object(_) => serde_json::from_value(v.clone()).ok(),
            _ => None,
        })
        .collect();
    if pts.is_empty() {
        return Err(bad(cmd, "`points` is empty"));
    }
    check_coords(&pts, cmd)?;
    Ok(pts)
}

/// A stroke runs dab by dab along its length: an absurd coordinate would mean billions of dabs.
/// Shared by the painting and the retouch tools' `points` (#976).
pub(crate) fn check_coords(pts: &[StrokePoint], cmd: &str) -> Result<()> {
    if pts.iter().any(|q| !(q.x.abs() <= MAX_COORD && q.y.abs() <= MAX_COORD)) {
        return Err(bad(cmd, format!("point coordinates must be finite and within ±{MAX_COORD}")));
    }
    Ok(())
}

/// Where a stroke can change pixels: the canvas plus any pixels the layer already holds past its
/// edge (a moved layer keeps them, #5067). Dabs that reach neither are not rasterized.
fn paintable_area(canvas: Rect, surf: &Surface) -> Rect {
    canvas.union(&surf.tile_bounds())
}

/// Deep-merge `patch` into `base` (objects merge key by key; anything else replaces).
fn merge(base: &mut Value, patch: &Value) {
    match (base, patch) {
        // A different variant of an externally tagged enum (`{"tile":…}` → `{"procedural":…}`)
        // replaces the old one instead of merging into a two-variant object.
        (Value::Object(b), Value::Object(p)) if b.len() == 1 && p.len() == 1 && b.keys().next() != p.keys().next() => {
            *b = p.clone();
        }
        (Value::Object(b), Value::Object(p)) => {
            for (k, v) in p {
                match b.get_mut(k) {
                    Some(bv) if bv.is_object() && v.is_object() => merge(bv, v),
                    _ => {
                        b.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (b, p) => *b = p.clone(),
    }
}

/// Apply a JSON brush patch onto a brush.
pub fn merge_brush(base: &BrushSettings, patch: &Value, cmd: &str) -> Result<BrushSettings> {
    // Bitmaps the patch doesn't touch (sampled tips, pattern tiles: up to megabytes of base64) skip
    // the JSON round trip, so a Brush Settings slider on an imported tip stays cheap.
    let touches = |path: &[&str]| {
        let mut v = patch;
        for k in path {
            match v.get(k) {
                Some(x) => v = x,
                // A non-object on the way replaces the whole section.
                None => return !v.is_object(),
            }
        }
        true
    };
    let mut light = base.clone();
    let tip = (!touches(&["tip"])).then(|| std::mem::take(&mut light.tip));
    let dual_tip = (!touches(&["dualBrush", "tip"])).then(|| std::mem::take(&mut light.dual_brush.tip));
    let pattern = (!touches(&["texture", "pattern"])).then(|| std::mem::take(&mut light.texture.pattern));
    let mut v = serde_json::to_value(&light).map_err(|e| bad(cmd, e.to_string()))?;
    merge(&mut v, patch);
    // A legacy command sets both axes. The base JSON already has the new keys,
    // so copy the alias into axes the patch didn't set before deserialising it.
    if let Some(pose_patch) = patch.get("pose").and_then(Value::as_object)
        && let Some(legacy) = pose_patch.get("overrideTilt")
        && let Some(pose) = v.get_mut("pose").and_then(Value::as_object_mut)
    {
        for axis in ["overrideTiltX", "overrideTiltY"] {
            if !pose_patch.contains_key(axis) {
                pose.insert(axis.to_string(), legacy.clone());
            }
        }
    }
    let mut out: BrushSettings = serde_json::from_value(v).map_err(|e| bad(cmd, format!("invalid brush: {e}")))?;
    if let Some(t) = tip {
        out.tip = t;
    }
    if let Some(t) = dual_tip {
        out.dual_brush.tip = t;
    }
    if let Some(p) = pattern {
        out.texture.pattern = p;
    }
    if patch.get("size").is_some() && !touches(&["dualBrush", "size"]) {
        let new_size = out.size;
        out.size = base.size;
        out.resize_with_dual_brush(new_size);
    }
    Ok(out)
}

fn find_preset<'a>(s: &'a Session, name: &str, cmd: &str) -> Result<&'a BrushPreset> {
    photocraft_paint::presets::find(&s.tools.presets, name).ok_or_else(|| bad(cmd, format!("no brush preset named `{name}`")))
}

/// Resolve the brush for a stroke command: session brush ← `preset` ← `brush` ← legacy scalar
/// params; colours from the session; seed from `seed` or the points.
pub fn resolve_brush(s: &Session, p: &Value, cmd: &str) -> Result<BrushSettings> {
    let mut b = (*s.tools.brush).clone();
    if let Some(name) = p.get("preset").and_then(Value::as_str) {
        b = find_preset(s, name, cmd)?.picked_over(&s.tools.brush);
    }
    if let Some(patch) = p.get("brush").filter(|v| v.is_object()) {
        b = merge_brush(&b, patch, cmd)?;
    }
    // A library preset's tips stay on disk until a stroke uses them (#1843).
    s.load_brush_tips(&mut b).map_err(|e| bad(cmd, e))?;
    if let Some(v) = num(p, "size") {
        b.resize_with_dual_brush(v.max(0.5));
    }
    if let Some(v) = num(p, "hardness") {
        b.hardness = v.clamp(0.0, 1.0);
    }
    if let Some(v) = num(p, "opacity") {
        b.opacity = v.clamp(0.0, 1.0);
    }
    if let Some(v) = num(p, "flow") {
        b.flow = v.clamp(0.0, 1.0);
    }
    if let Some(v) = num(p, "spacing") {
        b.spacing = v.clamp(0.01, 10.0);
    }
    if let Some(v) = num(p, "smoothing") {
        b.smoothing.enabled = true;
        b.smoothing.amount = v.clamp(0.0, 1.0);
    }
    b.color = color(p.get("color"), s.tools.foreground);
    let rgb = [b.color[0], b.color[1], b.color[2]];
    b.color_cmyk =
        if p.get("color").is_none_or(Value::is_null) { s.tools.picked_role_cmyk(0).map(|k| (rgb, k)) } else { s.tools.matching_cmyk(rgb).map(|k| (rgb, k)) };
    b.background = s.tools.background;
    b.erase = flag(p, "erase", false);
    b.seed = match p.get("seed").and_then(Value::as_u64) {
        Some(v) => v,
        None => photocraft_paint::rng::seed_from_bytes(p.get("points").map(|v| v.to_string()).unwrap_or_default().as_bytes()),
    };
    validate_brush(&b, cmd)?;
    Ok(b)
}

fn layer_id(s: &Session, p: &Value) -> Result<photocraft_doc::LayerId> {
    crate::commands::layer_param(s, p)
}

fn damage_json(s: &mut Session, dmg: Rect) -> Value {
    s.hint_damage(dmg);
    json!({ "damage": [dmg.x0, dmg.y0, dmg.width(), dmg.height()] })
}

/// The target layer (`None` for a channel), brush and zoom of a stroke. On a mask or channel the
/// eraser paints the background colour (Photoshop).
fn stroke_target(s: &Session, p: &Value, brush: BrushSettings) -> Result<(Option<photocraft_doc::LayerId>, BrushSettings, f32)> {
    use crate::channel_cmds::{Target, target_of};

    let target = target_of(p);
    let channel = matches!(target, Target::Alpha(_) | Target::QuickMask);
    let gray = is_mask_target(p) || channel || crate::color_channels::target(s, p)?.is_some();
    let id = if channel { None } else { Some(layer_id(s, p)?) };
    let brush = if gray && brush.erase { target.erase_with_background(s, brush) } else { brush };
    Ok((id, brush, num(p, "zoom").unwrap_or(1.0)))
}

/// Erasing a layer with locked transparency (e.g. the Background) can't remove opacity, so it
/// paints the background colour instead (Photoshop).
fn erase_locked(brush: &mut BrushSettings, lock: bool, bg: [f32; 4], bg_inks: Option<[f32; 4]>) {
    if brush.erase && lock {
        brush.erase = false;
        brush.color = bg;
        brush.color_cmyk = bg_inks.map(|inks| ([bg[0], bg[1], bg[2]], inks));
    }
}

/// The document's own CMYK profile (absent, built-in or not a CMYK document: `None`, the
/// default conversions), which the stroke's colour conversions must honour — the compositors
/// and composite exports enter the same scope.
pub(crate) fn doc_cmyk_space(s: &Session) -> Option<std::sync::Arc<photocraft_color::convert::CmykSpace>> {
    photocraft_color::convert::CmykSpace::for_profile(s.active().and_then(|d| d.doc.icc_profile.as_ref()))
}

/// [`stroke_with`] for another tool's stroke (the Adjustment Brush painting a mask): `brush`
/// resolved, no Auto Erase, history state `label`.
pub(super) fn stroke_into(s: &mut Session, cmd: &str, p: &Value, label: &str, brush: BrushSettings, pts: Vec<StrokePoint>) -> Result<Value> {
    stroke_with(s, cmd, p, label, brush, pts, false)
}

/// Stroke with a resolved brush onto the target layer (pixels or mask).
fn stroke_with(s: &mut Session, cmd: &str, p: &Value, label: &str, brush: BrushSettings, pts: Vec<StrokePoint>, auto_erase: bool) -> Result<Value> {
    let raw_bg = s.tools.background;
    let bg_inks = s.tools.picked_role_cmyk(1);
    let bg = crate::color_cmds::swatch_in_doc(s, raw_bg);
    let fg = brush.color;
    let symmetry = s.active().and_then(|st| st.symmetry.clone());
    let (id, brush, zoom) = stroke_target(s, p, brush)?;
    let cmyk = doc_cmyk_space(s);
    let mut auto_erase_background = None;
    // The live stroke the canvas already rendered for exactly these params: take its pixels
    // instead of rendering the whole stroke again (the hitch at pen-up).
    let live = s.live_commit.take().filter(|l| l.matches(s, cmd, p, &pts));
    let from_live = live.is_some();
    let is_bitmap_pixels = s.active().is_some_and(|st| st.doc.mode == photocraft_color::ColorMode::Bitmap)
        && crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels;
    let bitmap_fg = is_bitmap_pixels.then(|| bitmap_threshold_color(s, fg));
    let bitmap_bg = is_bitmap_pixels.then(|| bitmap_threshold_color(s, bg));
    let bitmap_raw_bg = is_bitmap_pixels.then(|| bitmap_threshold_color(s, raw_bg));
    let threshold = cmd == "paint.stroke" && threshold_mode(s, p).is_some();
    let dmg = photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || {
        s.edit(label, |doc, _| {
            if let Some(l) = live {
                let (surf, _) = crate::channel_cmds::target_surface(doc, id, p)?;
                *surf = l.surface;
                return Ok(l.bounds);
            }
            let sel = doc.selection.clone();
            let table = paint_color_table(doc, p);
            let canvas = doc.bounds();
            let (surf, lock) = crate::channel_cmds::target_surface(doc, id, p)?;
            let clip = paintable_area(canvas, surf);
            let mut brush = brush;
            if threshold {
                threshold_indexed_bitmap(&mut brush);
            }
            if let Some(c) = bitmap_fg {
                brush.color = c;
            }
            erase_locked(&mut brush, lock, bitmap_bg.unwrap_or(bg), bg_inks);
            if auto_erase {
                // A stroke in the table's colour starts on what the foreground painted as.
                let fg = bitmap_fg.unwrap_or_else(|| table.as_ref().map_or(fg, |t| table_color(t, fg)));
                // Not in #11940: Pencil Auto Erase keeps the plain background colour.
                auto_erase_background = Some(apply_auto_erase(
                    &mut brush,
                    surf,
                    pts.first(),
                    fg,
                    bitmap_raw_bg.unwrap_or(raw_bg),
                    bg_inks,
                    p.get("autoEraseBackground").and_then(Value::as_bool),
                ));
            }
            let unpainted = table.as_ref().map(|_| surf.clone());
            let damage = if let Some(axis) = &symmetry {
                let reflected = axis.reflected_passes(&pts);
                let copies: Vec<_> = reflected
                    .iter()
                    .filter(|p| crate::symmetry_cmds::SymmetryAxis::has_distinct_mirror(&pts, p))
                    .map(|p| {
                        let mut renderer = StrokeRenderer::new(&brush, Some(surf.format()), zoom).with_geometric_sampled_anchor().with_clip(clip);
                        renderer.push(p);
                        renderer.finish();
                        renderer
                    })
                    .collect();
                let pre = surf.clone();
                let mut original = StrokeRenderer::new(&brush, Some(surf.format()), zoom).with_geometric_sampled_anchor().with_clip(clip);
                original.push(&pts);
                original.finish();
                if copies.is_empty() {
                    original.composite(&pre, surf, sel.as_ref(), lock, true)
                } else {
                    original.composite_union_many(&copies, &pre, surf, sel.as_ref(), lock)
                }
            } else {
                render_stroke_clipped(surf, &brush, &pts, sel.as_ref(), lock, zoom, Some(clip))
            };
            if let (Some(table), Some(pre)) = (&table, &unpainted) {
                keep_in_color_table(table, pre, surf, damage);
            }
            Ok(damage)
        })
    })?;
    let mut r = damage_json(s, dmg);
    if from_live {
        r["fromLive"] = json!(true);
    }
    if let Some(background) = auto_erase_background {
        r["autoEraseBackground"] = json!(background);
    }
    Ok(r)
}

/// Pencil Auto Erase: a stroke that starts on a pixel of the foreground colour paints the
/// background colour instead (Photoshop). The match is exact (#11966): the foreground as the
/// layer would store it (its mode and depth) against the pixel, its alpha aside, so one level
/// off paints the foreground. In a CMYK layer a foreground picked as CMYK is probed as the inks
/// the stroke paints (#13060), not as its RGB stand-in converted back.
fn apply_auto_erase(
    brush: &mut BrushSettings,
    surf: &Surface,
    start: Option<&StrokePoint>,
    fg: [f32; 4],
    bg: [f32; 4],
    bg_inks: Option<[f32; 4]>,
    background: Option<bool>,
) -> bool {
    let background = background.unwrap_or_else(|| start.is_some_and(|point| matches_auto_erase_foreground(brush, surf, point, fg)));
    if background {
        brush.color = bg;
        brush.color_cmyk = bg_inks.map(|inks| ([bg[0], bg[1], bg[2]], inks));
    }
    background
}

fn matches_auto_erase_foreground(brush: &BrushSettings, surf: &Surface, p0: &StrokePoint, fg: [f32; 4]) -> bool {
    let c = surf.rgba(p0.x.floor() as i32, p0.y.floor() as i32);
    let format = surf.format();
    let mut px = photocraft_raster::from_rgba(&format, [fg[0], fg[1], fg[2], 1.0]);
    // The renderer's condition for painting the picked inks (`StrokeRenderer::composite`), keyed
    // on the foreground being probed.
    if let (photocraft_color::ColorMode::Cmyk, Some((rgb, inks))) = (format.mode, brush.color_cmyk)
        && rgb == [fg[0], fg[1], fg[2]]
        && let Some(channels) = px.get_mut(..4)
    {
        channels.copy_from_slice(&inks);
    }
    let mut probe = Surface::new(format);
    probe.write_pixel(0, 0, &px);
    let stored = probe.rgba(0, 0);
    // Far below one 8-bit level: only the float noise of the conversion.
    c[3] > 0.0 && (0..3).all(|i| (c[i] - stored[i]).abs() < 1e-5)
}

/// The Pencil's brush: the session brush made aliased (every pixel fully painted or untouched,
/// dabs on the pixel grid), hard and at full flow, with the options-bar mode.
fn pencil_brush(s: &Session, p: &Value) -> Result<BrushSettings> {
    use photocraft_color::{ColorMode, SampleType, convert::rgb_to_gray};

    let mut brush = pencil_shape(with_blend_mode(resolve_brush(s, p, "paint.pencil")?, p), p)?;
    let block = flag(p, "block", false);
    if block {
        brush.smoothing.enabled = false;
    }
    // A mask, an alpha channel or a single colour channel takes the colour as before.
    if is_mask_target(p) || crate::channel_cmds::is_channel_target(p) {
        return Ok(brush);
    }
    let colors = crate::color_channels::target(s, p)?;
    if colors.is_none() {
        brush.color = pencil_gray_in_doc(s, brush.color);
    } else if colors.is_some_and(|set| set.len() == 1)
        && s.active().is_some_and(|st| st.doc.mode == ColorMode::Rgb && st.doc.depth == SampleType::U8)
        && !brush.erase
        && !block
        && !flag(p, "autoErase", false)
    {
        // A single RGB8 component takes the Pencil foreground's luma. The existing channel
        // writeback keeps the other components intact.
        let [r, g, b, alpha] = brush.color;
        let gray = rgb_to_gray([r, g, b]);
        brush.color = [gray, gray, gray, alpha];
    }
    Ok(brush)
}

/// The Pencil's colour (straight RGB in the RGB working space) as a Grayscale document takes it
/// (#17559): converted through `craft-cms` (relative colorimetric, black point compensation) into
/// the document's gray, not the Rec. 601 luma sum. In 8 and 16 bit that is the document's own
/// gray profile (RGB 30,120,200 becomes 63.5 % ink, as the reference paints it); in 32 bit the
/// linear version of it, as the 32-bit document stores linear light (82.7 % ink). It is returned
/// as equal R, G and B, so the pixel conversion keeps it. Other modes, a failed conversion, and
/// Grayscale documents outside the default gray working space (not measured) keep the colour.
fn pencil_gray_in_doc(s: &Session, c: [f32; 4]) -> [f32; 4] {
    use crate::color_cmds::ColorExt;
    use photocraft_color::{ColorMode, SampleType};
    let Some(st) = s.active().filter(|st| st.doc.mode == ColorMode::Grayscale) else { return c };
    let default_gray = craft_cms::Builtin::DotGain20Compat;
    let doc_profile = crate::color_cmds::document_profile(&st.doc);
    if s.color().settings.working_gray != default_gray.id() || doc_profile.content_hash() != default_gray.profile().content_hash() {
        return c;
    }
    let dst = if st.doc.depth == SampleType::F32 { std::sync::Arc::new(craft_cms::builtin::linear_gray().clone()) } else { doc_profile };
    let opts = craft_cms::TransformOptions { intent: craft_cms::Intent::RelativeColorimetric, bpc: true, ..Default::default() };
    let Ok(t) = craft_cms::cached(&s.color().working(ColorMode::Rgb), &dst, opts) else { return c };
    let mut out = [0.0f32; 16];
    if t.eval(&[c[0], c[1], c[2]], &mut out).is_err() || !out[0].is_finite() {
        return c;
    }
    let g = out[0].clamp(0.0, 1.0);
    [g, g, g, c[3]]
}

/// The reference flat 8-bit grey level for an RGB colour painted onto a mask or channel of an 8-
/// or 16-bit RGB document (#17637): `0.30 R + 0.59 G + 0.11 B` rounded ties-to-even onto an 8-bit
/// level, so green `0,200,0` writes flat 118, blue `0,0,255` writes 28, red `255,0,0` writes 76,
/// and every neutral grey stays unchanged (and 8-bit stroke dithering preserves exact 8-bit
/// levels).
fn mask_rgb_gray(c: [f32; 4]) -> [f32; 4] {
    let level = ((0.30 * f64::from(c[0]) + 0.59 * f64::from(c[1]) + 0.11 * f64::from(c[2])) * 255.0).round_ties_even();
    let g = (level / 255.0).clamp(0.0, 1.0) as f32;
    [g, g, g, c[3]]
}

/// The Brush's colour on a mask or channel target:
/// - In an 8- or 16-bit Grayscale document (#17644), a layer mask takes the foreground's grey in
///   the document's grey space ([`pencil_gray_in_doc`]), as the reference paints it (RGB 0,200,0
///   writes 153 with the default Dot Gain 20 % profile).
/// - In an 8- or 16-bit RGB document (#17637), a non-group layer mask (pixel or adjustment layer),
///   an alpha channel, or Quick Mask takes the flat reference grey level ([`mask_rgb_gray`]).
/// - A single native RGB8 colour channel (#17643) takes that same grey; channel writeback
///   preserves every other component and alpha. Composite and multiple-component targets keep RGB.
///
/// The Eraser (it paints the background colour), smart filter masks, group masks, 32-bit
/// documents and CMYK/Lab modes (not measured) keep the colour.
fn mask_gray_in_doc(s: &Session, p: &Value, mut brush: BrushSettings) -> BrushSettings {
    use crate::channel_cmds::{Target, target_of};
    use photocraft_color::{ColorMode, SampleType};
    use photocraft_doc::LayerContent;

    if brush.erase {
        return brush;
    }
    let Some(st) = s.active() else { return brush };
    if st.doc.depth == SampleType::F32 {
        return brush;
    }
    let target = target_of(p);
    if st.doc.mode == ColorMode::Grayscale && target == Target::Mask {
        brush.color = pencil_gray_in_doc(s, brush.color);
    } else if st.doc.mode == ColorMode::Rgb {
        let measured = match target {
            Target::QuickMask => true,
            Target::Alpha(i) => st.doc.channels.get(i).is_some_and(|c| c.spot.is_none()),
            Target::Mask => layer_id(s, p).ok().and_then(|lid| st.doc.layer(lid)).is_some_and(|l| !matches!(l.content, LayerContent::Group(_))),
            // Scripted polygon fills use a separate renderer and retain their existing colour.
            Target::Pixels => {
                st.doc.depth == SampleType::U8
                    && !flag(p, "fill", false)
                    && crate::color_channels::target(s, p).ok().flatten().is_some_and(|colors| colors.len() == 1)
            }
            Target::FilterMask => false,
        };
        if measured {
            brush.color = mask_rgb_gray(brush.color);
        }
    }
    brush
}

/// `brush` with the Pencil's hard, aliased tip, or the Eraser's Block (`"block": true`).
pub(crate) fn pencil_shape(mut brush: BrushSettings, p: &Value) -> Result<BrushSettings> {
    if flag(p, "block", false) {
        return block_brush(brush, p);
    }
    brush.aliased = true;
    if num(p, "hardness").is_none() {
        brush.hardness = 1.0;
    }
    if num(p, "flow").is_none() {
        brush.flow = 1.0;
    }
    // The Pencil ignores Flow Jitter (its Brush Settings block is locked): the stroke paints
    // without it, the saved brush keeps its value for the Brush.
    brush.transfer.flow = photocraft_paint::brush::Dynamic::default();
    Ok(brush)
}

/// Edge of the Eraser's Block in screen pixels (Photoshop): constant on screen, so it covers
/// `BLOCK_SCREEN_PX / zoom` document pixels.
pub const BLOCK_SCREEN_PX: f64 = 16.0;

/// The Eraser's Block edge in document pixels at view `zoom`: `16 / zoom`, not rounded, at least
/// one pixel (a zoom that is not a positive number counts as 100 %). Each square's edges are
/// rounded on their own around the pointer ([`photocraft_paint::block_square`], #17667).
pub fn block_size(zoom: f64) -> f32 {
    let zoom = if zoom.is_finite() && zoom > 0.0 { zoom } else { 1.0 };
    (BLOCK_SCREEN_PX / zoom).clamp(1.0, f64::from(photocraft_paint::brush::MAX_BRUSH_SIZE)) as f32
}

/// The Eraser's Block mode (`"block": true`): a hard, aliased square of
/// [`BLOCK_SCREEN_PX`] screen pixels at the stroke's `"zoom"`, the screen pixels from 7 before
/// each point to 8 after it, mapped to document pixels with each edge rounded on its own
/// ([`photocraft_paint::block_square`]). Size, opacity, flow, hardness and dynamics don't apply.
/// Colour, erase, smoothing and the seed are the resolved brush's.
fn block_brush(b: BrushSettings, p: &Value) -> Result<BrushSettings> {
    let zoom = match p.get("zoom") {
        None => 1.0,
        Some(v) => v.as_f64().filter(|z| z.is_finite() && *z > 0.0).ok_or_else(|| bad("paint.pencil", "`zoom` must be a positive number"))?,
    };
    Ok(BrushSettings {
        size: block_size(zoom),
        aliased: true,
        square: true,
        pressure_size: false,
        pressure_opacity: false,
        spacing: 0.25,
        color: b.color,
        color_cmyk: b.color_cmyk,
        background: b.background,
        erase: b.erase,
        smoothing: b.smoothing,
        seed: b.seed,
        ..BrushSettings::default()
    })
}

/// Is the stroke in Photoshop's Clear painting mode (`"mode": "clear"`, #3439)? It erases with the
/// Brush's or Pencil's own brush; unlike a blend mode it is not a layer mode, so it is not a
/// [`photocraft_color::BlendMode`].
fn clear_mode(p: &Value) -> bool {
    p.get("mode").and_then(Value::as_str).is_some_and(|m| m.eq_ignore_ascii_case("clear"))
}

/// Applies the options-bar blend `mode` to a brush. `"mode"` accepts any blend-mode name
/// (normal|multiply|screen|…), or `behind` to paint beneath existing pixels, or `clear` to erase with the brush. The Eraser has no blend mode in
/// Photoshop, so it is forced to Normal.
fn with_blend_mode(mut b: BrushSettings, p: &Value) -> BrushSettings {
    b.erase |= clear_mode(p);
    if b.erase {
        b.mode = photocraft_color::BlendMode::Normal;
        b.behind = false;
    } else if p.get("mode").and_then(Value::as_str).is_some_and(|m| m.eq_ignore_ascii_case("behind")) {
        b.mode = photocraft_color::BlendMode::Normal;
        b.behind = true;
    } else if let Some(m) = p.get("mode").and_then(Value::as_str).and_then(crate::commands::parse_blend) {
        b.mode = m;
        b.behind = false;
    }
    b
}

/// [`with_blend_mode`] for the Brush: in Indexed Color, Multiply / Darken / Behind (greyed in the
/// Mode list but still settable by command, a stored brush or a preset) paint as Threshold; in
/// Bitmap, Multiply does the same (#17604). Dissolve keeps its mode, also with `behind` set.
/// `threshold` is [`threshold_mode`]. The Pencil is not measured and keeps its mode.
fn with_brush_blend_mode(b: BrushSettings, p: &Value, threshold: Option<photocraft_color::ColorMode>) -> BrushSettings {
    use photocraft_color::{BlendMode, ColorMode};

    let mut b = with_blend_mode(b, p);
    let as_threshold = !b.erase
        && match threshold {
            Some(ColorMode::Indexed) => b.mode != BlendMode::Dissolve && (b.behind || matches!(b.mode, BlendMode::Multiply | BlendMode::Darken)),
            Some(ColorMode::Bitmap) => b.mode == BlendMode::Multiply,
            _ => false,
        };
    if as_threshold {
        b.mode = BlendMode::Normal;
        b.behind = false;
    }
    b
}

/// The document's mode when `p` paints the layer pixels of an Indexed Color or Bitmap document as
/// a whole, where the Brush paints by Threshold (#17602, #17604); `None` for other modes and for a
/// mask, an alpha channel or a selection of colour channels (those are gray).
fn threshold_mode(s: &Session, p: &Value) -> Option<photocraft_color::ColorMode> {
    let mode = s.active()?.doc.mode;
    let pixels = crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels;
    let colors = matches!(crate::color_channels::target(s, p), Ok(Some(_)));
    (matches!(mode, photocraft_color::ColorMode::Indexed | photocraft_color::ColorMode::Bitmap) && pixels && !colors).then_some(mode)
}

/// When a stroke gets its first dab only although its path reaches past that dab: the distance
/// in pixels between dabs, as the paint crate steps them (`size × spacing` at the first point's
/// pressure), is longer than the whole path. A large brush with a large `spacing` does that
/// without any other sign (#8389). Returns that pitch and a warning naming it; `None` when the
/// stroke keeps its coverage or Spacing is off (dabs then follow the stroke's speed, not a pitch).
/// Whether the first dab covers the path is judged by that dab's own diameter, so a light first
/// point that shrinks a pressure-sized dab still warns.
fn spacing_warning(brush: &BrushSettings, pts: &[StrokePoint]) -> Option<(f64, String)> {
    use photocraft_paint::dynamics::{DabBuilder, StepInput, apply_pose, base_diameter};
    let brush = brush.bounded_for_render();
    let first = pts.first()?;
    if !brush.spacing_enabled {
        return None;
    }
    let first = apply_pose(&brush, *first);
    let pitch = DabBuilder::new(&brush).step_len(&first);
    let step = StepInput { point: first, direction: 0.0, initial_direction: 0.0, step: 0 };
    let diameter = base_diameter(&brush, &step).max(1.0);
    let length: f64 = pts.windows(2).map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y)).filter(|d| d.is_finite()).sum();
    (length > f64::from(diameter) / 2.0 && pitch > length).then(|| {
        let dab = if (diameter - brush.size).abs() < 0.05 { format!("size {}", brush.size) } else { format!("the first dab's {diameter:.1} px (size {} at its pressure)", brush.size) };
        let warning = format!(
            "spacing {} × {dab} puts dabs {pitch:.1} px apart, more than the {length:.1} px path, so the stroke got only its first dab; lower `spacing` for a continuous stroke",
            brush.spacing
        );
        (pitch, warning)
    })
}

/// `paint.stroke`: the Brush (and Eraser) tool. When the spacing left the stroke with its first
/// dab only, the result also has the dab `pitch` in pixels and `warnings` saying so (#8389).
pub fn paint_stroke(s: &mut Session, p: &Value) -> Result<Value> {
    let pts = parse_points(p, "paint.stroke")?;
    let brush = mask_gray_in_doc(s, p, with_brush_blend_mode(resolve_brush(s, p, "paint.stroke")?, p, threshold_mode(s, p)));
    let label = if brush.erase && !clear_mode(p) { "Eraser" } else { "Brush Tool" };
    if flag(p, "fill", false) {
        return fill_region(s, p, label, brush, pts);
    }
    let warning = spacing_warning(&brush, &pts);
    let mut r = stroke_with(s, "paint.stroke", p, label, brush, pts, false)?;
    if let Some((pitch, warning)) = warning {
        r["pitch"] = json!(pitch);
        r["warnings"] = json!([warning]);
    }
    Ok(r)
}

/// `paint.stroke {fill: true}`: fill the region enclosed by `points` (their polygon) with the
/// brush's colour and opacity, its edge anti-aliased and softened by the brush hardness, instead of
/// stamping the outline. A closed gesture then paints a filled dab, not a ring (#3659).
fn fill_region(s: &mut Session, p: &Value, label: &str, brush: BrushSettings, pts: Vec<StrokePoint>) -> Result<Value> {
    if clear_mode(p) {
        // `clear` maps onto the eraser; a clear fill would erase the region the outline encloses,
        // which a selection + delete does deliberately (#3659). Reject before the eraser check so
        // the message names the real conflict.
        return Err(bad("paint.stroke", "\"fill\" cannot be combined with \"mode\":\"clear\"; select the enclosed region and delete it instead"));
    }
    if brush.erase {
        return Err(bad("paint.stroke", "\"fill\" does not support the Eraser"));
    }
    if pts.len() < 3 {
        return Err(bad("paint.stroke", "\"fill\" needs at least three points (a closed region)"));
    }
    let (id, mut brush, _zoom) = stroke_target(s, p, brush)?;
    // Indexed and Bitmap fill by Threshold, as their strokes do: full or nothing, hard-edged, and
    // the filled pixels kept in the table (black or white in Bitmap).
    let doc_threshold = threshold_mode(s, p);
    let threshold = doc_threshold.is_some() && threshold_indexed_bitmap(&mut brush);
    if threshold && doc_threshold == Some(photocraft_color::ColorMode::Bitmap) {
        brush.color = bitmap_threshold_color(s, brush.color);
    }
    // A hard brush (hardness 1) keeps the anti-aliased polygon edge; a soft one feathers it by half
    // the brush width, the way its tip fades.
    let feather_px = ((1.0 - brush.hardness.clamp(0.0, 1.0)) * brush.size * 0.5).max(0.0);
    let (color, opacity, mode) = (brush.color, brush.opacity.clamp(0.0, 1.0), brush.mode);
    // A colour picked as CMYK fills with its inks in a CMYK target where it covers fully, as
    // Edit › Fill does (blend_color_mask blends partial coverage through the colour's RGB).
    let picked = brush.color_cmyk.filter(|(rgb, _)| *rgb == [color[0], color[1], color[2]]).map(|(_, inks)| inks);
    let cmyk = doc_cmyk_space(s);
    let dmg = photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || {
        s.edit(label, |doc, _| {
            let sel = doc.selection.clone();
            let canvas = doc.bounds();
            let table = if threshold { paint_color_table(doc, p) } else { None };
            let (surf, lock) = crate::channel_cmds::target_surface(doc, id, p)?;
            // The polygon's whole-pixel bounds, grown by the feather's reach (3σ) so a soft edge
            // fades out instead of being clipped.
            let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for sp in &pts {
                if !(sp.x.is_finite() && sp.y.is_finite()) {
                    return Err(bad("paint.stroke", "non-finite point in a fill"));
                }
                bx0 = bx0.min(sp.x);
                by0 = by0.min(sp.y);
                bx1 = bx1.max(sp.x);
                by1 = by1.max(sp.y);
            }
            let ix = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
            let reach = photocraft_algo::paint::feather_coverage_reach(feather_px);
            let pad = i32::try_from(reach).unwrap_or(i32::MAX).saturating_add(2);
            let bounds = Rect::new(
                ix(bx0.floor()).saturating_sub(pad),
                ix(by0.floor()).saturating_sub(pad),
                ix(bx1.ceil()).saturating_add(pad),
                ix(by1.ceil()).saturating_add(pad),
            )
            .intersect(&canvas);
            if bounds.is_empty() {
                return Ok(Rect::new(0, 0, 0, 0));
            }
            let (w, h) = (bounds.width() as usize, bounds.height() as usize);
            // The coverage, its feathered copy (and the blur's scratch), the selection read and
            // the mask are each a buffer over the whole region, which can be the whole canvas:
            // reserve that peak first, so a region too big for memory is an error, not an abort.
            const FILL: &str = "filling a painted region";
            let peak = w.checked_mul(h).and_then(|n| n.checked_mul(5)).ok_or_else(|| crate::allocation::error(FILL, "requested size overflowed"))?;
            drop(crate::allocation::capacity::<f32>(peak, FILL)?);
            let xy: Vec<(f32, f32)> = pts.iter().map(|sp| (sp.x as f32, sp.y as f32)).collect();
            let mut cov = photocraft_algo::selection::polygon(&xy, bounds, true);
            if feather_px > 0.01 {
                cov = photocraft_algo::paint::feather_coverage(&cov, w, h, feather_px);
            }
            if let Some(sel) = sel.as_ref() {
                let sv = crate::allocation::read_region(sel, bounds, FILL)?;
                for (c, s) in cov.iter_mut().zip(&sv) {
                    *c *= s.clamp(0.0, 1.0);
                }
            }
            if threshold {
                for c in &mut cov {
                    *c = if *c >= 0.5 { 1.0 } else { 0.0 };
                }
            }
            let coverage = photocraft_algo::selection::mask_to_surface(&cov, bounds);
            let pre = table.as_ref().map(|_| surf.clone());
            crate::pixel_fill::blend_color_mask(surf, bounds, color, picked, &coverage, mode, opacity, lock)?;
            // A blend mode the fill keeps (Difference, Screen, …) can leave the table: snap what
            // changed afterwards, as a stroke does. Locked transparency keeps each pixel's alpha,
            // as Edit › Fill does, and picks its colour from the paintable entries only: the
            // transparent entry's stored RGB is not a paint colour.
            if let (Some(table), Some(pre)) = (&table, &pre) {
                let paintable: Vec<[u8; 3]> =
                    table.colors.iter().enumerate().filter(|(i, _)| table.transparent.is_none_or(|t| usize::from(t) != *i)).map(|(_, c)| *c).collect();
                if lock && !paintable.is_empty() {
                    let paintable = photocraft_doc::ColorTable { colors: paintable, transparent: None };
                    crate::pixel_fill::keep_in_color_table(&paintable, pre, surf, bounds, true);
                } else {
                    keep_in_color_table(table, pre, surf, bounds);
                }
            }
            Ok(bounds)
        })
    })?;
    Ok(damage_json(s, dmg))
}

/// The session's offer of a finished live Brush, Eraser or Pencil stroke.
pub trait LiveStrokeExt {
    /// Offer a finished live stroke to the next command: a `paint.stroke` / `paint.pencil` whose
    /// params match it exactly takes its pixels instead of rendering the stroke again (its result
    /// then says `"fromLive": true`); any other command drops the offer. The command still runs
    /// through the normal dispatch, so authorization, the journal and history are unchanged.
    fn offer_live_stroke(&mut self, live: LiveStroke) -> Result<()>;
}

impl LiveStrokeExt for Session {
    fn offer_live_stroke(&mut self, live: LiveStroke) -> Result<()> {
        self.live_commit = Some(live.into_commit()?);
        Ok(())
    }
}

/// A `paint.stroke` rendered while it is drawn, onto a copy of the active document, so the canvas
/// shows the real dabs before the stroke commits. Committing the same params and points with
/// `"seed": live.seed` gives the same pixels.
pub struct LiveStroke {
    /// The active document with the stroke so far.
    pub doc: std::sync::Arc<photocraft_doc::Document>,
    /// Jitter seed to pass to `paint.stroke`.
    pub seed: u64,
    /// Whether Pencil Auto Erase chose the background at the start of this stroke.
    pub auto_erase_background: Option<bool>,
    cmd: String,
    renderer: StrokeRenderer,
    symmetry: Option<crate::symmetry_cmds::PaintingSymmetry>,
    mirrors: Vec<StrokeRenderer>,
    mirror_distinct: Vec<bool>,
    /// What the symmetric preview drew last, once a mirror differs from the stroke, and how many
    /// passes it merged (a mirror joining redraws every tile).
    union_live: Option<(photocraft_paint::UnionLive, usize)>,
    pre: Surface,
    colors: Option<crate::color_channels::ColorChannels>,
    sel: Option<Surface>,
    lock: bool,
    layer: Option<photocraft_doc::LayerId>,
    params: Value,
    /// Where the doc shows the stroke's end as finishing it would draw it (see `push`).
    tail: Rect,
    /// The document's CMYK profile the commit enters (`stroke_with`), so the preview shows the
    /// pixels a `paint.stroke` with `seed` will write.
    cmyk: Option<std::sync::Arc<photocraft_color::convert::CmykSpace>>,
    /// Every point rendered so far, in order.
    points: Vec<StrokePoint>,
    /// The document and revision the stroke started on.
    base: (photocraft_doc::DocId, u64),
}

pub use photocraft_engine_core::LiveCommit;

impl LiveStroke {
    /// Start from `paint.stroke` params; their `points` are rendered.
    pub fn begin(s: &Session, p: &Value) -> Result<Self> {
        Self::begin_with(s, "paint.stroke", p)
    }

    /// Start a live stroke of `cmd`: `paint.stroke` (the Brush and Eraser) or `paint.pencil`.
    /// Committing `cmd` with the same params and `"seed": live.seed` gives the same pixels.
    pub fn begin_with(s: &Session, cmd: &str, p: &Value) -> Result<Self> {
        let captured = crate::channel_cmds::inject_target(s, cmd, p.clone());
        let p = &captured;
        has_paintable(s).map_err(EngineError::Other)?;
        let pts = parse_points(p, cmd)?;
        let pencil = match cmd {
            "paint.stroke" => false,
            "paint.pencil" => true,
            other => return Err(bad(other, "live strokes are `paint.stroke` or `paint.pencil`")),
        };
        let brush =
            if pencil { pencil_brush(s, p)? } else { mask_gray_in_doc(s, p, with_brush_blend_mode(resolve_brush(s, p, cmd)?, p, threshold_mode(s, p))) };
        let (seed, fg) = (brush.seed, brush.color);
        let (layer, mut brush, zoom) = stroke_target(s, p, brush)?;
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let base = (st.doc.id, st.revision);
        let mut doc = (*st.doc).clone();
        let sel = doc.selection.clone();
        let table = paint_color_table(&doc, p);
        let is_bitmap_pixels = doc.mode == photocraft_color::ColorMode::Bitmap && crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels;
        let canvas = doc.bounds();
        let (surf, lock) = crate::channel_cmds::target_surface(&mut doc, layer, p)?;
        let clip = paintable_area(canvas, surf);
        let bg = crate::color_cmds::swatch_in_doc(s, s.tools.background);
        let bg_inks = s.tools.picked_role_cmyk(1);
        if !pencil && threshold_mode(s, p).is_some() {
            threshold_indexed_bitmap(&mut brush);
        }
        let bitmap_fg = is_bitmap_pixels.then(|| bitmap_threshold_color(s, fg));
        let bitmap_bg = is_bitmap_pixels.then(|| bitmap_threshold_color(s, bg));
        let bitmap_raw_bg = is_bitmap_pixels.then(|| bitmap_threshold_color(s, s.tools.background));
        if let Some(c) = bitmap_fg {
            brush.color = c;
        }
        erase_locked(&mut brush, lock, bitmap_bg.unwrap_or(bg), bg_inks);
        let auto_erase_background = if pencil && flag(p, "autoErase", false) {
            let fg = bitmap_fg.unwrap_or_else(|| table.as_ref().map_or(fg, |t| table_color(t, fg)));
            Some(apply_auto_erase(
                &mut brush,
                surf,
                pts.first(),
                fg,
                bitmap_raw_bg.unwrap_or(s.tools.background),
                bg_inks,
                p.get("autoEraseBackground").and_then(Value::as_bool),
            ))
        } else {
            None
        };
        let symmetry = s.active().and_then(|st| st.symmetry.clone());
        let renderer = StrokeRenderer::new(&brush, Some(surf.format()), zoom).with_clip(clip);
        let renderer = if symmetry.is_some() { renderer.with_geometric_sampled_anchor() } else { renderer };
        let mirrors: Vec<_> = (0..symmetry.as_ref().map_or(0, |s| s.mirror_count()))
            .map(|_| StrokeRenderer::new(&brush, Some(surf.format()), zoom).with_geometric_sampled_anchor().with_clip(clip))
            .collect();
        let mirror_distinct = vec![false; mirrors.len()];
        let pre = surf.clone();
        let mut live = Self {
            doc: std::sync::Arc::new(doc),
            seed,
            auto_erase_background,
            cmd: cmd.into(),
            renderer,
            symmetry,
            mirrors,
            mirror_distinct,
            union_live: None,
            pre,
            colors: crate::color_channels::target(s, p)?,
            sel,
            lock,
            layer,
            params: p.clone(),
            tail: Rect::EMPTY,
            cmyk: doc_cmyk_space(s),
            points: Vec::new(),
            base,
        };
        live.push(&pts)?;
        Ok(live)
    }

    /// The stroke as its commit would take it over (see [`LiveCommit`]).
    pub fn into_commit(mut self) -> Result<LiveCommit> {
        let bounds = self.bounds();
        let (surf, _) = crate::channel_cmds::target_surface(std::sync::Arc::make_mut(&mut self.doc), self.layer, &self.params)?;
        Ok(LiveCommit {
            mixer: None,
            cmd: self.cmd,
            base: self.base,
            params: self.params,
            seed: Some(self.seed),
            points: self.points,
            surface: surf.clone(),
            bounds,
        })
    }

    /// Everything the stroke has touched so far.
    pub fn bounds(&self) -> Rect {
        let bounds = self.renderer.bounds().union(&self.tail);
        self.mirrors.iter().zip(&self.mirror_distinct).filter(|(_, distinct)| **distinct).fold(bounds, |b, (r, _)| b.union(&r.bounds()))
    }

    /// `(brush, pointer)` document positions while smoothing holds the brush back from the
    /// pointer: the canvas draws a line between them.
    pub fn smoothing_string(&self) -> Option<([f64; 2], [f64; 2])> {
        self.renderer.smoothing_string()
    }

    /// Pulled String Mode's brush end and string length, in document units: the canvas rings the brush end with it.
    pub fn pulled_string(&self) -> Option<([f64; 2], f64)> {
        self.renderer.pulled_string()
    }

    /// Does the stroke change with time while the pointer is held still (airbrush Build-up, or
    /// smoothing still catching up)? See `photocraft_paint::dynamics::DabGenerator::wants_time`.
    pub fn wants_time(&self) -> bool {
        self.renderer.wants_time()
    }

    /// Render more points; returns the rectangle that changed. The doc shows the stroke as
    /// committing it now would: with smoothing, the brush lags behind the pointer and catches up
    /// when the stroke ends, so that catch-up tail is drawn too (and redrawn on every step), and
    /// nothing new appears on release.
    /// Invalid coordinates reject the whole batch without changing the preview.
    pub fn push(&mut self, pts: &[StrokePoint]) -> Result<Rect> {
        check_coords(pts, &self.cmd)?;
        self.points.extend_from_slice(pts);
        let cmyk = self.cmyk.clone();
        let dmg = photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || -> Result<Rect> {
            self.renderer.push(pts);
            if let Some(symmetry) = &self.symmetry {
                for ((mirror, distinct), reflected) in self.mirrors.iter_mut().zip(&mut self.mirror_distinct).zip(symmetry.reflected_passes(pts)) {
                    *distinct |= crate::symmetry_cmds::SymmetryAxis::has_distinct_mirror(pts, &reflected);
                    mirror.push(&reflected);
                }
            }
            let (surf, _) = crate::channel_cmds::target_surface(std::sync::Arc::make_mut(&mut self.doc), self.layer, &self.params)?;
            if self.mirror_distinct.iter().any(|d| *d) {
                // The stroke and its distinct mirrors composite as one stroke, as the commit
                // merges them; only the tiles that changed are redrawn.
                let old = self.tail;
                let passes = 1 + self.mirror_distinct.iter().filter(|d| **d).count();
                let (mut live, full, mut dmg) = match self.union_live.take() {
                    Some((live, merged)) => (live, merged != passes, Rect::EMPTY),
                    None => {
                        // Leaving the single-pass preview: take its smoothing tail back first.
                        if !old.is_empty() {
                            surf.write_region(old, &self.pre.read_region(old));
                        }
                        (photocraft_paint::UnionLive::default(), true, old)
                    }
                };
                let mut renderers: Vec<&mut StrokeRenderer> = std::iter::once(&mut self.renderer)
                    .chain(self.mirrors.iter_mut().zip(&self.mirror_distinct).filter(|(_, d)| **d).map(|(r, _)| r))
                    .collect();
                dmg = dmg.union(&StrokeRenderer::composite_union_live(&mut renderers, &mut live, full, &self.pre, surf, self.sel.as_ref(), self.lock));
                self.tail = old.union(&live.bounds());
                self.union_live = Some((live, passes));
                if let Some(colors) = self.colors {
                    crate::color_channels::restrict_region(&self.pre, surf, colors, dmg)?;
                }
                return Ok(dmg);
            }
            let old = std::mem::replace(&mut self.tail, Rect::EMPTY);
            let (dmg, tail) = self.renderer.composite_live(old, &self.pre, surf, self.sel.as_ref(), self.lock);
            self.tail = tail;
            if let Some(colors) = self.colors {
                crate::color_channels::restrict_region(&self.pre, surf, colors, dmg)?;
            }
            Ok(dmg)
        })?;
        // The preview shows the pixels the commit keeps (see `stroke_with`).
        if let Some(table) = paint_color_table(&self.doc, &self.params) {
            let (surf, _) = crate::channel_cmds::target_surface(std::sync::Arc::make_mut(&mut self.doc), self.layer, &self.params)?;
            keep_in_color_table(&table, &self.pre, surf, dmg);
        }
        Ok(dmg)
    }
}

fn pencil(s: &mut Session, p: &Value) -> Result<Value> {
    let pts = parse_points(p, "paint.pencil")?;
    let brush = pencil_brush(s, p)?;
    let label = if brush.erase && !clear_mode(p) { "Eraser" } else { "Pencil" };
    stroke_with(s, "paint.pencil", p, label, brush, pts, flag(p, "autoErase", false))
}

fn pct(p: &Value, k: &str, d: f32) -> f32 {
    num(p, k).unwrap_or(d).clamp(0.0, 100.0) / 100.0
}

pub mod mixer_live;
fn mixer_brush(s: &mut Session, p: &Value) -> Result<Value> {
    mixer_live::run(s, p)
}

/// `brush.mixer.load`: Load Brush fills the Mixer Brush's reservoir with the color. The next stroke
/// keeps that paint unless a different foreground is chosen first. Returns the paint the brush now
/// carries.
fn mixer_load(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "brush.mixer.load";
    let paint = match p.get("color").filter(|v| !v.is_null()) {
        None => Some(s.tools.foreground),
        Some(Value::String(h)) => crate::commands::parse_hex(h),
        Some(Value::Array(a)) => {
            let c: Option<Vec<f32>> = a.iter().map(|x| x.as_f64().filter(|x| (0.0..=1.0).contains(x)).map(|x| x as f32)).collect();
            match c.as_deref() {
                Some(&[r, g, b]) => Some([r, g, b, 1.0]),
                Some(&[r, g, b, a]) => Some([r, g, b, a]),
                _ => None,
            }
        }
        Some(_) => None,
    };
    let paint = paint.ok_or_else(|| bad(cmd, "`color` must be \"#rrggbb\" or [r, g, b, a?] in 0..1"))?;
    s.tools.mixer.load(paint);
    s.tools.mixer.color = Some(s.tools.foreground);
    Ok(serde_json::to_value(&s.tools.mixer).unwrap_or_default())
}

/// `brush.mixer.clean`: Clean Brush empties the Mixer Brush. The next stroke starts empty unless
/// a different color is chosen first. Returns the paint the brush now carries.
fn mixer_clean(s: &mut Session, _: &Value) -> Result<Value> {
    s.tools.mixer.clean();
    s.tools.mixer.color = Some(s.tools.foreground);
    Ok(serde_json::to_value(&s.tools.mixer).unwrap_or_default())
}

/// A Mixer Brush toggle command: its id and the setting it flips.
type MixerToggle = (&'static str, fn(&mut photocraft_paint::mixer::MixerSettings) -> &mut bool);

/// The Mixer Brush's options-bar switches the toggle commands flip (#11959): (command id, field).
const MIXER_TOGGLES: [MixerToggle; 3] = [
    ("brush.mixer.autoLoad", |m| &mut m.load_after_stroke),
    ("brush.mixer.autoClean", |m| &mut m.clean_after_stroke),
    ("brush.mixer.sampleAllLayers", |m| &mut m.sample_all_layers),
];

/// `brush.mixer.autoLoad`, `brush.mixer.autoClean` and `brush.mixer.sampleAllLayers`: flip the
/// Mixer Brush's Load the brush after each stroke, Clean the brush after each stroke or Sample All
/// Layers (`on` sets it instead), so Keyboard Shortcuts can give them a key. Returns the new value.
fn mixer_toggle(s: &mut Session, p: &Value, cmd: &str) -> Result<Value> {
    let field = MIXER_TOGGLES.iter().find(|(id, _)| *id == cmd).map(|(_, f)| *f).ok_or_else(|| bad(cmd, "unknown Mixer Brush switch"))?;
    let on = match p.get("on").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_bool().ok_or_else(|| bad(cmd, "`on` must be true or false"))?),
    };
    let value = field(&mut s.tools.brush.mixer);
    *value = on.unwrap_or(!*value);
    let on = *value;
    // Saved like any other brush change (the last-brush persistence watches the revision).
    s.tools.brush_changed();
    Ok(json!({ "on": on }))
}

/// `paint.mixerLoad`: ⌥-click with the Mixer Brush loads the reservoir from the canvas colour at
/// (`x`, `y`) (Photoshop's Current Brush Load), from the layers Sample All Layers names. The
/// foreground colour is left alone. Over transparency or off the canvas nothing is loaded.
fn mixer_load_pixel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "paint.mixerLoad";
    let coord = |k: &str| {
        let v = p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite());
        v.ok_or_else(|| bad(cmd, format!("`{k}` must be a finite number (document pixels)")))
    };
    let (x, y) = (coord("x")?, coord("y")?);
    let size = crate::sample_cmds::size_param(cmd, p)?;
    let which = if flag(p, "sampleAllLayers", s.tools.brush.mixer.sample_all_layers) {
        crate::sample_cmds::SampleLayers::All
    } else {
        crate::sample_cmds::SampleLayers::Current
    };
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let [r, g, b, a] = crate::sample_cmds::sample_color(&d.doc, d.active_layer, x, y, size, which);
    if a.is_nan() || a <= 0.0 {
        return Ok(json!({"loaded": false}));
    }
    let foreground = s.tools.foreground;
    s.tools.mixer.load_sampled([r, g, b, 1.0], foreground);
    Ok(json!({"loaded": true, "color": [r, g, b, 1.0]}))
}

/// `paint.colorReplacement`'s stroke and settings. The replacement colour is the brush colour
/// (the foreground unless `color` says otherwise). It paints layer pixels only: a mask, alpha
/// channel or Quick Mask `target` is refused rather than recolouring the layer instead.
fn color_replacement_setup(s: &Session, p: &Value) -> Result<(Stroke, ReplaceSettings, photocraft_doc::LayerId)> {
    let cmd = "paint.colorReplacement";
    // A mask, adjustment layer, group mask or channel target is refused first, with the
    // reference application's words (#17782), as are some but not all colour channels (#17783).
    if let Some(why) = photocraft_engine_core::hidden_target::color_replacement_target(s, p) {
        return Err(EngineError::Other(why.into()));
    }
    // The modes and depths the reference application refuses, with its words (#11923). The live
    // stroke runs this setup too, so it previews nothing in them. 32-bit Grayscale, CMYK and Lab,
    // Multichannel and Duotone weren't measured and keep painting.
    if let Some(st) = s.active() {
        use photocraft_color::{ColorMode, SampleType};
        let why = match (st.doc.mode, st.doc.depth) {
            (ColorMode::Indexed, _) => Some("it does not work with Indexed Color images (convert image to RGB Color mode to edit)."),
            (ColorMode::Bitmap, _) | (ColorMode::Grayscale, SampleType::U8 | SampleType::U16) => Some("it only works in full color modes."),
            (ColorMode::Rgb, SampleType::F32) => Some("it does not work with 32 bit per channel images (convert image to 8 or 16 bit per channel to edit)."),
            _ => None,
        };
        if let Some(why) = why {
            return Err(EngineError::Other(format!("Could not use the Color Replacement tool because {why}")));
        }
    }
    if let Some(t) = p.get("target").filter(|t| t.as_str() != Some("pixels"))
        && crate::color_channels::explicit(p, s.active().map_or(0, |st| crate::channel_cmds::color_count(&st.doc)))?.is_none()
    {
        return Err(bad(cmd, format!("Color Replacement paints layer pixels only (`target` {t} is not \"pixels\")")));
    }
    let pts = parse_points(p, cmd)?;
    let brush = resolve_brush(s, p, cmd)?;
    fn parse<T: serde::de::DeserializeOwned>(p: &Value, cmd: &str, k: &str) -> Result<Option<T>> {
        p.get(k).cloned().map(serde_json::from_value).transpose().map_err(|e| bad(cmd, format!("`{k}`: {e}")))
    }
    let rs = ReplaceSettings {
        mode: parse(p, cmd, "mode")?.unwrap_or(ReplaceMode::Color),
        sampling: parse(p, cmd, "sampling")?.unwrap_or(Sampling::Continuous),
        limits: parse(p, cmd, "limits")?.unwrap_or(Limits::Contiguous),
        // 1..100 %, as the reference's field takes it: 0 and below run as 1 (#11930).
        tolerance: pct(p, "tolerance", 30.0).max(0.01),
        // The popup's "Tolerance:" control (#17786): `penPressure` scales it by each dab's pressure.
        tolerance_control: parse(p, cmd, "toleranceControl")?.unwrap_or(ToleranceControl::Off),
        anti_alias: flag(p, "antiAlias", true),
        color: brush.color,
        // The inks the foreground was picked as, when it was picked as CMYK (the same pair a Brush
        // stroke carries, `BrushSettings::color_cmyk`): in a CMYK document the Color blend works on
        // those channels (#11918).
        color_inks: brush.color_cmyk.map(|(_, inks)| inks),
        background: s.tools.background,
    };
    let id = layer_id(s, p)?;
    Ok((Stroke { brush, points: pts }, rs, id))
}

/// The History state (and recorded step) name of a Color Replacement edit.
pub const COLOR_REPLACEMENT_STEP: &str = "Color Replacement Tool";

fn color_replacement(s: &mut Session, p: &Value) -> Result<Value> {
    let (stroke, rs, id) = color_replacement_setup(s, p)?;
    let cmyk = doc_cmyk_space(s);
    // The reference application names every click, stroke and Shift+click segment "Color
    // Replacement Tool" (#11933); the command's label is the same, so recorded actions match.
    // The dab's colour conversions run in the document's own CMYK space, as a Brush stroke's do (#11918).
    let dmg = photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || {
        s.edit(COLOR_REPLACEMENT_STEP, |doc, _| {
            let sel = doc.selection.clone();
            let lock = doc.effective_locks(id).transparency;
            let surf = paint_surface(doc, id, &json!({}))?;
            apply_color_replacement(surf, &stroke, &rs, sel.as_ref(), lock).map_err(|e| bad("paint.colorReplacement", e.to_string()))
        })
    })?;
    Ok(damage_json(s, dmg))
}

/// A `paint.colorReplacement` stroke shown while it is drawn: the same params, and the same
/// recolouring per dab as the commit, so the preview at the last point is the committed result.
pub fn live_color_replacement(s: &Session, p: &Value) -> Result<crate::retouch_cmds::LiveDab> {
    let (mut stroke, rs, id) = color_replacement_setup(s, p)?;
    let cmyk = doc_cmyk_space(s);
    // The same Anti-alias gate as the commit: only the Anti-alias-off branch of the effect reads a
    // footprint's modulation map (#13160), so only that preview pays the second rasterising pass.
    let keep_mods = !rs.anti_alias;
    // The flag decides how each footprint is rasterised, per dab, so with Anti-alias off the
    // starting points go in only after it is set: `with_effect` renders the points it is given, as
    // `live_background_eraser` arranges for its transparency lock.
    let first = if keep_mods { std::mem::take(&mut stroke.points) } else { Vec::new() };
    // The same CMYK space as the commit, so the preview's dabs recolour the same device colours.
    photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || {
        let live = crate::retouch_cmds::LiveDab::with_effect(s, "paint.colorReplacement", p, stroke, Some(id), 0, |pre| {
            Box::new(color_replacement_effect(pre.clone(), rs))
        })?;
        let live = if keep_mods {
            let mut live = live.with_footprint_mods();
            live.push(&first)?;
            live
        } else {
            live
        };
        Ok::<_, EngineError>(live)
    })?
    .with_tail_preview()
}

fn brush_json(b: &BrushSettings) -> Value {
    serde_json::to_value(b).unwrap_or(Value::Null)
}

fn presets_list(s: &mut Session, p: &Value) -> Result<Value> {
    let full = flag(p, "full", false);
    Ok(json!({
        "presets": s.tools.presets.iter().map(|pr| {
            let mut v = json!({
                "name": pr.name,
                "builtin": pr.builtin,
                "size": pr.brush.size,
                "hardness": pr.brush.hardness,
                "tip": match &*pr.brush.tip { TipShape::Round => "round", TipShape::Sampled(_) | TipShape::Stored(_) => "sampled" },
            });
            if full {
                // Full settings embed the bitmaps: load stored tips (a tip that can't be loaded
                // stays a reference to the store).
                let mut b = pr.brush.clone();
                let _ = s.load_brush_tips(&mut b);
                v["brush"] = brush_json(&b);
            }
            v
        }).collect::<Vec<_>>()
    }))
}

fn name_param(p: &Value, cmd: &str) -> Result<String> {
    p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).map(str::to_string).ok_or_else(|| bad(cmd, "missing `name`"))
}

/// Replace the preset of that name, or append it at the end of the list.
fn upsert(s: &mut Session, preset: BrushPreset) {
    match std::sync::Arc::make_mut(&mut *s.tools.presets).iter_mut().find(|x| x.name.eq_ignore_ascii_case(&preset.name)) {
        Some(x) => *x = preset,
        None => std::sync::Arc::make_mut(&mut *s.tools.presets).push(preset),
    }
    s.brush_presets_changed();
}

fn presets_save(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "brush.presets.save";
    let name = name_param(p, cmd)?;
    let mut brush = match p.get("brush").filter(|v| v.is_object()) {
        Some(patch) => merge_brush(&s.tools.brush, patch, cmd)?,
        None => (*s.tools.brush).clone(),
    };
    // The New Brush Preset dialog's boxes; without them the preset captures what it always did.
    let captures = PresetCaptures { size: flag(p, "captureSize", true), tool_settings: flag(p, "toolSettings", true), color: flag(p, "color", false) };
    if captures.color {
        brush.color = s.tools.foreground;
    }
    upsert(s, BrushPreset { name: name.clone(), brush, builtin: false, group: String::new(), folder: Vec::new(), captures });
    // The saved brush is the current brush now (Photoshop selects the brush it just saved).
    s.tools.current_preset = Some(name.clone());
    s.tools.brush_changed();
    Ok(json!({ "name": name, "count": s.tools.presets.len() }))
}

fn presets_delete(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "brush.presets.delete";
    let name = name_param(p, cmd)?;
    let before = s.tools.presets.len();
    std::sync::Arc::make_mut(&mut *s.tools.presets).retain(|x| !x.name.eq_ignore_ascii_case(&name));
    if s.tools.presets.len() == before {
        return Err(bad(cmd, format!("no brush preset named `{name}`")));
    }
    forget_deleted_preset(s, &name);
    Ok(json!({ "count": s.tools.presets.len() }))
}

/// Overwrite an existing preset with the current brush (or the current brush plus a `brush`
/// patch), in place: no new preset, the position, name and group stay. The preset defaults to the
/// one the current brush was picked from. A built-in that is updated becomes the user's preset
/// (built-ins regenerate with their factory settings).
fn presets_update(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "brush.presets.update";
    let name = match p.get("name").filter(|v| !v.is_null()) {
        Some(_) => name_param(p, cmd)?,
        None => s.tools.current_preset.clone().ok_or_else(|| bad(cmd, "the current brush was not picked from a preset"))?,
    };
    let brush = match p.get("brush").filter(|v| v.is_object()) {
        Some(patch) => merge_brush(&s.tools.brush, patch, cmd)?,
        None => (*s.tools.brush).clone(),
    };
    let pr = std::sync::Arc::make_mut(&mut *s.tools.presets)
        .iter_mut()
        .find(|x| x.name.eq_ignore_ascii_case(&name))
        .ok_or_else(|| bad(cmd, format!("no brush preset named `{name}`")))?;
    pr.brush = brush;
    pr.builtin = false;
    let (name, group) = (pr.name.clone(), pr.group.clone());
    s.brush_presets_changed();
    Ok(json!({ "name": name, "group": group }))
}

/// Mark a preset as the one the current brush was picked from. The tip grids' click copies only
/// the tip fields (the rest of the brush stays), so the engine cannot infer the preset from the
/// brush: the UI names it. Selection is by identity, so look-alike duplicates stay distinct.
fn presets_set_current(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "brush.presets.setCurrent";
    let name = name_param(p, cmd)?;
    if !s.tools.presets.iter().any(|x| x.name.eq_ignore_ascii_case(&name)) {
        return Err(bad(cmd, format!("no brush preset named `{name}`")));
    }
    s.tools.current_preset = Some(name.clone());
    s.tools.brush_changed();
    Ok(json!({ "name": name }))
}

fn has_selection_and_pixels(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document")?;
    if crate::pattern_cmds::layer_mask_targeted(s) {
        return Err("a layer mask is the target".into());
    }
    // The area the command reads (selection, else canvas) is limited, not just the painted
    // extent, like Photoshop (#14275).
    let area = d.doc.selection.as_ref().map_or_else(|| d.doc.bounds(), |sel| sel.content_bounds().intersect(&d.doc.bounds()));
    if area.width().max(area.height()) > MAX_DEFINED_TIP {
        return Err(format!("the area is larger than {MAX_DEFINED_TIP} px"));
    }
    Ok(())
}

fn define_from_selection(s: &mut Session, p: &Value) -> Result<Value> {
    define_from_selection_with_renderer(s, p, |doc, area, sink| photocraft_compose::try_render_bands(doc, area, 0, sink))
}

fn define_from_selection_with_renderer(
    s: &mut Session,
    p: &Value,
    render: impl FnOnce(
        &photocraft_doc::Document,
        photocraft_geom::Rect,
        &mut dyn FnMut(photocraft_compose::Buffer) -> Result<()>,
    ) -> std::result::Result<(), photocraft_compose::RenderBandsError<EngineError>>,
) -> Result<Value> {
    use crate::color_cmds::ColorExt;
    use photocraft_color::ColorMode;

    let cmd = "brush.defineFromSelection";
    let name = name_param(p, cmd)?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let sel = d.doc.selection.as_ref();
    let area = sel.map_or_else(|| d.doc.bounds(), |sel| sel.content_bounds().intersect(&d.doc.bounds()));
    if area.is_empty() {
        return Err(bad(cmd, "the selection is empty"));
    }
    // Paint amount = darkness × alpha × selection (black = full paint, like Photoshop).
    let (w, h) = (area.width() as usize, area.height() as usize);
    // The sampled tip is one f32 buffer over the source area; a large area must fail
    // gracefully instead of aborting the process on allocation, so reserve it fallibly. The
    // multiply is checked too: on a 32-bit target (wasm32) it can overflow where the rest of
    // this command is already fallible.
    let len = w.checked_mul(h).ok_or_else(|| crate::allocation::error("defining a brush from the selection", "requested size overflowed"))?;
    // Sparse canvases can span huge areas. Density and selection remain live while the
    // compositor holds one RGBA band, not a full-canvas RGBA plane; account for that
    // actual maximum band before allocating any sampling buffers.
    let mask_bytes = sel.map_or(0, |sel| (sel.channels() as u64).saturating_mul(4));
    let band_rows = area.height().min(photocraft_compose::band_rows_for(area.width(), 0) as u32);
    let band_bytes = u64::from(area.width()).saturating_mul(u64::from(band_rows)).saturating_mul(16);
    let dense_bytes = (len as u64).saturating_mul(4u64.saturating_add(mask_bytes)).saturating_add(band_bytes);
    if dense_bytes > crate::allocation::MAX_DENSE_BYTES {
        return Err(EngineError::Other(format!(
            "defining a brush from the selection would need {} MB of working memory for a {} x {} px area (limit {} MB); the document was not changed",
            dense_bytes >> 20,
            area.width(),
            area.height(),
            crate::allocation::MAX_DENSE_BYTES >> 20
        )));
    }
    let mut v = crate::allocation::filled(len, 0.0, "defining a brush from the selection")?;
    let sc = sel.map_or(1, |sel| sel.channels());
    // A selection mask, when present, is a second buffer of the same size; it must fail gracefully too
    // (review of #5469), so read it through the fallible allocator.
    let sv = sel.map(|sel| crate::allocation::read_region(sel, area, "defining a brush from the selection")).transpose()?;
    // The compositor keeps RGB document encoding; other document models produce
    // the existing RGB numeric view (including the document-profile CMYK conversion).
    let source = if d.doc.mode == ColorMode::Rgb {
        crate::color_cmds::document_profile(&d.doc)
    } else {
        crate::color_cmds::working_profile(photocraft_color::ColorMode::Rgb)
    };
    // RGB captures use Image > Mode > Grayscale's working space and conversion settings.
    // Other colour models still arrive in the compositor's existing RGB view.
    let (destination, intent, bpc) = if d.doc.mode == ColorMode::Rgb {
        (s.color().working(ColorMode::Grayscale), s.color().settings.intent(), s.color().settings.bpc)
    } else {
        (std::sync::Arc::new(craft_cms::Builtin::SGray.profile().clone()), craft_cms::Intent::RelativeColorimetric, true)
    };
    let options = craft_cms::TransformOptions { intent, bpc, ..Default::default() };
    let gray = craft_cms::cached(&source, &destination, options).map_err(|e| bad(cmd, format!("cannot convert brush source to gray: {e}")))?;
    let mut converted = [0.0f32; 16];
    // Keep the allocation boundary fallible before entering compositor-owned scratch storage.
    crate::allocation::checkpoint("defining a brush from the selection")?;
    let rendered = render(&d.doc, area, &mut |band| -> Result<()> {
        for (row, pixels) in band.px.chunks_exact(w).enumerate() {
            let y = (band.rect.y0 - area.y0) as usize + row;
            for (x, c) in pixels.iter().enumerate() {
                let selected = sv.as_ref().map_or(1.0, |sv| sv[(y * w + x) * sc]);
                // Known-zero contributions leave the freshly zeroed density alone.
                if selected == 0.0 {
                    continue;
                }
                if c[3] == 0.0 {
                    continue;
                }
                // A sampled profile curve can clamp infinity to a finite endpoint;
                // reject contributing invalid source values before the CMS can hide them.
                if c.iter().any(|channel| !channel.is_finite()) {
                    return Err(bad(cmd, "brush source contains a non-finite colour channel"));
                }
                // Composite over white before the nonlinear gray conversion. The
                // selection scales the resulting density once; alpha is already in it.
                let over_white = [c[0], c[1], c[2]].map(|channel| channel * c[3] + (1.0 - c[3]));
                let value = if d.doc.mode == ColorMode::Grayscale {
                    // The native gray channel already defines density, regardless of its ICC curve.
                    over_white[0]
                } else {
                    gray.eval(&over_white, &mut converted).map_err(|e| bad(cmd, format!("cannot convert brush source to gray: {e}")))?;
                    converted[0]
                };
                if !value.is_finite() {
                    return Err(bad(cmd, "brush source converted to a non-finite gray value"));
                }
                v[y * w + x] = ((1.0 - value) * selected).clamp(0.0, 1.0);
            }
        }
        Ok(())
    });
    match rendered {
        Ok(()) => {}
        Err(photocraft_compose::RenderBandsError::Sink(error)) => return Err(error),
        Err(photocraft_compose::RenderBandsError::Allocation(error)) => {
            return Err(crate::allocation::error("defining a brush from the selection", &error.to_string()));
        }
    }
    let (brush, tw, th) = sampled_brush(cmd, &v, w, h)?;
    upsert(s, BrushPreset { name: name.clone(), brush: brush.clone(), builtin: false, group: String::new(), folder: Vec::new(), captures: Default::default() });
    *s.tools.brush = brush;
    s.tools.current_preset = Some(name.clone());
    s.tools.brush_changed();
    Ok(json!({ "name": name, "width": tw, "height": th }))
}

pub(crate) fn set_brush(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "tools.setBrush";
    let mut b = (*s.tools.brush).clone();
    let mut picked = None;
    let mut picked_color = None;
    if let Some(name) = p.get("preset").and_then(Value::as_str) {
        let preset = find_preset(s, name, cmd)?;
        b = preset.picked_over(&s.tools.brush);
        picked_color = preset.captures.color.then_some(preset.brush.color);
        picked = Some(name.to_string());
    }
    let reset = flag(p, "reset", false);
    let allow_zero_opacity = flag(p, "allowZeroOpacity", false);
    // Only a call that brings an opacity (its own, or a picked preset's) is floored: a stored 0 %
    // from the HUD drag survives an unrelated edit such as a size or Flow change (#17618).
    let brings_opacity = p.get("preset").is_some() || p.get("opacity").is_some() || p.get("brush").and_then(|i| i.get("opacity")).is_some();
    if reset {
        b = BrushSettings::default();
    }
    let mut patch = p.clone();
    if let Some(o) = patch.as_object_mut() {
        for k in ["preset", "reset", "coalesce", "allowZeroOpacity"] {
            o.remove(k);
        }
        if let Some(inner) = o.remove("brush") {
            let tmp = merge_brush(&b, &inner, cmd)?;
            // Before the second merge: a non-finite value would serialise as `null` there and be
            // reported as a type error instead of naming the value (#977).
            validate_brush(&tmp, cmd)?;
            b = tmp;
        }
    }
    b = merge_brush(&b, &patch, cmd)?;
    validate_brush(&b, cmd)?;
    // The painting tools' Opacity takes 1-100 %, as in Photoshop: a 0 % brush paints nothing (#11812).
    // The on-canvas HUD opacity drag is allowed to reach 0 % (#17618).
    if brings_opacity && !allow_zero_opacity {
        b.opacity = b.opacity.max(0.01);
    }
    // Loading a stored tip can fail. Finish preparing the brush before changing its identity or
    // foreground colour, so a failed pick leaves the entire current brush state intact.
    s.load_brush_tips(&mut b).map_err(|e| bad(cmd, e))?;
    // The picked preset stays "the current brush" across later edits, so `brush.presets.update`
    // knows what to overwrite. Only once the brush is accepted: a failed call leaves no state
    // behind (a `reset` wins over a `preset`, as it replaces the whole brush).
    if reset {
        s.tools.current_preset = None;
    } else if let Some(name) = picked {
        s.tools.current_preset = Some(name);
        // A preset saved with Include Color brings its colour as the foreground (Photoshop).
        if let Some(c) = picked_color {
            s.tools.foreground = c;
        }
    }
    let mut before = std::mem::replace(&mut *s.tools.brush, b);
    // A brush the call built anew holds a new tip source: when the tip is the one it had, it keeps its revision, so the
    // views that show the tip replay. A stored tip's equality ignores whether its full bitmap is loaded, so a tip that
    // loaded only now keeps the new value: swapping the old one back would drop the bitmap (#16252).
    if s.tools.brush.tip == before.tip && s.tools.brush.tip.is_loaded() == before.tip.is_loaded() {
        std::mem::swap(&mut s.tools.brush.tip, &mut before.tip);
    }
    // A coalesced gesture (one slider drag) journals as one call: remember the brush it started from.
    let key = p.get("coalesce").and_then(Value::as_str).filter(|_| p.get("preset").is_none() && p.get("reset").is_none());
    let continuing = |s: &Session, k: &str| {
        s.tools.brush_gesture.as_ref().is_some_and(|(g, _)| g == k)
            && s.journal.last().is_some_and(|(id, lp)| id == cmd && lp.get("coalesce").and_then(Value::as_str) == Some(k))
    };
    match key {
        Some(k) if continuing(s, k) => {}
        Some(k) => s.tools.brush_gesture = Some((k.to_string(), before)),
        None => s.tools.brush_gesture = None,
    }
    // The one accepted brush change everyone (UI sliders, control channel, presets) lands here.
    s.tools.brush_changed();
    Ok(brush_json(&s.tools.brush))
}

/// Remember the current brush in `Preferences::last_brush` (see [`remembered_brush`]). Called
/// every frame while the pointer is up, so it is change-driven: `ToolState::brush_rev` is compared
/// with the revision already saved and an unchanged brush clones and serialises nothing.
pub fn remember_brush(s: &mut Session) {
    if s.tools.brush_rev == s.tools.brush_saved_rev {
        return;
    }
    let Some(now) = remembered_brush(s) else { return };
    if s.prefs().last_brush != now {
        s.prefs.edit(|p| p.last_brush = now);
    }
    s.tools.brush_saved_rev = s.tools.brush_rev;
}

/// The current brush as JSON for `Preferences::last_brush`: settings plus tip references, no full
/// bitmap. `None` while a sampled bitmap too big to embed is current (only before the store
/// externalizes it; see [`ref_tip`]), so the previous remembered brush stands.
fn remembered_brush(s: &Session) -> Option<Value> {
    Some(json!({ "preset": s.tools.current_preset.clone(), "brush": remembered_settings(&s.tools.brush)? }))
}

/// A brush as JSON for the preferences (the last brush, each painting tool's own brush): its
/// settings with stored tips as references, never their full bitmaps. `None` while a sampled
/// bitmap too big to embed is in it (only before the preset store externalizes it).
pub fn remembered_settings(b: &BrushSettings) -> Option<Value> {
    let (tip, dual, pattern) = (ref_tip(&b.tip)?, ref_tip(&b.dual_brush.tip)?, ref_pattern(&b.texture.pattern)?);
    let mut c = b.clone();
    (c.tip, c.dual_brush.tip, c.texture.pattern) = (tip.into(), dual, pattern);
    serde_json::to_value(&c).ok()
}

/// A brush remembered by [`remembered_settings`], read back at launch: `None` when the value is
/// not a brush or fails the checks `tools.setBrush` makes (a size or scatter out of range). The
/// options-bar values are clamped to the ranges their controls allow (size 1..max px; opacity
/// 1..100 %; hardness, flow and smoothing 0..100 %), and stored tips load when the store is attached (else
/// they paint with their previews until `PresetStoreExt::attach_preset_store`).
pub fn restored_settings(s: &Session, v: &Value) -> Option<BrushSettings> {
    if !v.is_object() {
        return None;
    }
    let mut b = merge_brush(&BrushSettings::default(), v, "brush.restore").ok()?;
    validate_brush(&b, "brush.restore").ok()?;
    b.size = b.size.clamp(1.0, photocraft_paint::MAX_BRUSH_SIZE);
    for f in [&mut b.hardness, &mut b.opacity, &mut b.flow, &mut b.smoothing.amount] {
        *f = if f.is_nan() { 1.0 } else { f.clamp(0.0, 1.0) };
    }
    // Opacity takes 1-100 %, as `tools.setBrush` floors it: a brush remembered at 0 % (saved
    // before that floor) would show 1 % but paint nothing (#11812).
    b.opacity = b.opacity.max(0.01);
    let _ = s.load_brush_tips(&mut b);
    Some(b)
}

/// Restore `Preferences::last_brush` into the session at launch (a missing or malformed value
/// keeps the default brush). Stored tips load when the preset store attaches.
pub fn restore_brush(s: &mut Session) {
    let v = s.prefs().last_brush.clone();
    let Some(b) = v.get("brush").and_then(|b| restored_settings(s, b)) else { return };
    *s.tools.brush = b;
    s.tools.current_preset = v.get("preset").and_then(Value::as_str).map(str::to_string);
    // What was just restored is exactly what the preferences hold: nothing new to write.
    s.tools.brush_saved_rev = s.tools.brush_rev;
}

/// A tip for remembering: a loaded stored tip drops its full bitmap (it serialises as a reference
/// then); a sampled bitmap bigger than a preview would enter the prefs document whole.
fn ref_tip(t: &TipShape) -> Option<TipShape> {
    match t {
        TipShape::Stored(r) if r.full.is_some() => Some(TipShape::Stored(StoredTile { full: None, ..r.clone() })),
        TipShape::Sampled(g) if g.width > PREVIEW_SIDE || g.height > PREVIEW_SIDE => None,
        t => Some(t.clone()),
    }
}

fn ref_pattern(p: &Pattern) -> Option<Pattern> {
    match p {
        Pattern::Stored(r) if r.full.is_some() => Some(Pattern::Stored(StoredTile { full: None, ..r.clone() })),
        Pattern::Tile(g) if g.width > PREVIEW_SIDE || g.height > PREVIEW_SIDE => None,
        p => Some(p.clone()),
    }
}

/// The brush as JSON with the bitmaps (sampled tips, pattern tiles) that `skip` names replaced by
/// placeholders: they can be megabytes of base64, and skipped ones are equal on both sides.
fn light_json(b: &BrushSettings, skip: (bool, bool, bool)) -> Value {
    let mut c = b.clone();
    if skip.0 {
        c.tip = TipShape::Round.into();
    }
    if skip.1 {
        c.dual_brush.tip = TipShape::Round;
    }
    if skip.2 {
        c.texture.pattern = photocraft_paint::Pattern::default();
    }
    serde_json::to_value(&c).unwrap_or(Value::Null)
}

/// Fields of `new` that differ from `old`, nested objects diffed key by key: the minimal
/// `tools.setBrush` `brush` patch that turns `old` into `new` (`{}` when nothing changed).
pub fn brush_patch(old: &BrushSettings, new: &BrushSettings) -> Value {
    let skip = (old.tip == new.tip, old.dual_brush.tip == new.dual_brush.tip, old.texture.pattern == new.texture.pattern);
    fn diff(a: &Value, b: &Value) -> Option<Value> {
        match (a, b) {
            (Value::Object(ao), Value::Object(bo)) => {
                let mut out = serde_json::Map::new();
                for (k, bv) in bo {
                    match ao.get(k) {
                        Some(av) => {
                            if let Some(d) = diff(av, bv) {
                                out.insert(k.clone(), d);
                            }
                        }
                        None => {
                            out.insert(k.clone(), bv.clone());
                        }
                    }
                }
                (!out.is_empty()).then_some(Value::Object(out))
            }
            // Enums with payloads (tips, patterns) are replaced whole.
            _ => (a != b).then(|| b.clone()),
        }
    }
    let mut patch = diff(&light_json(old, skip), &light_json(new, skip)).unwrap_or_else(|| json!({}));
    // This readback is derived from the axis flags. Sending it alongside a
    // one-axis delta would also overwrite the other axis through the legacy alias.
    if let Some(pose) = patch.get_mut("pose").and_then(Value::as_object_mut) {
        pose.remove("overrideTilt");
    }
    patch
}

/// Journal hook ([`Session::execute`]): consecutive `tools.setBrush` calls with the same
/// `coalesce` key (one drag in the options bar or the Brush Settings panel) are one journal
/// entry, the patch from the brush before the gesture to the brush now. Returns true when the
/// call was folded into the previous entry.
pub fn coalesce_journal(s: &mut Session, id: &str, params: &Value) -> bool {
    if id != "tools.setBrush" {
        return false;
    }
    let Some(key) = params.get("coalesce").and_then(Value::as_str) else { return false };
    let Some((gk, start)) = s.tools.brush_gesture.as_ref() else { return false };
    if gk != key {
        return false;
    }
    let patch = brush_patch(start, &s.tools.brush);
    match s.journal.last_mut() {
        Some((last, lp)) if last == id && lp.get("coalesce").and_then(Value::as_str) == Some(key) => {
            let mut folded = json!({ "brush": patch, "coalesce": key });
            // A drag that ended at 0 % opacity (#17618) must replay to 0 %, not to the 1 % floor.
            if folded["brush"].get("opacity").is_some() && s.tools.brush.opacity < 0.01 {
                folded["allowZeroOpacity"] = json!(true);
            }
            *lp = folded;
            true
        }
        _ => false,
    }
}

macro_rules! spec {
    ($id:literal, $label:literal, $params:literal, $en:expr, $run:expr, $journal:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, run: $run, journal: $journal }
    };
}

/// Brush command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "brush.mixer.sample",
            "Sample Mixer Brush",
            r#"{"points":[[x,y,pressure?,tiltX?,tiltY?,rotation?]],"sampleAllLayers":bool=brush setting,"size":px?,"target":"pixels"|"mask"|"quickMask"|{"channel":i}}"#,
            |s| s.active().map(|_| ()).ok_or_else(|| "no document".into()),
            mixer_live::sample,
            true
        ),
        spec!(
            "paint.pencil",
            "Pencil",
            r##"{"points":[[x,y,pressure?,tiltX?,tiltY?,rotation?,timeMs?,wheel?],…],"brush":{…}?,"preset":name?,"size":0.5..5000 px?,"opacity":0..1?,"color":"#rrggbb"?=foreground,"mode":"normal|multiply|screen|…|behind (paints beneath existing pixels)|clear (erases with this brush)"="normal","erase":bool?,"block":bool=false (a hard 16×16 screen-px square, 16/zoom doc px, from 7 screen px before each point to 9 after, each edge rounded; size, opacity, flow, hardness and dynamics ignored: the Eraser's Block mode),"zoom":view zoom=1,"autoErase":bool=false,"autoEraseBackground":bool? (reuse an Auto Erase choice from an earlier segment),"seed":u64?,"target":"pixels"|"mask"|"filterMask"|"quickMask"|{"channel":i}=Channels panel target}"##,
            has_paintable,
            pencil,
            true
        ),
        spec!(
            "paint.mixerBrush",
            "Mixer Brush",
            r##"{"points":[…] (long segments are interpolated),"brush":{…}?,"preset":name?,"size":0.5..5000 px?,"wet":0..100=brush.mixer.wet,"load":0..100=brush.mixer.load,"mix":0..100=brush.mixer.mix,"flow":0..100=brush.mixer.flow,"color":"#rrggbb"?=foreground,"sampleAllLayers":bool=brush.mixer.sampleAllLayers,"cleanAfterStroke":bool=brush.mixer.cleanAfterStroke,"loadAfterStroke":bool=brush.mixer.loadAfterStroke,"seed":u64?,"mixerState":{reservoir,amount,pickup,spatial,color} (optional captured replay state; spatial is null or 4096 RGBA colors)}"##,
            mixer_live::accepts_stroke_context,
            mixer_brush,
            true
        ),
        spec!("brush.mixer.load", "Load Mixer Brush", r##"{"color":"#rrggbb"|[r,g,b,a?] 0..1?=foreground}"##, always, mixer_load, true),
        spec!("brush.mixer.clean", "Clean Mixer Brush", "{}", always, mixer_clean, true),
        spec!(
            "brush.mixer.autoLoad",
            "Mixer Brush Auto-Load",
            r#"{"on":bool? (none: toggle)} → {"on":bool} (the Mixer Brush's Load the brush after each stroke)"#,
            always,
            |s, p| mixer_toggle(s, p, "brush.mixer.autoLoad"),
            true
        ),
        spec!(
            "brush.mixer.autoClean",
            "Mixer Brush Auto-Clean",
            r#"{"on":bool? (none: toggle)} → {"on":bool} (the Mixer Brush's Clean the brush after each stroke)"#,
            always,
            |s, p| mixer_toggle(s, p, "brush.mixer.autoClean"),
            true
        ),
        spec!(
            "brush.mixer.sampleAllLayers",
            "Mixer Brush Sample All Layers",
            r#"{"on":bool? (none: toggle)} → {"on":bool} (the Mixer Brush's Sample All Layers)"#,
            always,
            |s, p| mixer_toggle(s, p, "brush.mixer.sampleAllLayers"),
            true
        ),
        spec!(
            "paint.mixerLoad",
            "Load Mixer Brush",
            r##"{"x":px,"y":px,"size":"point"|1|3|5|11|31|51|101=1,"sampleAllLayers":bool=brush.mixer.sampleAllLayers} → {"loaded":bool,"color"?:[r,g,b,a]} (loads the Mixer Brush reservoir from the canvas colour there, as ⌥-click does; the foreground colour is unchanged; the next strokes keep that load while the foreground stays as it is)"##,
            has_paintable,
            mixer_load_pixel,
            true
        ),
        spec!(
            "paint.colorReplacement",
            "Color Replacement Tool",
            r##"{"points":[…],"brush":{…}?,"size":px?,"mode":"hue|saturation|color|luminosity"="color","sampling":"continuous|once|backgroundSwatch"="continuous","limits":"contiguous|discontiguous|findEdges"="contiguous","tolerance":1..100=30,"toleranceControl":"off|penPressure|stylusWheel"="off" (penPressure: each dab uses tolerance x its pen pressure),"antiAlias":bool=true,"color":"#rrggbb"?=foreground,"target":"pixels"="pixels","seed":u64?}"##,
            crate::cmd::has_paintable,
            color_replacement,
            true
        ),
        spec!("brush.presets.list", "List Brush Presets", r##"{"full":bool=false}"##, always, presets_list, false),
        spec!(
            "brush.presets.save",
            "Save Brush Preset",
            r##"{"name":string,"brush":{…BrushSettings}?=current brush,"captureSize":bool=true (false: picking it keeps the tool's size),"toolSettings":bool=true (false: picking it keeps the tool's mode, opacity, flow and pressure buttons),"color":bool=false (picking it sets the foreground to the current foreground)}"##,
            always,
            presets_save,
            true
        ),
        spec!(
            "brush.presets.update",
            "Update Brush Preset",
            r##"{"name":string?=the preset the current brush was picked from,"brush":{…BrushSettings}?=current brush}"##,
            always,
            presets_update,
            true
        ),
        spec!("brush.presets.delete", "Delete Brush Preset", r##"{"name":string}"##, always, presets_delete, true),
        spec!("brush.presets.setCurrent", "Set Current Brush Preset", r##"{"name":string}"##, always, presets_set_current, true),
        spec!("brush.defineFromSelection", "Define Brush Preset…", r##"{"name":string}"##, has_selection_and_pixels, define_from_selection, true),
        spec!("brush.get", "Get Brush", "{}", always, |s, _| Ok(brush_json(&s.tools.brush)), false),
        spec!(
            "tools.setBrush",
            "Set Brush",
            r##"{"preset":name?,"reset":bool?,…BrushSettings fields (camelCase, deep-merged; pose.overrideTiltX/Y:bool; pose.overrideTilt:legacy combined alias; opacity floors at 0.01)}"##,
            always,
            set_brush,
            true
        ),
    ]
}

/// Indexed Color and Bitmap paint with a 50 % opacity threshold: at or above, full paint with a hard
/// tip (flow and softness ignored); below, nothing. Dissolve keeps scattering by opacity and hardness (#17602).
/// For the targets [`threshold_mode`] names; returns whether the threshold applies.
fn threshold_indexed_bitmap(brush: &mut BrushSettings) -> bool {
    if brush.mode == photocraft_color::BlendMode::Dissolve || brush.erase {
        return false;
    }
    if brush.opacity < 0.5 {
        brush.opacity = 0.0;
        brush.flow = 0.0;
    } else {
        brush.opacity = 1.0;
        brush.flow = 1.0;
    }
    brush.hardness = 1.0;
    true
}

/// Threshold an RGB brush colour to pure black or pure white for a Bitmap document (#17601):
/// converts from the session's RGB working space to its Gray working space (relative colorimetric
/// with black point compensation), returning black when K >= 50 % and white otherwise.
/// For the default Dot Gain 20 % working gray, a 50 % dot gains 20 % to 70 % ink (linear
/// reflectance Y = 0.30); comparing in linear gray avoids the 0.001 midpoint drift of
/// `DotGain20Compat`'s single-gamma 1.732 fit (`0.5^1.732 = 0.30103`, which flips 149/255).
fn bitmap_threshold_color(s: &Session, c: [f32; 4]) -> [f32; 4] {
    use crate::color_cmds::ColorExt;
    use photocraft_color::ColorMode;
    let opts = craft_cms::TransformOptions { intent: craft_cms::Intent::RelativeColorimetric, bpc: true, ..Default::default() };
    let dot_gain_20 = s.color().settings.working_gray == craft_cms::Builtin::DotGain20Compat.id();
    let (dst, cutoff) =
        if dot_gain_20 { (std::sync::Arc::new(craft_cms::builtin::linear_gray().clone()), 0.30) } else { (s.color().working(ColorMode::Grayscale), 0.5) };
    let gray = craft_cms::cached(&s.color().working(ColorMode::Rgb), &dst, opts)
        .ok()
        .and_then(|t| {
            let mut out = [0.0f32; 16];
            (t.eval(&[c[0], c[1], c[2]], &mut out).is_ok() && out[0].is_finite()).then(|| out[0].clamp(0.0, 1.0))
        })
        .unwrap_or_else(|| photocraft_color::convert::rgb_to_gray([c[0], c[1], c[2]]));
    let bw = if gray <= cutoff { 0.0 } else { 1.0 };
    [bw, bw, bw, c[3]]
}

/// The colour table painting on `p`'s target must stay inside: an Indexed Color document's, or
/// pure black/white for a Bitmap document (#17601), when the target is layer pixels (masks and
/// channels are gray, not indexed or bitmap).
fn paint_color_table(doc: &photocraft_doc::Document, p: &Value) -> Option<photocraft_doc::ColorTable> {
    let pixels = crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels;
    if !pixels {
        return None;
    }
    match doc.mode {
        photocraft_color::ColorMode::Indexed => doc.color_table.clone(),
        photocraft_color::ColorMode::Bitmap => Some(photocraft_doc::ColorTable { colors: vec![[0, 0, 0], [255, 255, 255]], transparent: None }),
        _ => None,
    }
}

/// The colour `c` paints as in a document with `table` (see [`keep_in_color_table`]).
fn table_color(table: &photocraft_doc::ColorTable, c: [f32; 4]) -> [f32; 4] {
    let mut px = [c];
    if !table.colors.is_empty() {
        // The transparent slot's stored RGB is not a paint colour. Keep the other entries in
        // table order for nearest-colour ties; the quantizer's returned indices are unused.
        let colors: std::borrow::Cow<'_, [[u8; 3]]> = match table.transparent {
            Some(index) => std::borrow::Cow::Owned(table.colors.iter().enumerate().filter_map(|(i, c)| (i != usize::from(index)).then_some(*c)).collect()),
            None => std::borrow::Cow::Borrowed(&table.colors),
        };
        if colors.is_empty() {
            return [0.0; 4];
        }
        photocraft_algo::quantize::quantize(&mut px, 1, &colors, photocraft_algo::quantize::Dither::None, 0.0, table.transparent.map(usize::from));
    }
    let [c] = px;
    c
}

/// Map the pixels of `r` that the stroke changed (they differ from `pre`) to their nearest
/// colour-table entry, as the Indexed Color conversion does with no dither, so painting never
/// leaves the table (#8669). One tile at a time: a long stroke's bounds can span the canvas.
pub(crate) fn keep_in_color_table(table: &photocraft_doc::ColorTable, pre: &Surface, surf: &mut Surface, r: Rect) {
    if table.colors.is_empty() {
        return;
    }
    // Filter once per stroke update, not per pixel/tile. Transparency still controls binary
    // alpha, but its stored RGB must never win the opaque nearest-colour search (#17603).
    let colors: std::borrow::Cow<'_, [[u8; 3]]> = match table.transparent {
        Some(index) => std::borrow::Cow::Owned(table.colors.iter().enumerate().filter_map(|(i, c)| (i != usize::from(index)).then_some(*c)).collect()),
        None => std::borrow::Cow::Borrowed(&table.colors),
    };
    let fmt = surf.format();
    let n = fmt.channels();
    let mut enc = [0.0f32; 8];
    for tc in r.tiles() {
        let t = tc.rect().intersect(&r);
        if t.is_empty() || !surf.has_tiles_in(t) {
            continue;
        }
        let (before, mut data) = (pre.read_region(t), surf.read_region(t));
        if colors.is_empty() {
            // A table containing only transparency has no colour the Brush can paint.
            surf.write_region(t, &before);
            continue;
        }
        let (mut changed, mut px) = (Vec::new(), Vec::new());
        for (i, (q, b)) in data.chunks_exact(n).zip(before.chunks_exact(n)).enumerate() {
            if q != b {
                changed.push(i);
                px.push(photocraft_raster::to_rgba(&fmt, q));
            }
        }
        if px.is_empty() {
            continue;
        }
        let w = px.len();
        photocraft_algo::quantize::quantize(&mut px, w, &colors, photocraft_algo::quantize::Dither::None, 0.0, table.transparent.map(usize::from));
        let mut mapped = changed.into_iter().zip(px).peekable();
        for (i, q) in data.chunks_exact_mut(n).enumerate() {
            if let Some((_, c)) = mapped.next_if(|(j, _)| *j == i) {
                photocraft_raster::from_rgba_into(&fmt, c, &mut enc);
                q.iter_mut().zip(enc).for_each(|(d, v)| *d = v);
            }
        }
        surf.write_region(t, &data);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "brush_indexed_transparent_slot_tests.rs"]
mod brush_indexed_transparent_slot_tests;

#[cfg(test)]
#[path = "brush_bitmap_threshold_tests.rs"]
mod brush_bitmap_threshold_tests;

#[cfg(test)]
#[path = "../pencil_color_channel_grey_tests.rs"]
mod pencil_color_channel_grey_tests;

#[cfg(test)]
#[path = "../eraser_block_smoothing_tests.rs"]
mod eraser_block_smoothing_tests;

#[cfg(test)]
#[path = "../brush_mask_gray_level_tests.rs"]
mod brush_mask_gray_level_tests;

#[cfg(test)]
#[path = "../brush_color_channel_tests.rs"]
mod brush_color_channel_tests;

#[cfg(test)]
#[path = "color_replacement_modes_tests.rs"]
mod color_replacement_modes_tests;

#[cfg(test)]
#[path = "color_replacement_cmyk_tests.rs"]
mod color_replacement_cmyk_tests;

#[cfg(test)]
mod mixer_live_tests;

#[cfg(test)]
#[path = "color_replacement_history_name_tests.rs"]
mod color_replacement_history_name_tests;

#[cfg(test)]
#[path = "color_replacement_channel_target_tests.rs"]
mod color_replacement_channel_target_tests;

#[cfg(test)]
mod define_brush_merged_source_tests;

#[cfg(test)]
mod define_brush_no_selection_tests;

#[cfg(test)]
mod define_brush_color_density_tests;

#[cfg(test)]
mod define_brush_working_gray_tests;

#[cfg(test)]
mod filter_mask_stroke_tests;

#[cfg(test)]
mod define_brush_size_limit_tests;

#[cfg(test)]
#[path = "brush_indexed_command_modes_tests.rs"]
mod brush_indexed_command_modes_tests;

#[cfg(test)]
mod define_brush_mask_target_tests;

#[cfg(test)]
#[path = "brush_indexed_threshold_opacity_tests.rs"]
mod brush_indexed_threshold_opacity_tests;

#[cfg(test)]
mod preset_tool_options_tests {
    use serde_json::json;

    #[test]
    fn preset_commands_keep_options_without_history_and_honor_explicit_tool_capture() {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        let history = s.active().unwrap().history.past_len();
        for pressure in [false, true] {
            s.execute(
                "tools.setBrush",
                json!({"size": 83, "mode": "Multiply", "opacity": 0.5, "flow": 0.6,
                "pressureSize": pressure, "pressureOpacity": !pressure}),
            )
            .unwrap();
            for name in ["Grass", "Hard Round", "Chalk"] {
                for _ in 0..2 {
                    s.execute("tools.setBrush", json!({"preset": name})).unwrap();
                    let b = &s.tools.brush;
                    assert_eq!(
                        (b.mode, b.opacity, b.flow, b.pressure_size, b.pressure_opacity),
                        (photocraft_color::BlendMode::Multiply, 0.5, 0.6, pressure, !pressure),
                        "{name}"
                    );
                    assert_eq!(s.active().unwrap().history.past_len(), history);
                }
            }
        }
        s.execute("brush.presets.save", json!({"name": "With tool options", "toolSettings": true})).unwrap();
        s.execute("tools.setBrush", json!({"mode": "Normal", "opacity": 0.9, "flow": 0.8, "pressureSize": false, "pressureOpacity": true})).unwrap();
        s.execute("tools.setBrush", json!({"preset": "With tool options"})).unwrap();
        let b = &s.tools.brush;
        assert_eq!((b.mode, b.opacity, b.flow, b.pressure_size, b.pressure_opacity), (photocraft_color::BlendMode::Multiply, 0.5, 0.6, true, false));
        assert_eq!(s.active().unwrap().history.past_len(), history);
    }
}
