//! Art History Brush: stylized, oriented dabs sampled from a history state.

use photocraft_algo::art_history::{self, Dab, MAX_COVERAGE, MAX_DABS, RNG_SEED, StampError, StampParams, Style};
use photocraft_color::BlendMode;
use photocraft_engine_core::hidden_target::art_history_bits16_first;
use photocraft_geom::Rect;
use photocraft_paint::MAX_BRUSH_SIZE;
use photocraft_paint::retouch::{Region, alpha_index};
use serde_json::{Value, json};

use super::{EngineError, Result, Session, bad, blend_param, damage_json, parse_brush, run_stroke};

const CMD: &str = "paint.artHistoryBrush";
const MAX_POINTS: usize = 4096;

fn err(msg: impl Into<String>) -> EngineError {
    bad(CMD, msg)
}

fn object(p: &Value) -> Result<&serde_json::Map<String, Value>> {
    p.as_object().ok_or_else(|| err("expected an object"))
}

fn finite(v: Option<&Value>, _key: &str) -> Result<Option<f32>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().filter(|x| x.is_finite()).map(|x| x as f32).ok_or_else(|| err("invalid number")).map(Some),
    }
}

fn finite_key(p: &Value, key: &str, default: f32) -> Result<f32> {
    match finite(p.get(key), key)? {
        None => Ok(default),
        Some(v) => Ok(v),
    }
}

fn ranged(p: &Value, key: &str, default: f32, lo: f32, hi: f32) -> Result<f32> {
    let v = finite_key(p, key, default)?;
    if (lo..=hi).contains(&v) { Ok(v) } else { Err(err(format!("`{key}` must be a number {lo}..{hi}"))) }
}

fn points(p: &Value) -> Result<Vec<[f32; 3]>> {
    let Some(arr) = p.get("points").and_then(Value::as_array) else {
        return Err(err("no stroke points"));
    };
    if arr.is_empty() {
        return Err(err("no stroke points"));
    }
    if arr.len() > MAX_POINTS {
        return Err(err("too many points"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for q in arr {
        let Some(a) = q.as_array() else {
            return Err(err("invalid number"));
        };
        let (Some(x), Some(y)) = (a.first(), a.get(1)) else {
            return Err(err("invalid number"));
        };
        let x = x.as_f64().filter(|v| v.is_finite()).ok_or_else(|| err("invalid number"))?;
        let y = y.as_f64().filter(|v| v.is_finite()).ok_or_else(|| err("invalid number"))?;
        let pressure = match a.get(2) {
            Some(value) => value.as_f64().filter(|v| v.is_finite()).ok_or_else(|| err("invalid number"))?,
            None => 1.0,
        };
        out.push([x as f32, y as f32, pressure.clamp(0.0, 1.0) as f32]);
    }
    if out.is_empty() {
        return Err(err("no stroke points"));
    }
    Ok(out)
}

fn style_of(p: &Value) -> Result<Style> {
    match p.get("style") {
        None | Some(Value::Null) => Ok(Style::TightShort),
        Some(v) => {
            let Some(s) = v.as_str() else {
                return Err(err("unknown Art History style"));
            };
            Style::parse(s).ok_or_else(|| err("unknown Art History style"))
        }
    }
}

fn union_bounds(dabs: &[Dab]) -> Result<Rect> {
    let mut r = Rect::EMPTY;
    for d in dabs {
        let (x0, y0, x1, y1) = art_history::dab_bounds(d).ok_or_else(|| err("stroke too large"))?;
        r = r.union(&Rect::new(x0, y0, x1, y1));
    }
    if r.is_empty() {
        return Err(err("no stroke points"));
    }
    Ok(r)
}

fn selection_mask(sel: Option<&photocraft_raster::Surface>, rect: Rect) -> Option<Vec<f32>> {
    let sel = sel?;
    let w = rect.width() as usize;
    let h = rect.height() as usize;
    let mut v = vec![0.0f32; w.saturating_mul(h)];
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let i = ((y - rect.y0) as usize).saturating_mul(w).saturating_add((x - rect.x0) as usize);
            if let Some(slot) = v.get_mut(i) {
                *slot = sel.sample_channel(x, y, 0);
            }
        }
    }
    Some(v)
}

#[allow(clippy::too_many_arguments)]
fn stamp_region(
    dest: &mut Region,
    src: &Region,
    dabs: &[Dab],
    hardness: f32,
    opacity: f32,
    flow: f32,
    tolerance: f32,
    sel: Option<&[f32]>,
    lock: bool,
    alpha: Option<usize>,
) -> Result<u32> {
    if dest.ch != src.ch {
        return Err(err("source and destination do not match"));
    }
    let dest_w = dest.width();
    let dest_h = dest.height();
    let dest_origin = (dest.rect.x0, dest.rect.y0);
    let src_w = src.width();
    let src_h = src.height();
    let src_origin = (src.rect.x0, src.rect.y0);
    let ch = dest.ch;
    let mut p = StampParams {
        dest: &mut dest.data,
        dest_w,
        dest_h,
        dest_origin,
        src: &src.data,
        src_w,
        src_h,
        src_origin,
        ch,
        dabs,
        hardness,
        opacity,
        flow,
        tolerance,
        tile: 64,
        selection: sel,
        lock_transparent: lock,
        alpha,
    };
    match art_history::stamp(&mut p) {
        Ok(n) => Ok(n),
        Err(StampError::Empty) => Err(err("no stroke points")),
        Err(StampError::Mismatched) => Err(err("source and destination do not match")),
        Err(StampError::TooLarge) => Err(err("stroke too large")),
    }
}

/// The reference application's alerts for the refusals below (#12638); a hidden target is
/// [`photocraft_engine_core::hidden_target::ART_HISTORY_HIDDEN`].
pub const LOCKED: &str = "Could not use the art history brush because the layer is locked.";
pub const GROUP: &str = "Could not use the art history brush because the pixels in a group cannot be edited without merging the group.";
pub const LACKS_LAYER: &str = "Could not use the art history brush because the history state lacks a corresponding layer.";
pub const CANVAS_SIZE: &str = "Could not use the art history brush because the current canvas size does not match that of the history state.";
pub const NO_SOURCE: &str = "Could not use the art history brush because no history state has been designated as the source for painting.";
pub const MULTICHANNEL: &str = "Could not use the art history brush because it paints only when either all default channels or any single channel is selected.";

/// The 16-bit text, shared with the hidden-target refusal. In the measured cases
/// ([`art_history_bits16_first`]) it replaces the Lock All and group alerts (#18505).
pub use photocraft_engine_core::hidden_target::ART_HISTORY_BITS16 as BITS16;

/// The command's precondition: a pixel layer, as the other retouching tools, with the alert text
/// when a group is active (the 16-bit text in the measured 16-bit case, #18505). An 8-bit
/// Multichannel document with every channel targeted passes, so the stroke can answer with
/// [`MULTICHANNEL`] (#18510).
pub(super) fn enabled(s: &Session) -> std::result::Result<(), String> {
    if inks_only_8_bit(s) && !crate::channel_cmds::edits_channel(s) {
        return Ok(());
    }
    super::has_pixel_layer(s).map_err(|why| match crate::active_layer_of(s) {
        Ok(l) if l.is_group() => if s.active().is_some_and(|st| art_history_bits16_first(&st.doc, l.id)) { BITS16 } else { GROUP }.into(),
        _ => why,
    })
}

/// The targeted layer's pixels can't be painted: a group's (also one with a mask, which the
/// precondition lets through for its mask), or Lock All or Lock Image Pixels, refused with the
/// alert texts. In the measured 16-bit cases (`art_history_bits16_first`), Lock All and a group take
/// the 16-bit text (#18505); everything else, such as Lock Image Pixels, keeps today's texts (not
/// measured). A mask or channel target keeps the shared checks (not measured).
fn refuse_layer(s: &Session, id: Option<photocraft_doc::LayerId>, p: &Value) -> Result<()> {
    let (Some(id), Some(st)) = (id, s.active()) else { return Ok(()) };
    let Some(layer) = st.doc.layer(id).filter(|_| pixel_target(p)) else { return Ok(()) };
    let bits16 = art_history_bits16_first(&st.doc, id);
    if layer.is_group() {
        return Err(EngineError::Other(if bits16 { BITS16 } else { GROUP }.into()));
    }
    let locks = st.doc.effective_locks(id);
    if locks.all {
        return Err(EngineError::Other(if bits16 { BITS16 } else { LOCKED }.into()));
    }
    if locks.pixels {
        return Err(EngineError::Other(LOCKED.into()));
    }
    Ok(())
}

fn pixel_target(p: &Value) -> bool {
    crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels
}

/// An 8-bit Multichannel image whose pixels live in its ink channels (other depths were not
/// measured and keep the earlier precondition).
fn inks_only_8_bit(s: &Session) -> bool {
    s.active().is_some_and(|st| st.doc.depth == photocraft_color::SampleType::U8 && st.doc.is_multichannel_inks_only())
}

/// True when the document is RGB, 16-bit and its only layer is a Background: the Art History
/// Brush's 16-bit alert wins over canvas-size and source-depth checks (#18504). Measured in RGB
/// only; other colour modes keep the earlier rule in [`refuse_format`].
fn sixteen_bit_background_only(doc: &photocraft_doc::Document) -> bool {
    use photocraft_color::{ColorMode, SampleType};
    doc.mode == ColorMode::Rgb && doc.depth == SampleType::U16 && doc.layer_count() == 1 && doc.background().is_some()
}

/// Whether a 16-bit stroke takes the 16-bit text rather than "not directly editable": an RGB
/// document whose only layer is a Background (#18504); other colour modes keep the earlier rule,
/// one layer and a source of the same depth (not measured).
fn sixteen_bit_text(doc: &photocraft_doc::Document, source: &photocraft_doc::Document) -> bool {
    if doc.mode == photocraft_color::ColorMode::Rgb { sixteen_bit_background_only(doc) } else { source.depth == doc.depth && doc.layer_count() == 1 }
}

/// The colour mode of the source the stroke would paint from, before any size check: the
/// canvas-size refusal leaves the 16-bit text to a source of the document's own mode (#18504; a
/// mode mismatch with another size is not measured, so it keeps the canvas-size text).
fn source_mode(st: &crate::DocState, p: &Value) -> Option<photocraft_color::ColorMode> {
    use crate::history_source_cmds::{parse, source, source_of};
    let src = parse(st, p, CMD).ok()?.or_else(|| source(st))?;
    source_of(st, src).map(|doc| doc.mode)
}

/// The source the stroke paints from, the History Brush's (the `state` or `snapshot` passed, else
/// the History panel's source, through the shared [`super::history_source`]), refused with the
/// alert texts: no source, then another canvas size (unless a 16-bit Background-only document
/// takes the 16-bit text, #18504), then another colour mode or a depth but 8 bits
/// ([`refuse_format`]), then a target layer the source state lacks. A mask or channel target keeps
/// the History Brush's texts for the source refusals (not measured).
fn source_surface(s: &Session, id: Option<photocraft_doc::LayerId>, p: &Value) -> Result<photocraft_raster::Surface> {
    use crate::history_source::{SourceRefusal, checked_source, paint_source};
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let pixels = pixel_target(p);
    let doc = if pixels {
        match checked_source(st, p, CMD)? {
            Ok(doc) => doc,
            Err(SourceRefusal::NoSource) => return Err(EngineError::Other(NO_SOURCE.into())),
            Err(SourceRefusal::CanvasSize { .. }) => {
                // A lone 16-bit Background outranks the canvas-size alert (#18504).
                if sixteen_bit_background_only(&st.doc) && source_mode(st, p) == Some(st.doc.mode) {
                    return Err(EngineError::Other(
                        "Could not use the art history brush because it does not work with 16 bit per channel images (convert image to 8 bit per channel to edit)."
                            .into(),
                    ));
                }
                return Err(EngineError::Other(CANVAS_SIZE.into()));
            }
        }
    } else {
        paint_source(st, p, CMD)?
    };
    refuse_format(&st.doc, &doc, pixels)?;
    super::history_source(s, id, p, CMD)
        .map_err(|e| if pixels && crate::channel_cmds::read_target_surface(&doc, id, p).is_err() { EngineError::Other(LACKS_LAYER.into()) } else { e })
}

/// A Bitmap pixel stroke refuses before the source-mode comparison. An Indexed Color pixel stroke
/// checks the source mode first (#18506). Other mode and depth refusals keep their order (#12637).
/// A 16-bit document whose only layer is a Background always takes the 16-bit text (#18504).
fn refuse_format(doc: &photocraft_doc::Document, source: &photocraft_doc::Document, pixels: bool) -> Result<()> {
    use photocraft_color::{ColorMode, SampleType};
    let why = if pixels && doc.mode == ColorMode::Bitmap {
        "it does not work with Bitmap images (convert image to Grayscale mode to edit)."
    } else if source.mode != doc.mode {
        "the current color mode does not match that of the history state."
    } else if pixels && doc.mode == ColorMode::Indexed {
        "it cannot paint in the current color mode."
    } else {
        match doc.depth {
            SampleType::U8 => return Ok(()),
            SampleType::F32 => "it does not work with 32 bit per channel images (convert image to 8 or 16 bit per channel to edit).",
            SampleType::U16 if sixteen_bit_text(doc, source) => return Err(EngineError::Other(BITS16.into())),
            SampleType::U16 => "the pixel data for this layer is not directly editable.",
        }
    };
    Err(EngineError::Other(format!("Could not use the art history brush because {why}")))
}

/// Run `paint.artHistoryBrush`.
pub fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let _ = object(p)?;
    let active = s.active().ok_or(EngineError::NoDocument)?;
    let pts = points(p)?;
    if pts.len() > MAX_DABS {
        return Err(err("too many points"));
    }
    let size = finite_key(p, "size", s.tools.brush.size)?;
    if !size.is_finite() {
        return Err(err("invalid number"));
    }
    if size <= 0.0 || size > MAX_BRUSH_SIZE {
        return Err(err("stroke too large"));
    }
    let hardness = ranged(p, "hardness", s.tools.brush.hardness * 100.0, 0.0, 100.0)? / 100.0;
    // Apply the opt-in to hard RGB/8 pixel strokes. An older action without the option
    // keeps its original results even when the current brush has the toggle on.
    let rgb8_pixels = active.doc.mode == photocraft_color::ColorMode::Rgb && active.doc.depth == photocraft_color::SampleType::U8 && pixel_target(p);
    let pressure_opacity = p.get("pressureOpacity").and_then(Value::as_bool).unwrap_or(false) && hardness == 1.0 && rgb8_pixels;
    // Size follows pressure on RGB/8 pixel strokes, the measured case, soft tips included: the
    // tool's reset tip is soft (#18333). Other modes and depths keep the full size until measured.
    let pressure_size = p.get("pressureSize").and_then(Value::as_bool).unwrap_or(false) && rgb8_pixels;
    let pressure_for = art_history::PressureFor { size: pressure_size, opacity: pressure_opacity };
    let opacity = ranged(p, "opacity", 100.0, 0.0, 100.0)? / 100.0;
    let flow = ranged(p, "flow", 100.0, 0.0, 100.0)? / 100.0;
    // Area takes 0..500 px, as the reference's field does (#12630).
    let area = ranged(p, "area", 50.0, 0.0, 500.0)?;
    // Percent of the channel range; 0 (paint everywhere) is the default, as in Photoshop.
    let tolerance = ranged(p, "tolerance", 0.0, 0.0, 100.0)? / 100.0;
    let style = style_of(p)?;
    // The stamp mixes the source in by coverage, so only Normal is right; other modes need a
    // stroke buffer (blending each dab with the already-mixed result rings every dab edge).
    if blend_param(p, CMD)? != BlendMode::Normal {
        return Err(err("only the Normal mode is supported"));
    }
    let (stroke, id) = parse_brush(s, p, CMD)?;
    let _ = stroke;
    // The params carry the Channels panel's target by now: none means every ink channel.
    if pixel_target(p) && inks_only_8_bit(s) {
        return Err(EngineError::Other(MULTICHANNEL.into()));
    }
    refuse_layer(s, id, p)?;
    // Compare document modes: the pixel format reads Indexed and Multichannel as RGB (#12826).
    let src_surface = source_surface(s, id, p)?;
    // Truncating a huge row index only changes the seed.
    let seed = RNG_SEED ^ p.get("state").and_then(Value::as_u64).map_or(0, |i| i as u32);
    let dabs = art_history::place_dabs_with_pressure_for(&pts, size, area, style, seed, pressure_for).map_err(|e| match e {
        StampError::TooLarge => err("stroke too large"),
        _ => err("no stroke points"),
    })?;
    if dabs.is_empty() {
        return Err(err("no stroke points"));
    }
    let bounds = union_bounds(&dabs)?;
    // The stamp reads each dab's bounds plus one pixel for bilinear sampling,
    // so only that margin counts against the coverage limit.
    let outer = bounds.inflate(1);
    let area_px = (outer.width() as u64).saturating_mul(outer.height() as u64);
    if outer.is_empty() || area_px > MAX_COVERAGE {
        return Err(err("stroke too large"));
    }

    // A stroke that writes nothing even at tolerance 0 (wholly outside the selection, locked
    // transparency) is a quiet no-op; one the tolerance alone holds back adds an unchanged state (#12636).
    let mut nothing_written = false;
    let dmg = run_stroke(s, "Art History Brush", id, p, |_, surf, sel, lock| {
        let fmt = surf.format();
        let src = if src_surface.format() == fmt { src_surface.clone() } else { src_surface.convert(fmt) };
        if src.channels() != surf.channels() {
            return Err(err("source and destination do not match"));
        }
        let mut dest = Region::read(surf, outer);
        let src_reg = Region::read(&src, outer);
        if dest.ch != src_reg.ch || dest.width() != src_reg.width() || dest.height() != src_reg.height() {
            return Err(err("source and destination do not match"));
        }
        let sel_mask = selection_mask(sel, outer);
        let n = stamp_region(&mut dest, &src_reg, &dabs, hardness, opacity, flow, tolerance, sel_mask.as_deref(), lock, alpha_index(&fmt))?;
        if n == 0 {
            // `dest` is unchanged, so the same stroke at tolerance 0 tells whether it would paint.
            if tolerance > 0.0 && stamp_region(&mut dest, &src_reg, &dabs, hardness, opacity, flow, 0.0, sel_mask.as_deref(), lock, alpha_index(&fmt))? > 0 {
                return Ok(Rect::EMPTY);
            }
            nothing_written = true;
            return Err(err("the stroke changed no pixel"));
        }
        dest.write(surf);
        Ok(bounds)
    });
    let dmg = match dmg {
        Err(_) if nothing_written => return Ok(json!({ "damage": Value::Null })),
        r => r?,
    };
    Ok(json!({ "damage": if dmg.is_empty() { Value::Null } else { damage_json(dmg) } }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::ColorMode;
    use photocraft_doc::LayerContent;
    use serde_json::json;

    fn session(w: u32, h: u32, depth: u64, mode: &str) -> Session {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": w, "height": h, "depth": depth, "mode": mode})).unwrap();
        s
    }

    fn rgba(s: &Session, x: i32, y: i32) -> [f32; 4] {
        let d = s.active().unwrap();
        d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
    }

    fn paint_layer(s: &mut Session, f: impl Fn(i32, i32) -> [f32; 4]) {
        s.edit("setup", |doc, active| {
            let b = doc.bounds();
            let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            let fmt = surf.format();
            let mut data = Vec::new();
            for y in b.y0..b.y1 {
                for x in b.x0..b.x1 {
                    data.extend(photocraft_raster::from_rgba(&fmt, f(x, y)));
                }
            }
            surf.write_region(b, &data);
            Ok(())
        })
        .unwrap();
    }

    fn stroke(s: &mut Session, extra: Value) -> std::result::Result<Value, EngineError> {
        let mut p = json!({"points": [[8, 16], [40, 16]], "size": 12, "hardness": 100, "area": 50, "tolerance": 0, "style": "tightMedium"});
        if let Some(map) = extra.as_object() {
            for (k, v) in map {
                p[k] = v.clone();
            }
        }
        s.execute("paint.artHistoryBrush", p)
    }

    /// 8-bit only: other depths are refused (#12637).
    #[test]
    fn restores_open_state_in_8_bit_modes_and_undoes() {
        for (depth, mode) in [(8u64, "rgb"), (8, "gray")] {
            let mut s = session(48, 32, depth, mode);
            paint_layer(&mut s, |_, _| [0.1, 0.8, 0.2, 1.0]);
            s.execute("edit.fill", json!({"color": "#2030c0"})).unwrap();
            let before = rgba(&s, 20, 16);
            stroke(&mut s, json!({"state": 1})).unwrap();
            let after = rgba(&s, 20, 16);
            if mode == "gray" {
                assert!(after[0] > before[0] + 0.1, "restored lighter gray {depth}: before {before:?} after {after:?}");
            } else {
                assert!(before[2] > 0.5, "{mode} {depth} {before:?}");
                assert!(after[1] > after[2], "restored green {mode} {depth}: {after:?}");
            }
            let steps = s.active().unwrap().history.past_len();
            stroke(&mut s, json!({"style": "looseCurl"})).unwrap();
            assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "one mouse-up = one step");
            assert!(s.undo());
            assert!(s.undo());
            let undone = rgba(&s, 20, 16);
            for c in 0..3 {
                assert!((undone[c] - before[c]).abs() < 0.05, "undo {mode} {depth}");
            }
            assert!(s.redo());
        }
    }

    #[test]
    fn default_tolerance_paints_a_moderate_history_edit() {
        let mut s = session(48, 32, 8, "rgb");
        paint_layer(&mut s, |_, _| [0.5, 0.5, 0.5, 1.0]);
        paint_layer(&mut s, |_, _| [0.6, 0.6, 0.6, 1.0]);
        let steps = s.active().unwrap().history.past_len();
        let p = json!({"points": [[8, 16], [40, 16]], "size": 12, "hardness": 100, "style": "tightMedium", "state": 1});
        s.execute("paint.artHistoryBrush", p).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1);
        assert!(rgba(&s, 24, 16)[0] < 0.55, "{:?}", rgba(&s, 24, 16));
    }

    #[test]
    fn stroke_under_the_tolerance_records_an_unchanged_step() {
        let mut s = session(48, 32, 8, "rgb");
        paint_layer(&mut s, |_, _| [0.5, 0.5, 0.5, 1.0]);
        paint_layer(&mut s, |_, _| [0.6, 0.6, 0.6, 1.0]);
        let steps = s.active().unwrap().history.past_len();
        let r = stroke(&mut s, json!({"state": 1, "tolerance": 50})).unwrap();
        assert!(r["damage"].is_null(), "{r}");
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1);
        assert_eq!(s.active().unwrap().history.undo_label(), Some("Art History Brush"));
        assert!((rgba(&s, 24, 16)[0] - 0.6).abs() < 0.01);
    }

    #[test]
    fn large_brush_click_is_not_too_large() {
        let mut s = session(2600, 2600, 8, "rgb");
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        for (style, size) in [("looseCurl", 2000), ("tightMedium", 2400)] {
            let r = stroke(&mut s, json!({"state": 1, "points": [[1300, 1300]], "size": size, "style": style}));
            assert!(r.is_ok(), "{style} size {size}: {r:?}");
        }
    }

    #[test]
    fn state_one_uses_that_snapshot() {
        let mut s = session(40, 24, 8, "rgb");
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        stroke(&mut s, json!({"state": 1, "points": [[4, 12], [20, 12]], "size": 10})).unwrap();
        let p = rgba(&s, 10, 12);
        assert!(p[0] > 0.9 && p[1] < 0.2, "state 1 is red, got {p:?}");
    }

    /// With no `state`, the brush paints from the History panel's source, like the History Brush.
    #[test]
    fn paints_from_the_history_panel_source() {
        let mut s = session(40, 24, 8, "rgb");
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        s.execute("history.setSource", json!({"state": 1})).unwrap();
        s.execute("paint.artHistoryBrush", json!({"points": [[4, 12], [30, 12]], "size": 10, "hardness": 100})).unwrap();
        let p = rgba(&s, 12, 12);
        assert!(p[0] > 0.9 && p[1] < 0.2, "the source row is red, got {p:?}");
    }

    /// A source of another canvas size is refused, not painted shifted.
    #[test]
    fn a_source_of_another_canvas_size_is_refused() {
        let mut s = session(40, 24, 8, "rgb");
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("image.canvasSize", json!({"width": 60, "height": 30, "anchor": "center"})).unwrap();
        let steps = s.active().unwrap().history.past_len();
        let e = stroke(&mut s, json!({"state": 1})).unwrap_err().to_string();
        assert!(e.contains("canvas size"), "{e}");
        assert_eq!(s.active().unwrap().history.past_len(), steps);
    }

    /// A stroke that writes nothing (wholly outside the selection, or on transparent pixels
    /// with Lock Transparency) does nothing, unlike one the tolerance holds back: no error, no
    /// History step.
    #[test]
    fn a_stroke_that_writes_nothing_is_a_quiet_no_op() {
        let mut s = session(48, 32, 8, "rgb");
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
        let steps = s.active().unwrap().history.past_len();
        let r = stroke(&mut s, json!({"state": 1})).unwrap();
        assert!(r["damage"].is_null(), "{r}");
        assert_eq!(s.active().unwrap().history.past_len(), steps);
        assert!(rgba(&s, 24, 16)[2] > 0.9, "still blue");

        let mut s = session(48, 32, 8, "rgb");
        s.execute("layer.new.layer", json!({})).unwrap();
        s.edit("lock", |doc, active| {
            doc.layer_mut(active.unwrap()).unwrap().locks.transparency = true;
            Ok(())
        })
        .unwrap();
        let steps = s.active().unwrap().history.past_len();
        // Row 1: the new, transparent layer.
        let r = stroke(&mut s, json!({"state": 1})).unwrap();
        assert!(r["damage"].is_null(), "{r}");
        assert_eq!(s.active().unwrap().history.past_len(), steps);
    }

    #[test]
    fn only_the_normal_mode_paints() {
        let mut s = session(48, 32, 8, "rgb");
        paint_layer(&mut s, |_, _| [1.0, 1.0, 1.0, 1.0]);
        paint_layer(&mut s, |_, _| [0.5, 0.5, 0.5, 1.0]);
        let steps = s.active().unwrap().history.past_len();
        // Multiply by a white source would leave the grey as it is, but blending each dab with the
        // already-mixed result darkened every dab edge: refused until a stroke buffer exists.
        assert!(stroke(&mut s, json!({"state": 1, "mode": "multiply"})).is_err());
        assert_eq!(s.active().unwrap().history.past_len(), steps);
        assert!((rgba(&s, 24, 16)[0] - 0.5).abs() < 0.01);
        stroke(&mut s, json!({"state": 1, "mode": "normal"})).unwrap();
        assert!(rgba(&s, 24, 16)[0] > 0.9, "{:?}", rgba(&s, 24, 16));
    }

    /// Total absolute difference of the layer from `before` (a row of pixels across the stroke).
    fn row_diff(s: &Session, before: &[[f32; 4]]) -> f32 {
        before.iter().enumerate().map(|(i, b)| (0..4).map(|c| (rgba(s, 8 + i as i32, 16)[c] - b[c]).abs()).sum::<f32>()).sum()
    }

    /// The stroke's Opacity scales how far it restores the source; omitted = 100.
    #[test]
    fn opacity_scales_the_stroke() {
        let setup = || {
            let mut s = session(48, 32, 8, "rgb");
            s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
            s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
            s
        };
        let row = |s: &Session| (8..41).map(|x| rgba(s, x, 16)).collect::<Vec<_>>();
        let diff = |extra: Value| {
            let mut s = setup();
            let before = row(&s);
            stroke(&mut s, extra).unwrap();
            row_diff(&s, &before)
        };
        let none = diff(json!({"state": 1, "opacity": 0}));
        let half = diff(json!({"state": 1, "opacity": 50}));
        let full = diff(json!({"state": 1, "opacity": 100}));
        let omitted = diff(json!({"state": 1}));
        assert_eq!(none, 0.0, "opacity 0 leaves the pixels alone");
        assert!(half > 0.0 && half < full, "half {half} full {full}");
        assert_eq!(omitted, full, "omitted opacity is 100");
    }

    #[test]
    fn opacity_out_of_range_is_an_error() {
        let mut s = session(32, 24, 8, "rgb");
        paint_layer(&mut s, |_, _| [0.2, 0.3, 0.4, 1.0]);
        for bad in [json!(150), json!(-1)] {
            assert!(stroke(&mut s, json!({"state": 1, "opacity": bad})).is_err());
        }
    }

    #[test]
    fn bad_params_are_errors() {
        let mut s = session(32, 24, 8, "rgb");
        paint_layer(&mut s, |_, _| [0.2, 0.3, 0.4, 1.0]);
        assert!(s.execute("paint.artHistoryBrush", json!([])).is_err());
        assert!(s.execute("paint.artHistoryBrush", json!({})).is_err());
        assert!(s.execute("paint.artHistoryBrush", json!({"points": []})).is_err());
        assert!(
            s.execute("paint.artHistoryBrush", json!({"points": [[0, 0]], "style": "nope"})).unwrap_err().to_string().contains("unknown Art History style")
        );
        assert!(s.execute("paint.artHistoryBrush", json!({"points": [[0, 0]], "state": 99})).is_err());
        assert!(s.execute("paint.artHistoryBrush", json!({"points": [[0, 0]], "state": u64::MAX})).is_err());
        assert!(s.execute("paint.artHistoryBrush", json!({"points": [[0, 0]], "area": -1})).is_err());
        assert!(s.execute("paint.artHistoryBrush", json!({"points": [[0, 0]], "size": "nan"})).is_err());
        let many: Vec<[f32; 2]> = (0..10_000).map(|i| [i as f32, 0.0]).collect();
        assert!(s.execute("paint.artHistoryBrush", json!({"points": many})).unwrap_err().to_string().contains("too many points"));
        assert!(s.execute("paint.artHistoryBrush", json!({"points": [[5, 5]], "size": 8000})).unwrap_err().to_string().contains("stroke too large"));
        assert!(!crate::session().is_enabled("paint.artHistoryBrush"));
        assert!(crate::commands::find("paint.artHistoryBrush").is_some());
    }

    #[test]
    fn pixel_lock_and_type_layer_error() {
        let mut s = session(24, 24, 8, "rgb");
        s.execute("layer.setProps", json!({"locks": {"pixels": true}})).unwrap();
        let e = stroke(&mut s, json!({})).unwrap_err().to_string();
        assert!(e.contains("locked"), "{e}");
        s.execute("layer.setProps", json!({"locks": {"pixels": false}})).unwrap();
        s.execute("type.create", json!({"x": 8, "y": 16, "text": "Hi", "size": 12})).unwrap();
        assert!(stroke(&mut s, json!({})).is_err());
        let kind = s.active().and_then(|d| d.active_layer.and_then(|id| d.doc.layer(id))).map(|l| matches!(l.content, LayerContent::Text(_)));
        assert_eq!(kind, Some(true));
    }

    #[test]
    fn cmyk_does_not_panic() {
        let mut s = session(32, 24, 8, "cmyk");
        paint_layer(&mut s, |_, _| [0.2, 0.3, 0.4, 1.0]);
        s.execute("edit.fill", json!({"color": "#404040"})).ok();
        let _ = stroke(&mut s, json!({"tolerance": 0}));
        assert_eq!(s.active().unwrap().doc.mode, ColorMode::Cmyk);
    }

    #[test]
    fn command_is_registered() {
        crate::install().unwrap();
        let spec = crate::commands::find("paint.artHistoryBrush").expect("registered");
        assert_eq!(spec.label, "Art History Brush");
        assert!(spec.params.contains("style"));
        assert!(spec.journal);
        assert!(!crate::session().is_enabled("paint.artHistoryBrush"));
        let s = session(16, 16, 8, "rgb");
        assert!(s.is_enabled("paint.artHistoryBrush"));
    }
}

#[cfg(test)]
#[path = "art_history_noop_state_tests.rs"]
mod art_history_noop_state_tests;

#[cfg(test)]
#[path = "art_history_mode_mismatch_tests.rs"]
mod art_history_mode_mismatch_tests;

#[cfg(test)]
#[path = "art_history_depth_tests.rs"]
mod art_history_depth_tests;

#[cfg(test)]
#[cfg(test)]
#[path = "art_history_16bit_background_tests.rs"]
mod art_history_16bit_background_tests;

#[cfg(test)]
#[path = "art_history_16bit_layer_refusal_tests.rs"]
mod art_history_16bit_layer_refusal_tests;

#[cfg(test)]
#[path = "art_history_indexed_bitmap_tests.rs"]
mod art_history_indexed_bitmap_tests;

#[cfg(test)]
#[path = "art_history_refusal_tests.rs"]
mod refusal_tests;

#[cfg(test)]
#[path = "art_history_multichannel_tests.rs"]
mod art_history_multichannel_tests;
