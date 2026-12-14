//! Edit › Fill… (`edit.fill`): Photoshop's Fill dialog as one command.
//!
//! Contents: Foreground / Background / Color / Content-Aware / Pattern / History / Black /
//! 50% Gray / White, blended with `mode` at `opacity`, optionally preserving the target's
//! transparency. The selection (or the whole canvas) is filled, as one history step ("Fill").
//! In an Indexed Color document the layer pixels stay inside the colour table: the fill colour
//! snaps to its nearest entry and opacity is a threshold at 50 % (Dissolve keeps its odds).
//! Every parameter is validated: a bad one is an error, never a panic.

use photocraft_algo::content_aware::FillOptions;
use photocraft_color::{BlendMode, ColorMode, SampleType};
use photocraft_geom::Rect;
#[cfg(test)]
use photocraft_geom::TILE_SIZE;
#[cfg(test)]
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::color_cmds::swatch_in_doc;
use crate::commands::{cmyk_param, color_param, layer_param, parse_blend};
use crate::content_sampling::{content_aware, content_aware_options};
pub use crate::pixel_fill::greyed_modes;
use crate::pixel_fill::{Blend, Source, blend_into, check_mode_available, keep_in_color_table, snap_black_white};
use crate::{EngineError, Result, Session};

const CMD: &str = "edit.fill";

/// The `Preferences::dialogs` entry holding the colour of the last successful `color` fill, from any caller (the
/// dialog, the control channel, the CLI, action playback): `{"color": "#rrggbb"}`, plus `"colorCmyk"` when the fill
/// painted given inks. The Fill dialog's Color starts on it, as in the reference application (#17471).
pub const REMEMBERED_COLOR: &str = "edit.fill.color";

/// Every `contents` value, in the dialog's order.
pub const CONTENTS: [&str; 9] = ["foreground", "background", "color", "contentAware", "pattern", "history", "black", "gray", "white"];

/// What Fill does when the selected pattern cannot fill an Indexed Color document: it was not made from one (#17476).
pub const PATTERN_MODE_REFUSAL: &str = "Fill can't use this pattern: it was made in another color mode than this image.";

/// The Contents entries the reference application greys for a document of `mode` (#17476): fill from surroundings and
/// History in Indexed Color and Bitmap, 50% Gray too in Bitmap. Other modes grey none.
pub fn greyed_contents(mode: ColorMode) -> &'static [&'static str] {
    match mode {
        ColorMode::Indexed => &["contentAware", "history"],
        ColorMode::Bitmap => &["contentAware", "history", "gray"],
        _ => &[],
    }
}

/// Whether a document of `mode` lists Normal as Threshold: its pixels are snapped to its colours, not blended (#17476).
pub fn normal_is_threshold(mode: ColorMode) -> bool {
    matches!(mode, ColorMode::Indexed | ColorMode::Bitmap)
}

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

/// The `contents` param; without one, `color` (the old `{"color": …}` form, foreground by default).
fn contents(p: &Value) -> Result<&str> {
    match p.get("contents") {
        None | Some(Value::Null) => Ok("color"),
        Some(Value::String(c)) => {
            CONTENTS.iter().find(|k| k.eq_ignore_ascii_case(c)).copied().ok_or_else(|| bad(format!("unknown contents `{c}` ({})", CONTENTS.join("|"))))
        }
        Some(v) => Err(bad(format!("`contents` must be a string, not {v}"))),
    }
}

/// The `mode` param. `threshold` names Normal in a document whose list shows it so ([`normal_is_threshold`]).
fn mode(p: &Value, doc: Option<ColorMode>) -> Result<BlendMode> {
    match p.get("mode") {
        None | Some(Value::Null) => Ok(BlendMode::Normal),
        Some(Value::String(m)) if m.eq_ignore_ascii_case("threshold") && doc.is_some_and(normal_is_threshold) => Ok(BlendMode::Normal),
        Some(Value::String(m)) => parse_blend(m).filter(|m| *m != BlendMode::PassThrough).ok_or_else(|| bad(format!("unknown blend mode `{m}`"))),
        Some(v) => Err(bad(format!("`mode` must be a blend mode name, not {v}"))),
    }
}

/// Opacity in percent (0–100) → 0..1. Dissolve takes it as a whole percent, as the reference application does: a
/// scripted 50.4 % paints exactly the 50 % pattern and 50.6 % the 51 % one (#17480). Other modes keep the fraction.
fn opacity(p: &Value, mode: BlendMode) -> Result<f32> {
    match p.get("opacity") {
        None | Some(Value::Null) => Ok(1.0),
        Some(v) => {
            let o = v.as_f64().filter(|o| o.is_finite()).ok_or_else(|| bad(format!("`opacity` must be a number 0..100, not {v}")))?;
            let o = if mode == BlendMode::Dissolve { o.round() } else { o };
            Ok((o.clamp(0.0, 100.0) / 100.0) as f32)
        }
    }
}

fn flag(p: &Value, k: &str, d: bool) -> Result<bool> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(d),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(format!("`{k}` must be true or false, not {v}"))),
    }
}

/// A Multichannel image whose pixels live in the ink channels, including its empty Background row.
fn inks_only(doc: &photocraft_doc::Document) -> bool {
    doc.is_multichannel_inks_only()
}

/// Edit › Fill's precondition: a pixel layer or a targeted channel, or an 8-bit Multichannel document, whose ink
/// channels it fills (#17479).
pub fn enabled(s: &Session) -> std::result::Result<(), String> {
    if s.active().is_some_and(|st| inks_only(&st.doc) && st.doc.depth == SampleType::U8) {
        return Ok(());
    }
    crate::commands::has_pixel_or_channel(s)
}

/// Edit › Fill.
pub fn fill(s: &mut Session, p: &Value) -> Result<Value> {
    let contents = contents(p)?;
    let mode = mode(p, s.active().map(|st| st.doc.mode))?;
    let opacity = opacity(p, mode)?;
    let preserve = flag(p, "preserveTransparency", false)?;
    let channel = crate::channel_cmds::is_channel_target(p);
    if crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::QuickMask {
        check_quick_mask(contents, mode, preserve)?;
    }
    // The empty Background is structural: image fills still go into every ink channel (#17479).
    let inks = !channel && crate::channel_cmds::gray_target(p).is_none() && s.active().is_some_and(|st| inks_only(&st.doc));
    if inks && s.active().is_some_and(|st| st.doc.depth != SampleType::U8) {
        return Err(EngineError::Other("Fill into every channel of a 16- or 32-bit Multichannel document is not supported yet; target one channel".into()));
    }
    if inks && matches!(contents, "history" | "contentAware") {
        return Err(EngineError::Other(
            "Fill from History and Content-Aware Fill need a layer, and a Multichannel document has none; target one channel".into(),
        ));
    }
    let id = if channel || inks { None } else { Some(layer_param(s, p)?) };
    let st = s.active().ok_or(EngineError::NoDocument)?;
    check_mode_available(CMD, &st.doc, mode)?;
    if greyed_contents(st.doc.mode).contains(&contents) {
        let label = match contents {
            "contentAware" => "Content-Aware",
            "history" => "History",
            _ => "50% Gray",
        };
        let model = if st.doc.mode == ColorMode::Indexed { "Indexed Color" } else { "Bitmap" };
        return Err(bad(format!("{label} is not available in {model} documents")));
    }
    // A Bitmap document holds black or white only: opacity is an on/off threshold at 50 % (Dissolve keeps its odds),
    // and the filled pixels snap to black or white below (#17475). Alpha channels kept through the conversion and
    // the Quick Mask stay greyscale.
    let bitmap = st.doc.mode == ColorMode::Bitmap && !channel && !crate::commands::is_mask_target(p);
    // Indexed: every pixel is filled or left as it was, never a blend towards a colour outside the table (#17472).
    let table = indexed_table(&st.doc, p);
    let threshold = table.is_some() && mode != BlendMode::Dissolve;
    let opacity = if (bitmap || table.is_some()) && mode != BlendMode::Dissolve { if opacity >= 0.5 { 1.0 } else { 0.0 } } else { opacity };
    let doc_bounds = st.doc.bounds();
    let sel = st.doc.selection.clone();
    // With no selection a layer's pixels outside the canvas are filled too, as in the reference
    // application (#17466); masks and channels keep the canvas.
    let whole = id
        .filter(|_| !crate::commands::is_mask_target(p))
        .and_then(|id| st.doc.layer(id))
        .and_then(|l| l.surface())
        .map_or(doc_bounds, |surf| surf.content_bounds().union(&doc_bounds));
    // With no selection a layer inside an artboard is filled over the board only, as in the
    // reference application (#17467); masks and channels keep the whole canvas. So does a layer
    // whose pixels reach past its board, a case not measured there (an empty layer is inside).
    let board = id
        .filter(|_| !crate::commands::is_mask_target(p))
        .and_then(|id| {
            let pixels = st.doc.layer(id)?.surface().map_or(Rect::EMPTY, |sf| sf.content_bounds());
            let board = st.doc.artboard_of(id)?;
            let rect = st.doc.layer(board)?.artboard()?.rect;
            // Overlapping top-level boards, and a board inside the layer's board (a PSD can hold
            // one), are not measured either: they keep the whole canvas.
            let overlaps = st.doc.layers.iter().any(|l| l.id != board && l.artboard().is_some_and(|a| !a.rect.intersect(&rect).is_empty()));
            let path = st.doc.path_of(id)?;
            let nested = (2..path.len()).any(|n| path.get(..n).and_then(|p| st.doc.layer_at(p)).is_some_and(|l| l.artboard().is_some()));
            (rect.contains_rect(&pixels) && !overlaps && !nested).then_some(rect)
        })
        .map_or(whole, |r| r.intersect(&whole));
    let area = sel.as_ref().map_or(board, |m| m.content_bounds().intersect(&doc_bounds));
    let mut out = json!({ "contents": contents });
    let restore = contents == "history";
    // The History source document, kept for the fill: its surface is read a tile at a time.
    let history_doc;
    let source = match contents {
        // As the document takes the swatch: its gray profile's value in a Grayscale document (#11940, #17469).
        "foreground" => color_source(s, swatch_in_doc(s, s.tools.foreground), 0),
        "background" => color_source(s, swatch_in_doc(s, s.tools.background), 1),
        "color" => {
            let picked = color_param(CMD, p, "color", s.tools.foreground)?;
            // The picked inks are matched on the colour as picked; only the written value is converted.
            let rgba = swatch_in_doc(s, picked);
            match cmyk_param(CMD, p, "colorCmyk")? {
                Some(cmyk) if rgba[3] >= 1.0 => Source::Cmyk { rgba, cmyk },
                Some(_) => return Err(bad("`colorCmyk` requires an opaque color")),
                None if p.get("color").is_none_or(Value::is_null) => color_source(s, rgba, 0),
                None => match s.tools.matching_cmyk([picked[0], picked[1], picked[2]]) {
                    Some(cmyk) if rgba[3] >= 1.0 => Source::Cmyk { rgba, cmyk },
                    _ => Source::Color(rgba),
                },
            }
        }
        "black" => Source::Color([0.0, 0.0, 0.0, 1.0]),
        "gray" => Source::Color([128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0]),
        "white" => Source::Color([1.0; 4]),
        "pattern" => {
            let pat = crate::pattern_cmds::resolve_param(s, CMD, p)?;
            // A pattern from an Indexed document keeps filling one (not measured, today's behaviour).
            if st.doc.mode == ColorMode::Indexed && pat.source_mode != Some(ColorMode::Indexed) {
                return Err(EngineError::Other(PATTERN_MODE_REFUSAL.into()));
            }
            // Fill has no pattern phase: one a script or a recorded step carries is ignored,
            // malformed or not, and the tiles start at the canvas origin (#17468).
            let mut no_phase = p.clone();
            if let Some(o) = no_phase.as_object_mut() {
                o.remove("phase");
            }
            let (scale, angle, _, _) = crate::pattern_cmds::placement(CMD, &no_phase)?;
            // Where a pattern fill layer and a Pattern Overlay paint the pattern through the grey
            // profile (an 8- or 16-bit Grayscale document in the default grey space), so does
            // Edit › Fill (#14975).
            let space = photocraft_compose::pattern::PatternSpace::of_pixels(&st.doc);
            let tile = photocraft_compose::pattern::Tile::new_in(&pat, space).ok_or_else(|| bad("the pattern is empty or too large to paint"))?;
            out["pattern"] = json!(pat.id);
            // With a script the pattern is laid out tile by tile instead of repeated.
            if let Some(script) = script(p)? {
                out["script"] = json!(script);
                use photocraft_compose::scripted_pattern::{needs_path, path_lines, uses_path};
                let path = if needs_path(script) {
                    Some(path_lines(&selected_path(s, p)?))
                } else if uses_path(script) {
                    script_path(s, p)?
                } else {
                    None
                };
                // A symmetry turns about the selection's own centre (also where it reaches past the canvas), the canvas
                // centre without one.
                let centre = sel.as_ref().map_or(doc_bounds, |m| m.content_bounds());
                let centre = ((f64::from(centre.x0) + f64::from(centre.x1)) / 2.0, (f64::from(centre.y0) + f64::from(centre.y1)) / 2.0);
                let place = photocraft_compose::scripted_pattern::Area { rect: area, canvas: doc_bounds, centre, path: path.as_deref() };
                Source::Pixels(area, scripted(p, script, &tile, &pat, place)?)
            } else {
                // Photoshop's Fill uses the canvas origin.
                let place = photocraft_compose::pattern::Placement::new(Rect::EMPTY, false, (0.0, 0.0), scale, angle);
                Source::Pixels(area, photocraft_compose::pattern::render(&tile, &place, area))
            }
        }
        "history" => {
            // A History panel row `state` or a `snapshot`, else the History Brush's source.
            history_doc = crate::history_source::paint_source(st, p, CMD)?;
            if !crate::history_source::same_mode_and_depth(st, &history_doc) {
                return Err(EngineError::Other(
                    "Fill with History needs a source of the document's colour mode and bit depth: set a matching source in the History panel".into(),
                ));
            }
            match crate::channel_cmds::read_target_surface(history_doc.as_ref(), id, p) {
                Ok(src) => Source::Surface(src),
                // A pixel layer the source state lacks (a new, duplicated or flattened layer) counts as transparent
                // there, as in the reference application; the Background (after Flatten Image) takes white, not the
                // background colour (#17465). Masks and channels the source lacks stay an error.
                Err(_)
                    if let Some(lid) =
                        id.filter(|&l| crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels && history_doc.layer(l).is_none()) =>
                {
                    Source::Color(if st.doc.is_background(lid) { [1.0; 4] } else { [0.0; 4] })
                }
                Err(_) => return Err(EngineError::Other("the target did not exist (as pixels, a mask or a channel) in that history state".into())),
            }
        }
        "contentAware" => {
            let sel = sel.as_ref().ok_or_else(|| EngineError::Other("Content-Aware fill needs a selection".into()))?;
            if channel || crate::commands::is_mask_target(p) {
                return Err(EngineError::Other("Content-Aware fill works on layer pixels only".into()));
            }
            let adapt = flag(p, "colorAdaptation", true)?;
            let scale = flag(p, "scaleAdaptation", false)?;
            let mirror = flag(p, "mirror", false)?;
            let rotate = flag(p, "rotationAdaptation", false)?;
            let lid = id.ok_or_else(|| EngineError::Other("no active layer".into()))?;
            let surf = st.doc.layer(lid).and_then(|l| l.surface()).ok_or_else(|| EngineError::Other("Content-Aware fill needs a pixel layer".into()))?;
            let seed = p.get("seed").and_then(Value::as_u64).unwrap_or(1);
            // The native Boolean enables quarter-turn candidates, within the existing mosaic cap.
            let rotations = if rotate { photocraft_algo::content_aware::rotation_level("full") } else { Vec::new() };
            let options = FillOptions { rotations, scale, mirror, ..content_aware_options(adapt, seed) };
            content_aware(surf, sel, doc_bounds, &options)?
        }
        _ => return Err(bad(format!("unknown contents `{contents}`"))),
    };
    // The reference writes a colour's one grey into every ink channel; it is not split into inks.
    let remembered = if contents == "color" { remembered_color(s, p, &source) } else { None };
    // A colour filled into the Quick Mask of a Grayscale, CMYK or Lab document becomes its grey through the grey
    // profile, as the reference writes it: (200,30,30) gives 104, not the RGB weights' 81 (#17487); RGB takes 0.30/0.59/0.11 (#17485).
    let source = match source {
        Source::Color(c) | Source::Cmyk { rgba: c, .. } if inks && matches!(contents, "foreground" | "background" | "color") => {
            Source::Color(multichannel_grey(s, c))
        }
        Source::Color(c) | Source::Cmyk { rgba: c, .. } if matches!(contents, "foreground" | "background" | "color") => match quick_mask_gray(s, p, c) {
            Some(g) => Source::Color(g),
            None => source,
        },
        source => source,
    };
    // One colour fills as its nearest table entry, uniform over the area, with no dither.
    let source = match (&table, source) {
        (Some(t), Source::Color(c) | Source::Cmyk { rgba: c, .. }) => Source::Color(table_color(t, c)),
        (_, source) => source,
    };
    if !area.is_empty() {
        // The document's own CMYK profile converts the fill colour, like the compositor and brush.
        let cmyk = crate::brush_cmds::doc_cmyk_space(s);
        photocraft_color::convert::with_cmyk_space(cmyk.as_ref(), || {
            s.edit("Fill", |doc, _| {
                let sel = doc.selection.clone();
                if inks {
                    let blend = Blend { mode, opacity, keep_alpha: false, restore, threshold: false };
                    // A pattern reaches the first ink only; the others come out white, as the reference fills them.
                    let white = Source::Color([1.0; 4]);
                    for (k, surf) in photocraft_engine_core::multichannel_cmds::inks_mut(doc).enumerate() {
                        let src = if k > 0 && matches!(source, Source::Pixels(..)) { &white } else { &source };
                        ink_fill(surf, area, src, sel.as_ref(), blend)?;
                    }
                    return Ok(());
                }
                let (surf, lock) = crate::channel_cmds::target_surface(doc, id, p)?;
                let pre = table.as_ref().map(|_| surf.clone());
                blend_into(surf, area, &source, sel.as_ref(), Blend { mode, opacity, keep_alpha: preserve || lock, restore, threshold })?;
                if bitmap {
                    snap_black_white(surf, area, sel.as_ref())?;
                }
                // Patterns, history, Content-Aware and the other blend modes snap per pixel.
                if let (Some(t), Some(pre)) = (&table, &pre) {
                    keep_in_color_table(t, pre, surf, area, preserve || lock);
                }
                Ok(())
            })
        })?;
    }
    if let Some(entry) = remembered
        && s.prefs().dialogs.get(REMEMBERED_COLOR) != Some(&entry)
    {
        s.prefs.edit(|prefs| prefs.dialogs.insert(REMEMBERED_COLOR.into(), entry));
    }
    Ok(out)
}

/// The colour table a fill on `p`'s target must stay inside: an Indexed Color document's, when the
/// target is layer pixels (masks and channels are gray, not indexed).
fn indexed_table(doc: &photocraft_doc::Document, p: &Value) -> Option<photocraft_doc::ColorTable> {
    let pixels = crate::channel_cmds::target_of(p) == crate::channel_cmds::Target::Pixels;
    doc.color_table.clone().filter(|t| pixels && doc.mode == ColorMode::Indexed && !t.colors.is_empty())
}

/// `c`'s colour as its nearest entry of `table`, keeping `c`'s alpha: Dissolve takes it as its odds,
/// and the per-pixel table step maps what a partly transparent colour blends to.
fn table_color(table: &photocraft_doc::ColorTable, c: [f32; 4]) -> [f32; 4] {
    let mut px = [[c[0], c[1], c[2], 1.0]];
    photocraft_algo::quantize::quantize(&mut px, 1, &table.colors, photocraft_algo::quantize::Dither::None, 0.0, table.transparent.map(usize::from));
    let [[r, g, b, _]] = px;
    [r, g, b, c[3]]
}

/// A fill colour as a Multichannel document takes it (#17479, #19721): its grey in the working Gray space of
/// Color Settings, the one value the reference writes into every channel (RGB 200,30,30 gives 82 with the default
/// Dot Gain 20 % and 104 with Gray Gamma 2.2; the Spot working space plays no part). A failed conversion keeps the colour.
fn multichannel_grey(s: &Session, c: [f32; 4]) -> [f32; 4] {
    use crate::color_cmds::ColorExt;
    let dst = s.color().working(ColorMode::Grayscale);
    let opts = craft_cms::TransformOptions { intent: craft_cms::Intent::RelativeColorimetric, bpc: true, ..Default::default() };
    let Ok(t) = craft_cms::cached(&s.color().working(ColorMode::Rgb), &dst, opts) else { return c };
    let mut out = [0.0f32; 16];
    if t.eval(&[c[0], c[1], c[2]], &mut out).is_err() || !out[0].is_finite() {
        return c;
    }
    let g = out[0].clamp(0.0, 1.0);
    [g, g, g, c[3]]
}

/// Blends `src` into an ink channel, which stores density, as if over its tone. Normal blends linearly, so the
/// source is turned into density instead and the channel is filled as it is, solid tiles shared. Other modes turn
/// the channel into tone and back one tile at a time.
fn ink_fill(surf: &mut photocraft_raster::Surface, area: Rect, src: &Source, sel: Option<&photocraft_raster::Surface>, blend: Blend) -> Result<()> {
    let density = |c: [f32; 4]| [1.0 - c[0], 1.0 - c[1], 1.0 - c[2], c[3]];
    match src {
        Source::Color(c) if blend.mode == BlendMode::Normal => blend_into(surf, area, &Source::Color(density(*c)), sel, blend),
        Source::Pixels(r, px) if blend.mode == BlendMode::Normal => {
            blend_into(surf, area, &Source::Pixels(*r, px.iter().map(|c| density(*c)).collect()), sel, blend)
        }
        _ => {
            for tc in area.tiles() {
                let r = tc.rect().intersect(&area);
                invert(surf, r)?;
                blend_into(surf, r, src, sel, blend)?;
                invert(surf, r)?;
            }
            Ok(())
        }
    }
}

/// Inverts `area` of a channel (density to tone and back).
fn invert(surf: &mut photocraft_raster::Surface, area: Rect) -> Result<()> {
    let mut v = crate::allocation::read_region(surf, area, "filling a Multichannel channel")?;
    v.iter_mut().for_each(|x| *x = 1.0 - *x);
    surf.try_write_region(area, &v)?;
    Ok(())
}

/// The [`REMEMBERED_COLOR`] entry of a `color` fill: the colour as the caller picked it (not the grey a Grayscale
/// document or a Quick Mask writes), with the inks the caller gave; stored only once the fill succeeded. A fill without
/// a `color` param is the old foreground form and leaves it alone, as the other contents do.
fn remembered_color(s: &Session, p: &Value, source: &Source) -> Option<Value> {
    if p.get("color").is_none_or(Value::is_null) {
        return None;
    }
    let picked = color_param(CMD, p, "color", s.tools.foreground).ok()?;
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut entry = json!({ "color": format!("#{:02x}{:02x}{:02x}", byte(picked[0]), byte(picked[1]), byte(picked[2])) });
    if let Source::Cmyk { cmyk, .. } = source
        && p.get("colorCmyk").is_some_and(|v| !v.is_null())
    {
        entry["colorCmyk"] = json!(cmyk);
    }
    Some(entry)
}

/// The `script` param of a pattern fill: a [`SCRIPTS`](photocraft_compose::scripted_pattern::SCRIPTS) key, or none.
fn script(p: &Value) -> Result<Option<&'static str>> {
    use photocraft_compose::scripted_pattern::{SCRIPTS, script_key};
    match p.get("script") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => {
            let names = SCRIPTS.iter().map(|(k, _)| *k).collect::<Vec<_>>().join("|");
            script_key(name).map(Some).ok_or_else(|| bad(format!("unknown script `{name}` ({names})")))
        }
        Some(v) => Err(bad(format!("`script` must be a script name, not {v}"))),
    }
}

/// The scripted pattern `script` laid out over `area`, with its values from `p` (each clamped to its range, the factory
/// value when missing; a check box takes true or false) and an optional whole-number `seed` for the per-tile randomness.
fn scripted(
    p: &Value,
    script: &str,
    tile: &photocraft_compose::pattern::Tile,
    pat: &photocraft_doc::pattern::Pattern,
    area: photocraft_compose::scripted_pattern::Area,
) -> Result<Vec<[f32; 4]>> {
    use photocraft_compose::scripted_pattern::{MAX_PATH_TILES, SUPPORTED, ScriptError, controls, render};
    let unsupported = || bad(format!("the `{script}` script is not supported yet; only {} paint today", SUPPORTED.join(", ")));
    let controls = controls(script, pat.width, pat.height).ok_or_else(unsupported)?;
    let mut values = std::collections::HashMap::new();
    for c in &controls {
        let v = match p.get(c.key) {
            None | Some(Value::Null) => c.default,
            Some(Value::Bool(on)) if c.toggle => f64::from(u8::from(*on)),
            Some(v) if c.toggle => return Err(bad(format!("`{}` must be true or false, not {v}", c.key))),
            Some(v) => v.as_f64().filter(|v| v.is_finite()).ok_or_else(|| bad(format!("`{}` must be a number {}..{}, not {v}", c.key, c.min, c.max)))?,
        };
        values.insert(c.key, c.clamp(v));
    }
    let seed = match p.get("seed") {
        None | Some(Value::Null) => 1,
        Some(v) => v.as_u64().ok_or_else(|| bad(format!("`seed` must be a whole number, not {v}")))?,
    };
    let get = |k: &str| values.get(k).copied().unwrap_or_default();
    render(script, &get, seed, tile, (pat.width, pat.height), area).map_err(|e| match e {
        ScriptError::Unsupported => unsupported(),
        // Nothing painted rather than a path tiled only part of the way.
        ScriptError::TooManyTiles => EngineError::Other(format!(
            "the path takes more than {MAX_PATH_TILES} tiles over the area at this Pattern Scale and Spacing; nothing was filled. Use a larger pattern, scale or spacing, or a shorter path"
        )),
    })
}

/// The `path` param of a script that keeps to the selected path: the Paths panel's selection by name (`work`, `layer`
/// or a saved path's name), flattened; none without one.
fn script_path(s: &Session, p: &Value) -> Result<Option<Vec<photocraft_compose::scripted_pattern::Polyline>>> {
    match p.get("path") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => {
            let path = photocraft_engine_core::actions_edit_cmds::selected_recording_path(s, name).map_err(|_| bad(format!("no path named `{name}`")))?;
            Ok(Some(photocraft_compose::scripted_pattern::path_lines(path)))
        }
        Some(v) => Err(bad(format!("`path` must be a path name, not {v}"))),
    }
}

/// The path Place Along Path follows: the one `path` names, as the Paths panel selected it ("work", "layer" for the
/// active layer's shape path or vector mask, or a saved path's name). Without one nothing is filled.
fn selected_path(s: &Session, p: &Value) -> Result<photocraft_doc::Path> {
    const NONE: &str = "No path selected. Please select at least one path";
    let name = match p.get("path") {
        // A plain message, as it is the user's to act on: the reference application's alert names no parameter.
        None | Some(Value::Null) => return Err(EngineError::Other(NONE.into())),
        Some(Value::String(name)) => name.as_str(),
        Some(v) => return Err(bad(format!("`path` must be a path name, not {v}"))),
    };
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let path = match name {
        "work" => st.doc.work_path.as_ref(),
        "layer" => st.active_layer.and_then(|id| st.doc.layer(id)).and_then(|l| match &l.content {
            photocraft_doc::LayerContent::Shape(shape) => Some(&shape.path),
            _ => l.vector_mask.as_ref().map(|v| &v.path),
        }),
        name => st.doc.paths.iter().find(|q| q.name == name).map(|q| &q.path),
    };
    path.cloned().ok_or_else(|| EngineError::Other(NONE.into()))
}

/// The reference application refuses Fill on the Quick Mask with a colour-only blend mode, Preserve Transparency or
/// History contents, and leaves the channel as it was (#17489).
fn check_quick_mask(contents: &str, mode: BlendMode, preserve: bool) -> Result<()> {
    use BlendMode::*;
    if matches!(mode, Hue | Saturation | Color | Luminosity | DarkerColor | LighterColor) {
        return Err(bad(format!("{} is not available on the Quick Mask", mode.label())));
    }
    if preserve {
        return Err(bad("Preserve Transparency is not available on the Quick Mask"));
    }
    if contents == "history" {
        return Err(bad("History is not available on the Quick Mask"));
    }
    Ok(())
}

/// The grey a colour takes in the Quick Mask of an 8- or 16-bit Grayscale, CMYK or Lab document (the Grayscale
/// document's own swatch grey), or of an 8- or 16-bit RGB document (round(0.30 R + 0.59 G + 0.11 B), #17485). None
/// elsewhere: 32-bit documents and the other modes, which were not measured, keep the channel's own conversion.
fn quick_mask_gray(s: &Session, p: &Value, c: [f32; 4]) -> Option<[f32; 4]> {
    let doc = &s.active()?.doc;
    if crate::channel_cmds::target_of(p) != crate::channel_cmds::Target::QuickMask || doc.depth == SampleType::F32 {
        return None;
    }
    match doc.mode {
        ColorMode::Grayscale => Some(crate::color_cmds::swatch_in_doc(s, c)),
        ColorMode::Cmyk | ColorMode::Lab => crate::color_cmds::swatch_sgray(s, c),
        ColorMode::Rgb => rgb_quick_mask_gray(doc.depth, c),
        _ => None,
    }
}

/// An RGB colour's grey in the Quick Mask as the reference application writes it: round(0.30 R + 0.59 G + 0.11 B), so
/// pure red gives 77 where the channel's own Rec.601 conversion gives 76 (#17485). Both depths work in whole levels,
/// so the .5 cases round up.
fn rgb_quick_mask_gray(depth: SampleType, c: [f32; 4]) -> Option<[f32; 4]> {
    let g = match depth {
        SampleType::U8 => {
            let lv = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
            ((30 * lv(c[0]) + 59 * lv(c[1]) + 11 * lv(c[2]) + 50) / 100) as f32 / 255.0
        }
        SampleType::U16 => {
            let lv = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u32;
            ((30 * lv(c[0]) + 59 * lv(c[1]) + 11 * lv(c[2]) + 50) / 100) as f32 / 65535.0
        }
        _ => return None,
    };
    Some([g, g, g, c[3]])
}

/// A fill colour: the inks it was picked as when it was picked as CMYK (#4196), else plain sRGB.
fn color_source(s: &Session, c: [f32; 4], role: usize) -> Source<'static> {
    match s.tools.picked_role_cmyk(role) {
        Some(cmyk) if c[3] >= 1.0 => Source::Cmyk { rgba: c, cmyk },
        _ => Source::Color(c),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod mode_by_document_tests;

#[cfg(test)]
mod threshold_mode_tests;

#[cfg(test)]
mod pattern_phase_tests;

#[cfg(test)]
mod off_canvas_tests;

#[cfg(test)]
mod bitmap_threshold_tests;

#[cfg(test)]
mod duotone_multichannel_modes_tests;

#[cfg(test)]
mod grayscale_color_tests;

#[cfg(test)]
mod duotone_grey_value_tests;

#[cfg(test)]
#[path = "../fill_quick_mask_mode_gray_tests.rs"]
mod fill_quick_mask_mode_gray_tests;

#[cfg(test)]
mod artboard_area_tests;

#[cfg(test)]
#[path = "fill_dissolve_opacity_rounding_tests.rs"]
mod fill_dissolve_opacity_rounding_tests;

#[cfg(test)]
mod indexed_palette_tests;

#[cfg(test)]
mod multichannel_fill_tests;

#[cfg(test)]
mod multichannel_fill_grey_level_tests;

#[cfg(test)]
#[path = "../fill_quick_mask_gray_weights_tests.rs"]
mod fill_quick_mask_gray_weights_tests;

#[cfg(test)]
#[path = "../fill_history_missing_layer_tests.rs"]
mod fill_history_missing_layer_tests;
