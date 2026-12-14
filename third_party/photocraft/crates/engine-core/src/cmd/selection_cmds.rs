//! Select menu and selection tools: Magic Wand, Color Range, Modify
//! (expand/contract/border/smooth/feather), Grow, Similar, Lasso.
//! Selections are grayscale coverage surfaces clipped to the canvas.

use crate::color_cmds::ColorExt;
use photocraft_algo::selection::{self as sel, SelectionMode};
use photocraft_doc::Document;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

mod modify_window;

#[cfg(test)]
mod color_range_performance;
#[cfg(test)]
mod color_range_window_tests;
#[cfg(test)]
mod wand_color_mode_tests;
#[cfg(test)]
mod wand_group_target_tests;
#[cfg(test)]
mod wand_sample_size_tests;
#[cfg(test)]
mod wand_seed_outside_tests;

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}
fn has_selection(s: &Session) -> std::result::Result<(), String> {
    s.active().filter(|d| d.doc.selection.is_some()).map(|_| ()).ok_or_else(|| "no selection".into())
}

fn f(p: &Value, k: &str, d: f32) -> f32 {
    p.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32)
}
fn b(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn mode(p: &Value) -> SelectionMode {
    SelectionMode::parse(p.get("mode").and_then(Value::as_str).unwrap_or("replace"))
}

/// A Color Range replacement is scoped to the selection that was active when it opened.
/// Explicit add/subtract/intersect operations retain their normal selection-combine semantics.
fn scope_color_range(mask: &mut [f32], doc: &Document, area: Rect, m: SelectionMode) {
    if m != SelectionMode::Replace {
        return;
    }
    if let Some(selection) = doc.selection.as_ref() {
        let previous = sel::mask_from_surface(Some(selection), area);
        for (value, bound) in mask.iter_mut().zip(previous) {
            *value = value.min(bound);
        }
    }
}

/// RGBA pixels the tools sample: the composite, or the active layer.
fn sample_pixels(s: &Session, all_layers: bool, window: Option<Rect>) -> Result<(Rect, Vec<[f32; 4]>)> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let area = window.map_or(d.doc.bounds(), |r| r.intersect(&d.doc.bounds()));
    // Match the decoders' raster budget before either the layer or composite path allocates.
    let len = area.size().area();
    let max_bytes: u64 = if cfg!(target_pointer_width = "64") { 8 << 30 } else { 2 << 30 };
    if len > max_bytes / std::mem::size_of::<[f32; 4]>() as u64 {
        return Err(EngineError::Other("the canvas is too large to sample for a selection".into()));
    }
    if area.is_empty() {
        return Ok((area, Vec::new()));
    }
    let layer = d.active_layer.and_then(|id| d.doc.layer(id)).and_then(|l| l.surface());
    match (all_layers, layer) {
        (false, Some(surf)) => {
            let len = usize::try_from(len).map_err(|_| EngineError::Other("the canvas is too large to sample for a selection".into()))?;
            let mut px = crate::allocation::filled(len, [0.0f32; 4], "sampling pixels for a selection")?;
            surf.read_rgba_into(area, &mut px);
            Ok((area, px))
        }
        _ => {
            // The composite allocates inside compose; report a failure at its boundary.
            crate::allocation::checkpoint("sampling pixels for a selection")?;
            Ok((area, photocraft_compose::render(&d.doc, area).into_px()))
        }
    }
}

fn set_selection(s: &mut Session, label: &str, area: Rect, mask: Vec<f32>, m: SelectionMode) -> Result<Value> {
    let selected = s.edit(label, |doc, _| {
        doc.selection = sel::combine(doc.selection.as_ref(), &mask, area, m);
        Ok(doc.selection.is_some())
    })?;
    Ok(json!({ "selected": selected }))
}

fn current_mask(doc: &Document) -> (Rect, Vec<f32>) {
    let area = doc.bounds();
    (area, sel::mask_from_surface(doc.selection.as_ref(), area))
}

/// Grayscale the canvas is actually showing, as opaque RGBA, when that is not the colour
/// composite: a gray layer-mask view, or — with every colour channel hidden — the first
/// visible alpha, Quick Mask, or the active layer's mask. The Magic Wand selects from this
/// so a white alpha stays one region instead of breaking up along the RGB underneath.
fn shown_gray(s: &Session) -> Option<(Rect, Vec<[u8; 4]>)> {
    let st = s.active()?;
    let doc = &st.doc;
    let area = doc.bounds();
    let v = &st.channel_view;
    let colors_off = v.visible_colors(crate::channel_cmds::color_count(doc)) == 0;
    let surf = if let Some((mask, crate::mask_view_cmds::MaskViewMode::Gray)) = v.shown_layer_mask(doc) {
        &mask.surface
    } else if colors_off {
        if let Some(i) = (0..doc.channels.len()).find(|i| v.alpha_shown(*i)) {
            &doc.channels[i].surface
        } else if let Some(q) = doc.quick_mask.as_ref().filter(|_| !v.quick_mask_hidden) {
            &q.surface
        } else if let Some((mask, _)) = v.shown_layer_mask(doc) {
            &mask.surface
        } else {
            &st.active_layer.and_then(|id| doc.layer(id))?.mask.as_ref()?.surface
        }
    } else {
        return None;
    };
    Some((area, sel::rgba8_image(surf, area)))
}

/// 8-bit RGBA of the active layer (or the composite with `all_layers`) over the canvas. A layer
/// with no surface of its own -- a group, an adjustment -- reads as the composite whatever
/// `all_layers` says; the Magic Wand refuses its group case itself ([`WAND_GROUP_TARGET_ERROR`]),
/// and only when `sampleAllLayers` is off and no gray plane is shown, because the Paint Bucket and
/// the Background Eraser rely on this fallback (#11784).
pub fn sample_rgba8(s: &Session, all_layers: bool) -> Result<(Rect, Vec<[u8; 4]>)> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let area = d.doc.bounds();
    let layer = d.active_layer.and_then(|id| d.doc.layer(id)).and_then(|l| l.surface());
    match (all_layers, layer) {
        (false, Some(surf)) => Ok((area, sel::rgba8_image(surf, area))),
        _ => {
            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            Ok((area, photocraft_compose::render(&d.doc, area).px.iter().map(|p| p.map(q)).collect()))
        }
    }
}

/// The Magic Wand's picture in a document's own colour channels (#11785): the stored levels of
/// the active layer, `channels` of them per pixel with the alpha last.
struct DocumentChannels {
    area: Rect,
    levels: Vec<u8>,
    channels: usize,
    alpha: Option<usize>,
}

impl DocumentChannels {
    fn pixels(&self) -> sel::WandPixels<'_> {
        sel::WandPixels { area: self.area, data: &self.levels, channels: self.channels, alpha: self.alpha }
    }
}

/// What the wand measures its Tolerance on: the picture as 8-bit RGBA, or a document's own
/// stored colour channels with the bound that goes with them.
enum WandPicture {
    Rgba(Rect, Vec<[u8; 4]>),
    Channels(DocumentChannels),
}

/// The Magic Wand's sampling in an 8-bit Lab or CMYK document's own colour channels (#11785);
/// `None` when the wand samples the picture as 8-bit RGBA, as before.
///
/// The reference measures the wand's Tolerance on the channels a document is in, on a grey ramp
/// of ten 40 px blocks (100, 105, … 145) clicked on the 100 block, with Anti-alias off:
///
/// - Lab 8-bit: Tolerance 5 reaches only the 100 block and Tolerance 32 up to the 130 block,
///   while the RGB picture (steps of 5) reaches x 100-180 and x 100-380.
/// - CMYK 8-bit: Tolerance 5 reaches x 100-140 and Tolerance 32 x 100-340; the largest of the
///   four ink differences is what counts (#11785's re-measured, dither-free ramp and the ink
///   table in its comment 6705983844, which the tests fill directly so no profile is involved).
///
/// The rest of the table keeps today's sampling, because that is what it says: RGB and Grayscale
/// documents at 8, 16 and 32 bits, Lab and CMYK documents at 16 and 32 bits and Sample All Layers
/// are all marked *not measured* there.
fn wand_document_channels(s: &Session, all_layers: bool) -> Option<DocumentChannels> {
    let d = s.active()?;
    if all_layers || d.doc.depth != photocraft_doc::SampleType::U8 || !matches!(d.doc.mode, photocraft_doc::ColorMode::Lab | photocraft_doc::ColorMode::Cmyk) {
        return None;
    }
    let surf = d.active_layer.and_then(|id| d.doc.layer(id)).and_then(|l| l.surface())?;
    let fmt = surf.format();
    // The layer has to hold the document's model at 8 bits, and the wand compares at most four
    // colour channels and an alpha; anything else samples as the RGB picture.
    if fmt.mode != d.doc.mode || fmt.sample != photocraft_doc::SampleType::U8 || fmt.channels() > sel::MAX_WAND_CHANNELS {
        return None;
    }
    let area = d.doc.bounds();
    Some(DocumentChannels { area, levels: sel::stored_levels_planes(surf, area), channels: fmt.channels(), alpha: fmt.alpha.then_some(fmt.channels() - 1) })
}

/// The Magic Wand's `sampleSize` param: 1 (Point Sample, the default) or the side of the
/// averaged square, one of `sample_cmds::SAMPLE_SIZES`.
fn wand_sample_size(p: &Value) -> Result<u32> {
    use crate::sample_cmds::SAMPLE_SIZES;
    match p.get("sampleSize") {
        None | Some(Value::Null) => Ok(1),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| SAMPLE_SIZES.contains(n))
            .ok_or_else(|| EngineError::BadParams { cmd: "select.magicWand".into(), msg: format!("`sampleSize` = {v} must be one of {SAMPLE_SIZES:?}") }),
    }
}

/// The Sample Size reference colour: the average of the `size` by `size` square around the
/// clicked pixel (clipped to the picture), weighted by alpha so transparent pixels don't pull it,
/// with the clicked pixel's own alpha. Averaged in whatever channels the wand measures (RGB, or a
/// Lab or CMYK document's own). `None` for Point Sample, a seed outside the picture, or a square
/// with nothing opaque in it (the clicked pixel then stays the reference).
fn wand_average(px: &sel::WandPixels, (x, y): (i32, i32), size: u32) -> Option<[u8; sel::MAX_WAND_CHANNELS]> {
    let (area, ch) = (px.area, px.channels);
    if size <= 1 || !area.contains(x, y) || ch == 0 || ch > sel::MAX_WAND_CHANNELS {
        return None;
    }
    let square = crate::sample_cmds::sample_rect(f64::from(x), f64::from(y), size, area)?;
    let w = area.width() as usize;
    let at = |qx: i32, qy: i32| {
        let i = ((qy - area.y0) as usize * w + (qx - area.x0) as usize) * ch;
        px.data.get(i..i + ch)
    };
    let (mut sum, mut weight) = ([0u64; sel::MAX_WAND_CHANNELS], 0u64);
    for qy in square.y0..square.y1 {
        for qx in square.x0..square.x1 {
            let Some(p) = at(qx, qy) else { continue };
            let a = px.alpha.map_or(255, |a| u64::from(p[a]));
            for c in (0..ch).filter(|&c| Some(c) != px.alpha) {
                sum[c] += u64::from(p[c]) * a;
            }
            weight += a;
        }
    }
    let seed = at(x, y)?;
    (weight > 0).then(|| {
        let mut out = [0u8; sel::MAX_WAND_CHANNELS];
        for (c, o) in out.iter_mut().enumerate().take(ch) {
            *o = if Some(c) == px.alpha { seed[c] } else { ((sum[c] + weight / 2) / weight).min(255) as u8 };
        }
        out
    })
}

/// The reference's refusal of a Magic Wand click whose target is a layer group with Sample All
/// Layers off (#11784). The UI shows it in an error dialog with an OK button.
pub const WAND_GROUP_TARGET_ERROR: &str = "Could not use the magic wand because the target is a group.";

/// Is the targeted layer the group the reference case measured: a group with layers in it, not
/// inside another group and with no group inside it? An empty group and nested groups were not
/// measured and keep reading the composite, as before (#11784).
fn group_target(s: &Session) -> bool {
    s.active().is_some_and(|d| {
        let top = d.active_layer.and_then(|id| d.doc.layers.iter().find(|l| l.id == id));
        top.and_then(|l| l.children()).is_some_and(|c| !c.is_empty() && !c.iter().any(|l| l.is_group()))
    })
}

fn magic_wand(s: &mut Session, p: &Value) -> Result<Value> {
    let (x, y) = (f(p, "x", 0.0).floor() as i32, f(p, "y", 0.0).floor() as i32);
    let size = wand_sample_size(p)?;
    let all_layers = b(p, "sampleAllLayers", false);
    // What the Tolerance is measured on: a mask or alpha plane shown as the picture, else the
    // document's own channels where the reference measures them there (#11785), else the 8-bit
    // RGBA `sample_rgba8` also hands the Paint Bucket and the Magic Eraser.
    let picture = match shown_gray(s) {
        // A gray plane on show (a shown alpha, the Quick Mask or a layer mask) is the picture the
        // canvas is showing and the picture the wand reads. That is unchanged for a group target,
        // which the reference case did not measure.
        Some((area, img)) => WandPicture::Rgba(area, img),
        None => {
            // Check first, before anything is sampled: a refused click changes neither the
            // selection nor the history. `sample_rgba8`'s composite fallback stays as it is for
            // the Paint Bucket and the Background Eraser, which share it (#11784).
            if !all_layers && group_target(s) {
                return Err(EngineError::Other(WAND_GROUP_TARGET_ERROR.into()));
            }
            match wand_document_channels(s, all_layers) {
                Some(d) => WandPicture::Channels(d),
                None => {
                    let (area, img) = sample_rgba8(s, all_layers)?;
                    WandPicture::Rgba(area, img)
                }
            }
        }
    };
    let (pixels, bound) = match &picture {
        WandPicture::Rgba(area, img) => (sel::WandPixels::rgba(*area, img.as_flattened()), sel::WandBound::AtMost),
        WandPicture::Channels(d) => (d.pixels(), sel::WandBound::Below),
    };
    // Sample Size: the fill compares against the square's average instead of the clicked pixel;
    // the image itself stays as it is.
    let reference = wand_average(&pixels, (x, y), size);
    let m = mode(p);
    // Subtract and Intersect grow the region from the seed through the selection only (#11779).
    // A global match (Contiguous off) ignores the limit, so it skips the full-area mask.
    let contiguous = b(p, "contiguous", true);
    let within = (contiguous && matches!(m, SelectionMode::Subtract | SelectionMode::Intersect))
        .then(|| s.active().and_then(|st| st.doc.selection.as_ref()).map(|sel| sel::mask_from_surface(Some(sel), pixels.area)))
        .flatten();
    let how =
        sel::WandMatch { within: within.as_deref(), reference, ..sel::WandMatch::new(f(p, "tolerance", 32.0), contiguous, b(p, "antiAlias", true), bound) };
    let region = sel::wand_region_on(&pixels, (x, y), &how);
    drop(picture);
    let selected = s.edit("Magic Wand", |doc, _| {
        doc.selection = sel::combine_region(doc.selection.as_ref(), region.as_ref(), m);
        Ok(doc.selection.is_some())
    })?;
    Ok(json!({ "selected": selected }))
}

fn parse_color(p: &Value) -> [f32; 3] {
    match p.get("color") {
        Some(Value::Array(a)) if a.len() >= 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32),
        Some(Value::String(h)) => {
            let h = h.trim_start_matches('#');
            let c = |i: usize| h.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).map_or(0.0, |v| f32::from(v) / 255.0);
            [c(0), c(2), c(4)]
        }
        _ => [0.0; 3],
    }
}

/// Composite RGB (the profile the session shows the document's composite in) → CIE Lab D50.
fn lab_transform(s: &Session) -> Result<std::sync::Arc<craft_cms::Transform>> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    // An untagged document's composite is the working space (#14224), so the hue rows and the
    // sampled colours select what the canvas actually shows.
    let src = s.color().composite_profile(&d.doc);
    craft_cms::cached(&src, craft_cms::Builtin::LabD50.profile(), craft_cms::TransformOptions::default())
        .map_err(|e| EngineError::Other(format!("colour management: {e}")))
}

/// The Lab profile's normalised encoding (ICC v4) → L 0–100, a and b −128–127.
fn decode_lab(v: [f32; 3]) -> [f32; 3] {
    [v[0] * 100.0, v[1] * 255.0 - 128.0, v[2] * 255.0 - 128.0]
}

fn colour_to_lab(t: &craft_cms::Transform, rgb: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    // `t` is an RGB → Lab transform, which takes three values and gives three.
    let _ = t.eval(&rgb.map(|v| v.clamp(0.0, 1.0)), &mut out);
    decode_lab(out)
}

/// RGBA pixels → Lab + alpha (L, a, b, alpha).
fn pixels_to_lab(t: &craft_cms::Transform, px: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let src: Vec<[f32; 4]> = px.iter().map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0), p[2].clamp(0.0, 1.0), p[3]]).collect();
    let mut out = vec![[0.0f32; 4]; px.len()];
    // Whole RGBA pixels in and out of an RGB → Lab transform: never refused.
    let _ = t.convert_f32(src.as_flattened(), 4, out.as_flattened_mut(), 4, true);
    for p in &mut out {
        let [l, a, b] = decode_lab([p[0], p[1], p[2]]);
        *p = [l, a, b, p[3]];
    }
    out
}

/// Prepared Sampled Colors query shared by the command and its interactive preview.
/// Samples always come from the original document; reducing an image must not change them.
pub struct ColorRangeSamples {
    to_lab: std::sync::Arc<craft_cms::Transform>,
    range: sel::LabRange,
    grid: bool,
    fuzziness: f32,
    localized: Option<f32>,
    plus_at: Vec<(f32, f32)>,
}

impl ColorRangeSamples {
    /// Prepare the query without allocating a full-resolution composite. Point samples use
    /// exactly the same compositor/profile as the final selection.
    pub fn new(s: &Session, p: &Value) -> Result<Self> {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        let area = doc.bounds();
        let bad = |msg: String| EngineError::BadParams { cmd: "select.colorRange".into(), msg };
        let sample = |key: &str| -> Result<Vec<sel::RangeSample>> {
            let Some(pts) = p.get(key) else { return Ok(Vec::new()) };
            let pts = pts.as_array().ok_or_else(|| bad(format!("`{key}` must be [[x, y], …]")))?;
            let mut samples = Vec::new();
            for point in pts {
                let q = point.as_array().and_then(|v| match v.as_slice() {
                    [x, y] => Some((x.as_f64()?, y.as_f64()?)),
                    _ => None,
                });
                let Some((x, y)) = q.filter(|(x, y)| x.is_finite() && y.is_finite()) else {
                    return Err(bad(format!("bad point {point} in `{key}` (want [x, y])")));
                };
                let (x, y) = (x.floor() as i32, y.floor() as i32);
                if !area.contains(x, y) {
                    return Err(bad(format!("point [{x}, {y}] in `{key}` is outside the canvas")));
                }
                let r = Rect::from_xywh(x, y, 1, 1);
                let pixel = if !b(p, "sampleAllLayers", true) {
                    s.active().and_then(|d| d.active_layer.and_then(|id| d.doc.layer(id))).and_then(|l| l.surface()).map(|surf| {
                        let mut px = [[0.0; 4]];
                        surf.read_rgba_into(r, &mut px);
                        px[0]
                    })
                } else {
                    None
                };
                let px = match pixel {
                    Some(px) => px,
                    None => photocraft_compose::render(doc, r).px.first().copied().unwrap_or([0.0; 4]),
                };
                samples.push(sel::RangeSample { color: [px[0], px[1], px[2]], at: Some(((x - area.x0) as f32, (y - area.y0) as f32)) });
            }
            Ok(samples)
        };
        Self::with_samples(s, p, area, &sample("points")?, &sample("subtractPoints")?)
    }

    fn with_samples(s: &Session, p: &Value, area: Rect, plus: &[sel::RangeSample], minus: &[sel::RangeSample]) -> Result<Self> {
        let bad = |msg: String| EngineError::BadParams { cmd: "select.colorRange".into(), msg };
        let fuzz = |d: f32| f(p, "fuzziness", d).max(0.0);
        // The order the eyedropper clicks came in ("+" a point, "-" a subtracted point):
        // Photoshop applies them one after another. Without it, all additions come first.
        let order: Vec<bool> = match p.get("order") {
            None => std::iter::repeat_n(true, plus.len()).chain(std::iter::repeat_n(false, minus.len())).collect(),
            Some(o) => {
                let o = o.as_array().ok_or_else(|| bad("`order` must be a list of \"+\" and \"-\"".into()))?;
                let order = o
                    .iter()
                    .map(|v| match v.as_str() {
                        Some("+") => Ok(true),
                        Some("-") => Ok(false),
                        _ => Err(bad(format!("bad entry {v} in `order` (want \"+\" or \"-\")"))),
                    })
                    .collect::<Result<Vec<bool>>>()?;
                if order.iter().filter(|x| **x).count() != plus.len() || order.iter().filter(|x| !**x).count() != minus.len() {
                    return Err(bad("`order` must list each of `points` (\"+\") and `subtractPoints` (\"-\") once".into()));
                }
                order
            }
        };
        let mut fixed: Vec<[f32; 3]> = Vec::new();
        if let Some(cs) = p.get("colors") {
            let cs = cs.as_array().ok_or_else(|| bad("`colors` must be a list of colours".into()))?;
            fixed.extend(cs.iter().map(|c| parse_color(&json!({ "color": c }))));
        }
        if p.get("color").is_some() {
            fixed.push(parse_color(p));
        }
        // Localized Color Clusters: Range is a percentage of the canvas's longer side.
        let plus_at: Vec<(f32, f32)> = plus.iter().filter_map(|x| x.at).collect();
        let localized = if b(p, "localized", false) {
            if plus_at.is_empty() {
                return Err(bad("localized clusters need eyedropper `points`".into()));
            }
            Some(f(p, "range", 100.0).clamp(0.0, 100.0) / 100.0 * area.width().max(area.height()) as f32)
        } else {
            None
        };
        // Photoshop compares colours in Lab, through the document's profile
        // (sel::lab_range_coverage). The samples span one Lab box; "Add to Sample" grows it,
        // "Subtract from Sample" reshapes it (sel::LabRange::subtract).
        let to_lab = lab_transform(s)?;
        // 8-bit documents are compared on the 8-bit Lab grid, samples and pixels alike.
        let grid = s.active().is_some_and(|d| d.doc.depth == photocraft_doc::SampleType::U8);
        let q = |c: [f32; 3]| if grid { sel::quantize_lab8(c) } else { c };
        let colour_to_lab = |t: &craft_cms::Transform, c: [f32; 3]| q(colour_to_lab(t, c));
        let foreground = || {
            let [r, g, b, _] = s.tools.foreground;
            sel::LabRange::point(colour_to_lab(&to_lab, [r, g, b]))
        };
        let fixed_lab: Vec<[f32; 3]> = fixed.iter().map(|c| colour_to_lab(&to_lab, *c)).collect();
        let mut range = sel::LabRange::spanning(&fixed_lab);
        let (mut pi, mut mi) = (plus.iter(), minus.iter());
        for add in order {
            if add {
                if let Some(x) = pi.next() {
                    let c = colour_to_lab(&to_lab, x.color);
                    range = Some(range.map_or(sel::LabRange::point(c), |r| r.grow(&c)));
                }
            } else if let Some(x) = mi.next() {
                range = Some(range.unwrap_or_else(foreground).subtract(&colour_to_lab(&to_lab, x.color), fuzz(40.0)));
            }
        }
        let range = range.unwrap_or_else(foreground);
        Ok(Self { to_lab, range, grid, fuzziness: fuzz(40.0), localized, plus_at })
    }

    /// Coverage of a composite rectangle. `scale` is the original document pixels represented
    /// by one input pixel; `origin` is in original document pixels (for a visible canvas crop).
    pub fn coverage(&self, px: &[[f32; 4]], width: usize, scale: f32, origin: [f32; 2]) -> Vec<f32> {
        let mut lab = pixels_to_lab(&self.to_lab, px);
        if self.grid {
            for p in &mut lab {
                let [l, a, b] = sel::quantize_lab8([p[0], p[1], p[2]]);
                *p = [l, a, b, p[3]];
            }
        }
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        let points: Vec<_> = self.plus_at.iter().map(|(x, y)| ((x - origin[0]) / scale, (y - origin[1]) / scale)).collect();
        sel::color_range_lab(&lab, width, &self.range, self.fuzziness, self.grid, self.localized.map(|r| (r / scale, points.as_slice())))
    }
}

/// Replace refines the existing selection; no output outside its nonzero bounds survives.
fn color_range_area(doc: &Document, m: SelectionMode) -> Rect {
    let canvas = doc.bounds();
    let Some(selection) = doc.selection.as_ref().filter(|_| m == SelectionMode::Replace) else { return canvas };
    // content_bounds describes differences from the default, not implicit selected pixels.
    if selection.default_pixel().first().is_some_and(|v| *v != 0.0) {
        return canvas;
    }
    // content_bounds orders raw tile coordinates by their differences. Reject coordinates
    // outside the pixel-addressable range before those differences can overflow.
    let valid = (i32::MIN / photocraft_geom::TILE_SIZE)..=(i32::MAX / photocraft_geom::TILE_SIZE);
    if selection.tiles().any(|(tile, _)| !valid.contains(&tile.tx) || !valid.contains(&tile.ty)) {
        return canvas;
    }
    selection.content_bounds().intersect(&canvas)
}

fn color_range(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "select.colorRange";
    let bad = |msg: String| EngineError::BadParams { cmd: CMD.into(), msg };
    let preset = p.get("select").map_or(Some("sampledColors"), Value::as_str).ok_or_else(|| bad("`select` must be a string".into()))?;
    let invert = b(p, "invert", false);
    let selection_mode = mode(p);
    let fuzz = |d: f32| f(p, "fuzziness", d).max(0.0);
    // Photoshop's Detect Faces needs a face detector, which there is none of yet (#4455).
    if b(p, "detectFaces", false) {
        return Err(bad("detectFaces: face detection isn't available yet; select without it".into()));
    }
    let area = color_range_area(&s.active().ok_or(EngineError::NoDocument)?.doc, selection_mode);
    let (area, mut mask) = match preset {
        "sampledColors" => {
            let (area, px) = sample_pixels(s, b(p, "sampleAllLayers", true), Some(area))?;
            let w = area.width() as usize;
            // The dialog's eyedroppers: colours picked on the image, at their positions.
            // Like Photoshop's, they may sample anywhere on the canvas: an active selection only
            // limits the result (scope_color_range), not where colours are picked (#5244).
            let query = ColorRangeSamples::new(s, p)?;
            let mask = query.coverage(&px, w, 1.0, [area.x0 as f32, area.y0 as f32]);
            (area, mask)
        }
        "reds" | "yellows" | "greens" | "cyans" | "blues" | "magentas" => {
            let center = match preset {
                "reds" => 0.0,
                "yellows" => 60.0,
                "greens" => 120.0,
                "cyans" => 180.0,
                "blues" => 240.0,
                _ => 300.0,
            };
            let (area, px) = sample_pixels(s, b(p, "sampleAllLayers", true), Some(area))?;
            (area, sel::hue_range(&px, center))
        }
        "skinTones" => {
            let (area, px) = sample_pixels(s, b(p, "sampleAllLayers", true), Some(area))?;
            (area, sel::skin_tones(&px, fuzz(40.0).min(200.0)))
        }
        "highlights" | "midtones" | "shadows" => {
            // Range in levels (Highlights / Shadows: one value, Midtones: [low, high]); Fuzziness
            // is a percentage of the tonal scale.
            let level = |v: &Value| v.as_f64().filter(|x| (0.0..=255.0).contains(x)).map(|x| x as f32);
            let r = p.get("tonalRange");
            let (lo, hi) = match (preset, r) {
                ("shadows", None) => (0.0, 65.0),
                ("highlights", None) => (190.0, 255.0),
                (_, None) => (105.0, 150.0),
                ("shadows", Some(v)) => (0.0, level(v).ok_or_else(|| bad(format!("tonalRange: want a level 0..255 (got {v})")))?),
                ("highlights", Some(v)) => (level(v).ok_or_else(|| bad(format!("tonalRange: want a level 0..255 (got {v})")))?, 255.0),
                (_, Some(v)) => v
                    .as_array()
                    .and_then(|a| match a.as_slice() {
                        [l, h] => Some((level(l)?, level(h)?)),
                        _ => None,
                    })
                    .filter(|(l, h)| l <= h)
                    .ok_or_else(|| bad(format!("tonalRange: want [low, high] levels 0..255 (got {v})")))?,
            };
            let (area, px) = sample_pixels(s, b(p, "sampleAllLayers", true), Some(area))?;
            (area, sel::tone_range(&px, lo, hi, fuzz(20.0).min(100.0) / 100.0 * 255.0))
        }
        "outOfGamut" => {
            // Pixels the current proof setup (View › Proof Setup) can't reproduce, as the gamut
            // warning shows them: judged on the composite, in the space the canvas shows it in
            // (#14224), so the selection marks the same pixels the warning marks.
            let d = s.active().ok_or(EngineError::NoDocument)?;
            let pv = s.color().proof(d.doc.id);
            let (m, _) = s.color().gamut_mask(&d.doc, &pv.setup, pv.gamut_threshold)?;
            (d.doc.bounds(), m.iter().map(|v| f32::from(*v) / 255.0).collect())
        }
        other => {
            return Err(bad(format!(
                "unknown select `{other}` (sampledColors, reds, yellows, greens, cyans, blues, magentas, highlights, midtones, shadows, skinTones, outOfGamut)"
            )));
        }
    };
    if invert {
        for v in &mut mask {
            *v = 1.0 - *v;
        }
    }
    // Invert the colour result first, then constrain it to the original selection.
    // Add mode must still be able to extend an existing selection intentionally.
    scope_color_range(&mut mask, &s.active().ok_or(EngineError::NoDocument)?.doc, area, selection_mode);
    set_selection(s, "Color Range", area, mask, selection_mode)
}

fn modify(s: &mut Session, p: &Value, op: &str) -> Result<Value> {
    // The dialogs' ranges (Photoshop's limits); anything else is refused, never clamped silently.
    let (min, max): (f32, f32) = match op {
        "border" => (1.0, 200.0),
        "feather" => (0.1, 1000.0),
        _ => (1.0, 500.0),
    };
    let r = f(p, "radius", 1.0);
    // Below the dialog's minimum (a negative or zero radius, #993) or above its maximum is
    // refused: a clamp to 0 left the selection alone (Expand, Contract) or cleared it (Border)
    // while reporting success.
    if !(min..=max).contains(&r) {
        return Err(EngineError::BadParams { cmd: format!("select.modify.{op}"), msg: format!("radius must be a number in {min}..{max}") });
    }
    // Photoshop's "Apply effect at canvas bounds": when on, the canvas edge is a selection edge
    // (Select All then Contract shrinks from the edges); when off, the selection is taken to
    // continue past the canvas. Border has no such option: its band always follows the canvas edge,
    // or a Select All would border to nothing.
    let at_bounds = op == "border" || b(p, "applyAtCanvasBounds", false);
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let canvas = doc.bounds();
    if canvas.size().area() > MAX_MODIFY_PIXELS as u64 {
        return Err(EngineError::BadParams { cmd: format!("select.modify.{op}"), msg: "the selection is too large to modify".into() });
    }
    // Feather's reach comes from its kernel. The other operations reach at most ceil(r).
    let reach = if op == "feather" { sel::feather_reach(r) } else { r.ceil() as usize };
    // Keep both mask conversion and tiled replacement within the affected region. The
    // zero halo makes internal window edges inert; nonzero edges can only be canvas edges,
    // so the existing Apply effect at canvas bounds padding still has the same meaning.
    let area = modify_window::area(doc, reach as f32);
    let m = sel::mask_from_surface(doc.selection.as_ref(), area);
    let (w, h) = (area.width() as usize, area.height() as usize);
    // A margin past the reach keeps the padded edge out of reach. A selection clear of the
    // canvas edge needs none: both readings agree there.
    let pad = if touches_edge(&m, w, h) { reach.saturating_add(2) } else { 0 };
    let grown = |n: usize| pad.checked_mul(2).and_then(|p| n.checked_add(p));
    let (Some(pw), Some(ph)) = (grown(w), grown(h)) else {
        return Err(EngineError::BadParams { cmd: format!("select.modify.{op}"), msg: "the selection is too large to modify".into() });
    };
    if pw.checked_mul(ph).is_none_or(|n| n > MAX_MODIFY_PIXELS) {
        return Err(EngineError::BadParams { cmd: format!("select.modify.{op}"), msg: "the selection is too large to modify".into() });
    }
    // Unpadded (the usual case) the mask is used as it is: two serial full-canvas copies were
    // most of a 24 MP Feather or Smooth (#211).
    let padded = if pad == 0 { m } else { pad_mask(&m, w, h, pad, at_bounds) };
    let out = match op {
        "expand" => sel::expand(&padded, pw, ph, r),
        "contract" => sel::contract(&padded, pw, ph, r),
        "border" => sel::border(&padded, pw, ph, r),
        "smooth" => sel::smooth(&padded, pw, ph, r),
        _ => sel::feather(&padded, pw, ph, r),
    };
    let out = if pad == 0 { out } else { crop_mask(&out, pw, pad, w, h) };
    let label = match op {
        "expand" => "Expand Selection",
        "contract" => "Contract Selection",
        "border" => "Border Selection",
        "smooth" => "Smooth Selection",
        _ => "Feather Selection",
    };
    set_selection(s, label, area, out, SelectionMode::Replace)
}

/// The largest padded mask Modify works on (a 300000 × 300000 canvas is 9e10 pixels; this caps a
/// padded copy at ~4 GB of f32, beyond which the edit is refused rather than aborting on allocation).
const MAX_MODIFY_PIXELS: usize = 1 << 30;

/// Whether any pixel on the outermost rows or columns of `m` (`w`×`h`) is selected.
fn touches_edge(m: &[f32], w: usize, h: usize) -> bool {
    let sel = |x: usize, y: usize| m.get(y * w + x).is_some_and(|v| *v > 0.0);
    (0..w).any(|x| sel(x, 0) || sel(x, h.saturating_sub(1))) || (0..h).any(|y| sel(0, y) || sel(w.saturating_sub(1), y))
}

/// `m` (`w`×`h`) with a `pad`-pixel margin: unselected when `outside_empty`, else the nearest
/// edge pixel repeated (the selection continues past the canvas).
fn pad_mask(m: &[f32], w: usize, h: usize, pad: usize, outside_empty: bool) -> Vec<f32> {
    let pw = w + 2 * pad;
    let mut out = vec![0.0f32; pw * (h + 2 * pad)];
    if w == 0 || h == 0 {
        return out;
    }
    // Row by row (a copy and two fills), not sample by sample (#211).
    for (py, row) in out.chunks_exact_mut(pw).enumerate() {
        if outside_empty && !(pad..pad + h).contains(&py) {
            continue;
        }
        let y = py.saturating_sub(pad).min(h - 1);
        let (Some(src), Some((left, rest))) = (m.get(y * w..(y + 1) * w), row.split_at_mut_checked(pad)) else { continue };
        let Some((mid, right)) = rest.split_at_mut_checked(w) else { continue };
        mid.copy_from_slice(src);
        if !outside_empty {
            left.fill(src.first().copied().unwrap_or(0.0));
            right.fill(src.last().copied().unwrap_or(0.0));
        }
    }
    out
}

/// The `w`×`h` centre of a mask padded by `pad_mask`.
fn crop_mask(m: &[f32], pw: usize, pad: usize, w: usize, h: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(w.saturating_mul(h));
    for row in m.chunks_exact(pw.max(1)).skip(pad).take(h) {
        out.extend_from_slice(row.get(pad..pad + w).unwrap_or_default());
    }
    out
}

/// Pushes a pixel onto the grow frontier, reporting an allocation failure instead of aborting.
fn try_push(stack: &mut Vec<usize>, i: usize) -> Result<()> {
    crate::allocation::try_push(stack, i, "growing a selection")
}

/// Grow (contiguous) / Similar (anywhere): pixels whose colour lies within
/// tolerance of any selected pixel (indexed via ColorMatcher BVH).
fn grow_similar(s: &mut Session, p: &Value, contiguous: bool) -> Result<Value> {
    let tol = f(p, "tolerance", 32.0) / 255.0;
    let (area, px) = sample_pixels(s, b(p, "sampleAllLayers", false), None)?;
    let (_, m) = current_mask(&s.active().ok_or(EngineError::NoDocument)?.doc);
    let matcher =
        sel::ColorMatcher::new(px.iter().zip(&m).filter_map(|(q, v)| (*v >= 0.5).then_some(*q)), tol).map_err(|message| EngineError::Other(message.into()))?;
    if matcher.is_empty() {
        return Err(EngineError::Other("selection is empty".into()));
    }
    let (w, h) = (area.width() as usize, area.height() as usize);
    let mut out = crate::allocation::filled(m.len(), 0.0f32, "growing a selection")?;
    for (o, v) in out.iter_mut().zip(&m) {
        *o = if *v >= 0.5 { 1.0 } else { 0.0 };
    }
    if contiguous {
        // Frontier stack: only push selected pixels adjacent to at least one unselected pixel.
        // Every push goes through `try_push` so a canvas-sized stack fails instead of aborting.
        let mut stack: Vec<usize> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if out[i] == 0.0 {
                    continue;
                }
                let has_unselected_neighbor =
                    (x > 0 && out[i - 1] == 0.0) || (x + 1 < w && out[i + 1] == 0.0) || (y > 0 && out[i - w] == 0.0) || (y + 1 < h && out[i + w] == 0.0);
                if has_unselected_neighbor {
                    try_push(&mut stack, i)?;
                }
            }
        }
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let n = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            for j in n.into_iter().flatten() {
                if out[j] == 0.0 && matcher.matches(px[j]) {
                    out[j] = 1.0;
                    try_push(&mut stack, j)?;
                }
            }
        }
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            out.par_iter_mut().zip(px.par_iter()).for_each(|(o, q)| {
                if *o == 0.0 && matcher.matches(*q) {
                    *o = 1.0;
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        for (o, q) in out.iter_mut().zip(&px) {
            if *o == 0.0 && matcher.matches(*q) {
                *o = 1.0;
            }
        }
    }
    set_selection(s, if contiguous { "Grow" } else { "Similar" }, area, out, SelectionMode::Replace)
}

fn lasso(s: &mut Session, p: &Value) -> Result<Value> {
    let pts: Vec<(f32, f32)> = p
        .get("points")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|q| Some((q.get(0)?.as_f64()? as f32, q.get(1)?.as_f64()? as f32))).collect())
        .unwrap_or_default();
    // The Polygonal Lasso closes two points into a line that selects nothing (#18113); other outlines need an area.
    if pts.len() < 3 && !(pts.len() == 2 && b(p, "polygonal", false)) {
        return Err(EngineError::BadParams { cmd: "select.lasso".into(), msg: "needs at least 3 points (2 with polygonal)".into() });
    }
    // The History step is named after the tool: the Polygonal Lasso sends `polygonal` (Photoshop).
    // The Patch and Content-Aware Move tools draw with this command and send their own name as
    // `historyName`, so the plain Lasso tool keeps "Lasso".
    // A bad name is refused even when `polygonal` picks the step's name.
    let named = match p.get("historyName") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) if history_name(n).is_some() => history_name(n),
        Some(_) => {
            let msg = "historyName must be 1-64 characters with a visible one, and no control, line-break or hidden format characters";
            return Err(EngineError::BadParams { cmd: "select.lasso".into(), msg: msg.into() });
        }
    };
    let step = if b(p, "polygonal", false) { "Polygonal Lasso" } else { named.unwrap_or("Lasso") };
    polygon_selection(s, "select.lasso", step, &pts, p)
}

/// The History step name for `historyName` `n`: refused when it has a control or line-break
/// character anywhere; otherwise without its invisible end padding (see
/// [`photocraft_plugins::manifest::trim_name`]), so a name that looks like "Patch Tool" is "Patch Tool",
/// and then held to the plug-in menu-label rule.
fn history_name(n: &str) -> Option<&str> {
    if n.chars().any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}')) {
        return None;
    }
    let t = photocraft_plugins::manifest::trim_name(n);
    photocraft_plugins::manifest::printable_name(t).then_some(t)
}

/// Selects the polygon `pts` with the lasso tools' `mode`, `antiAlias` and `feather` params, as
/// one history step called `label`.
pub(crate) fn polygon_selection(s: &mut Session, cmd: &str, label: &str, pts: &[(f32, f32)], p: &Value) -> Result<Value> {
    let feather = f(p, "feather", 0.0);
    // Select › Modify › Feather's range.
    if !(0.0..=1000.0).contains(&feather) {
        return Err(EngineError::BadParams { cmd: cmd.into(), msg: "feather must be a number in 0..1000".into() });
    }
    let area = s.active().ok_or(EngineError::NoDocument)?.doc.bounds();
    if feather > 0.0 {
        let (mut lo, mut hi) = ((f32::INFINITY, f32::INFINITY), (f32::NEG_INFINITY, f32::NEG_INFINITY));
        for &(x, y) in pts {
            if x.is_finite() && y.is_finite() {
                lo = (lo.0.min(x), lo.1.min(y));
                hi = (hi.0.max(x), hi.1.max(y));
            }
        }
        let bounds = if lo.0 <= hi.0 && lo.1 <= hi.1 {
            Rect::new(lo.0.floor() as i32, lo.1.floor() as i32, hi.0.ceil() as i32, hi.1.ceil() as i32)
        } else {
            Rect::EMPTY
        };
        let window = feather_window(bounds, area, feather);
        let mask = sel::polygon_window(pts, area, window, b(p, "antiAlias", true));
        let mask = sel::feather(&mask, window.width() as usize, window.height() as usize, feather);
        let selected = s.edit(label, |doc, _| {
            doc.selection = combine_band(doc.selection.as_ref(), &mask, window, mode(p));
            Ok(doc.selection.is_some())
        })?;
        return Ok(json!({ "selected": selected }));
    }
    // Only the rows the polygon spans (#4532): rows outside it are empty, and full-width rows
    // keep `polygon`'s coverage bit-identical (its x arithmetic is relative to the area's left
    // edge; its y samples are whole rows plus the same sub-row fractions). Points on the
    // pasteboard widen the area, so the part past the canvas edge stays selected (#18117).
    let band = polygon_rows(pts, lasso_area(pts, area));
    let anti_alias = b(p, "antiAlias", true);
    let mut mask = sel::polygon(pts, band, anti_alias);
    // Past the left or top edge the wider area moves the rasteriser's origin, which can shift an
    // anti-aliased edge pixel by one level. The canvas part is rasterised over the canvas as
    // before, so Fill and Delete keep today's result there.
    if band.x0 < area.x0 || band.y0 < area.y0 {
        let inner = polygon_rows(pts, area);
        if !inner.is_empty() {
            let (w, iw) = (band.width() as usize, inner.width() as usize);
            let (dx, dy) = ((inner.x0 - band.x0) as usize, (inner.y0 - band.y0) as usize);
            for (r, row) in sel::polygon(pts, inner, anti_alias).chunks_exact(iw).enumerate() {
                let at = (dy + r) * w + dx;
                mask[at..at + iw].copy_from_slice(row);
            }
        }
    }
    let m = mode(p);
    let selected = s.edit(label, |doc, _| {
        doc.selection = combine_band(doc.selection.as_ref(), &mask, band, m);
        Ok(doc.selection.is_some())
    })?;
    Ok(json!({ "selected": selected }))
}

/// How far past each canvas edge a lasso selection reaches, at least: the pasteboard around a small
/// canvas at 100 % zoom.
const LASSO_REACH_MIN: i32 = 1024;
/// How far past each canvas edge a lasso selection reaches, at most, so a polygon far off the
/// canvas keeps its mask bounded.
const LASSO_REACH_MAX: i32 = 8192;

/// The area a lasso polygon `pts` is rasterised over (#18117): `canvas` widened to the polygon's
/// points, up to the canvas's own width and height past each edge (within
/// [`LASSO_REACH_MIN`]..=[`LASSO_REACH_MAX`]). A polygon inside the canvas gets the canvas itself,
/// and one past its right or bottom edge keeps the canvas's left and top edges, so their coverage
/// stays bit-identical.
fn lasso_area(pts: &[(f32, f32)], canvas: Rect) -> Rect {
    let reach = |side: u32| i32::try_from(side).unwrap_or(i32::MAX).clamp(LASSO_REACH_MIN, LASSO_REACH_MAX);
    let (rx, ry) = (reach(canvas.width()), reach(canvas.height()));
    let limit = Rect::new(canvas.x0.saturating_sub(rx), canvas.y0.saturating_sub(ry), canvas.x1.saturating_add(rx), canvas.y1.saturating_add(ry));
    let finite = pts.iter().filter(|q| q.0.is_finite() && q.1.is_finite());
    let (lo, hi) = finite.fold(((f32::INFINITY, f32::INFINITY), (f32::NEG_INFINITY, f32::NEG_INFINITY)), |(lo, hi), &(x, y)| {
        ((lo.0.min(x), lo.1.min(y)), (hi.0.max(x), hi.1.max(y)))
    });
    if lo.0 > hi.0 {
        return canvas;
    }
    // Clamped before the cast, so a point far past the limit can't wrap.
    let clamp = |v: f32, a: i32, b: i32| v.clamp(a as f32, b as f32) as i32;
    let x = |v: f32| clamp(v, limit.x0, limit.x1);
    let y = |v: f32| clamp(v, limit.y0, limit.y1);
    canvas.union(&Rect::new(x(lo.0.floor()), y(lo.1.floor()), x(hi.0.ceil()), y(hi.1.ceil())))
}

/// The full-width rows of `area` that points `pts` span (empty when none are finite).
fn polygon_rows(pts: &[(f32, f32)], area: Rect) -> Rect {
    let ys = pts.iter().map(|p| p.1).filter(|y| y.is_finite());
    let (lo, hi) = ys.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), y| (lo.min(y), hi.max(y)));
    if lo > hi {
        return Rect::EMPTY;
    }
    let clamp = |v: f32| v.clamp(area.y0 as f32, area.y1 as f32) as i32;
    let (y0, y1) = (clamp(lo.floor()), clamp(hi.ceil() + 1.0));
    if y0 >= y1 { Rect::EMPTY } else { Rect::new(area.x0, y0, area.x1, y1) }
}

/// [`sel::combine`] of a mask covering only `band` (zero elsewhere), giving exactly what the
/// whole-canvas combine gives: Replace and Intersect are empty outside the band, and Add and
/// Subtract keep the old selection there.
pub(crate) fn combine_band(old: Option<&Surface>, mask: &[f32], band: Rect, m: SelectionMode) -> Option<Surface> {
    sel::combine_band(old, mask, band, m)
}

/// Keep dense feather masks local to the drawn shape. Clip before inflating: pixels outside
/// the canvas never contribute to the original full-canvas blur, even near a canvas edge.
pub(crate) fn feather_window(bounds: Rect, canvas: Rect, feather: f32) -> Rect {
    let bounds = bounds.intersect(&canvas);
    if bounds.is_empty() {
        return Rect::EMPTY;
    }
    let reach = i32::try_from(sel::feather_reach(feather)).unwrap_or(i32::MAX);
    bounds.inflate(reach.saturating_add(1)).intersect(&canvas)
}

macro_rules! spec {
    ($id:literal, $label:literal, [$($m:literal),*], $params:literal, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[$($m),*], shortcut: None, params: $params, enabled: $en, run: $run, journal: true }
    };
}

/// Selection command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "select.magicWand",
            "Magic Wand",
            [],
            r##"{"x":px,"y":px,"tolerance":0..255=32,"contiguous":bool=true,"antiAlias":bool=true,"sampleAllLayers":bool=false,"sampleSize":1|3|5|11|31|51|101=1,"mode":"replace|add|subtract|intersect"="replace"} (samples the visible alpha, Quick Mask, or layer mask when that is the picture; an 8-bit Lab or CMYK document with sampleAllLayers off measures it on the active layer's own stored channels: Lightness/a/b, or the four inks with the largest difference counting; sampleAllLayers samples the RGB composite; a top-level group target that holds layers and no nested group, with sampleAllLayers false and no alpha, Quick Mask or layer mask shown as the picture, is refused, and the selection and history stay as they are (an empty or nested group still selects, not measured); sampleSize 1 is Point Sample, else the side of the averaged square)"##,
            has_doc,
            magic_wand
        ),
        spec!(
            "select.colorRange",
            "Color Range…",
            ["Select"],
            r##"{"select":"sampledColors|reds|yellows|greens|cyans|blues|magentas|highlights|midtones|shadows|skinTones|outOfGamut"="sampledColors","color":"#rrggbb"=foreground,"colors":["#rrggbb",…]?,"points":[[x,y],…]? (eyedropper samples),"subtractPoints":[[x,y],…]? (minus eyedropper),"order":["+"|"-",…]? (click order of points and subtractPoints; default all points first),"fuzziness":0..200=40 (tones: 0..100 %=20),"detectFaces":bool=false (not available yet: refused),"localized":bool=false,"range":0..100=100 (% of the longer side),"tonalRange":level|[lo,hi] (shadows 65, highlights 190, midtones [105,150]),"invert":bool=false,"sampleAllLayers":bool=true,"mode":"replace|add|subtract|intersect"="replace"}"##,
            has_doc,
            color_range
        ),
        spec!("select.modify.border", "Border…", ["Select", "Modify"], r##"{"radius":1..200=1}"##, has_selection, |s, p| modify(s, p, "border")),
        spec!("select.modify.smooth", "Smooth…", ["Select", "Modify"], r##"{"radius":1..500=1,"applyAtCanvasBounds":bool=false}"##, has_selection, |s, p| {
            modify(s, p, "smooth")
        }),
        spec!("select.modify.expand", "Expand…", ["Select", "Modify"], r##"{"radius":1..500=1,"applyAtCanvasBounds":bool=false}"##, has_selection, |s, p| {
            modify(s, p, "expand")
        }),
        spec!(
            "select.modify.contract",
            "Contract…",
            ["Select", "Modify"],
            r##"{"radius":1..500=1,"applyAtCanvasBounds":bool=false}"##,
            has_selection,
            |s, p| modify(s, p, "contract")
        ),
        spec!(
            "select.modify.feather",
            "Feather…",
            ["Select", "Modify"],
            r##"{"radius":0.1..1000=1,"applyAtCanvasBounds":bool=false}"##,
            has_selection,
            |s, p| modify(s, p, "feather")
        ),
        spec!("select.grow", "Grow", ["Select"], r##"{"tolerance":0..255=32,"sampleAllLayers":bool=false}"##, has_selection, |s, p| grow_similar(s, p, true)),
        spec!("select.similar", "Similar", ["Select"], r##"{"tolerance":0..255=32,"sampleAllLayers":bool=false}"##, has_selection, |s, p| grow_similar(
            s, p, false
        )),
        spec!(
            "select.lasso",
            "Lasso",
            [],
            r##"{"points":[[x,y],…],"mode":"replace|add|subtract|intersect"="replace","antiAlias":bool=true,"feather":px=0,"polygonal":bool=false,"historyName"?:text (1..64 characters with a visible one, no control, line-break or hidden format characters, invisible padding at the ends (spaces, joiners, fillers, blank Braille and other default-ignorable blanks, and selectors cut off by them) trimmed; the History step name when a tool other than the Lasso draws it, e.g. "Patch Tool"; default "Lasso")}"##,
            has_doc,
            lasso
        ),
    ]
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "polygon_lasso_off_canvas_selection_tests.rs"]
mod polygon_lasso_off_canvas_selection_tests;
