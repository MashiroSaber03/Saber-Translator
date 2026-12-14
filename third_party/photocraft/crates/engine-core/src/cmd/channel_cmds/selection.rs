use super::planes::{channel_format, next_alpha_name, plane_surface, read_plane};
use super::refs::{ChanRef, ResolvedSource, bad, doc_index, parse_ref, resolve_source};
use super::view::{ChannelTarget, QuickMaskOptions};
use super::{
    AlphaChannel, ColorIndicates, ColorMode, Document, EngineError, PixelFormat, Rect, Result, SelectionMode, Session, Surface, Value, json, operation, sel,
};
use crate::color_cmds::{ColorExt, cms_err, document_profile};
use craft_cms::TransformOptions;

pub(super) fn save_selection(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "select.saveSelection";
    let op = p.get("operation").and_then(Value::as_str).unwrap_or("new").to_string();
    if !matches!(op.as_str(), "new" | "replace" | "add" | "subtract" | "intersect") {
        return Err(bad(cmd, format!("unknown operation `{op}`")));
    }
    let di = doc_index(s, p, "document")?;
    let src = s.active().ok_or(EngineError::NoDocument)?;
    let area = src.doc.bounds();
    let selection = sel::mask_from_surface(src.doc.selection.as_ref(), area);
    if s.documents()[di].doc.size != src.doc.size {
        return Err(bad(cmd, "the destination document must have the same size"));
    }
    let channel = p.get("channel").cloned().unwrap_or(Value::Null);
    let name = p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).map(str::to_string);
    let prev = s.active_index();
    s.set_active(di);
    let r = s.edit("Save Selection", |doc, _| {
        let fmt = channel_format(doc);
        let existing = match &channel {
            Value::Null => None,
            Value::String(x) if x == "new" => None,
            v => match parse_ref(v, doc) {
                Some(ChanRef::Alpha(i)) if i < doc.channels.len() => Some(i),
                _ => return Err(bad(cmd, "`channel` must be \"new\" or an existing alpha channel")),
            },
        };
        match (existing, op.as_str()) {
            (None, _) | (_, "new") => {
                let name = name.clone().unwrap_or_else(|| next_alpha_name(doc, "Alpha"));
                doc.channels.push(AlphaChannel::new(name, plane_surface(&selection, area, fmt)));
                Ok(doc.channels.len() - 1)
            }
            (Some(i), op) => {
                // Combine selection strengths; a Selected Areas channel stores them inverted (#17641).
                let ch = &doc.channels[i];
                let old: Vec<f32> = read_plane(&ch.surface, area).into_iter().map(|v| ch.selection_strength(v)).collect();
                let vals: Vec<f32> = match op {
                    "add" => old.iter().zip(&selection).map(|(a, b)| a.max(*b)).collect(),
                    "subtract" => old.iter().zip(&selection).map(|(a, b)| (a - b).max(0.0)).collect(),
                    "intersect" => old.iter().zip(&selection).map(|(a, b)| a.min(*b)).collect(),
                    _ => selection.clone(),
                };
                let vals: Vec<f32> = vals.into_iter().map(|v| ch.selection_strength(v)).collect();
                doc.channels[i].surface = plane_surface(&vals, area, fmt);
                if let Some(n) = &name {
                    doc.channels[i].name = n.clone();
                }
                Ok(i)
            }
        }
    });
    if let Some(i) = prev {
        s.set_active(i);
    }
    let i = r?;
    let name = s.documents()[di].doc.channels[i].name.clone();
    Ok(json!({ "channel": i, "name": name, "document": di }))
}

/// The history name of `select.loadSelection` with `p`. The Layers panel names its layer by id (a thumbnail
/// ⌘-click, Select Pixels), and those loads take Photoshop's names (#16786): `Selection Change` for a shape's
/// path or a vector mask, `Load Selection` for another layer's transparency or a layer mask. Calls that don't
/// name a layer by id (Select › Load Selection) keep their names.
fn load_label(doc: &Document, p: &Value) -> &'static str {
    let channel = p.get("channel").and_then(|v| parse_ref(v, doc));
    let layer = p.get("layer").and_then(Value::as_u64).and_then(|id| doc.layer(super::LayerId(id)));
    match (channel, layer) {
        (Some(ChanRef::Transparency), Some(l)) if matches!(l.content, super::LayerContent::Shape(_)) => "Selection Change",
        (Some(ChanRef::Transparency), Some(l)) if !l.is_group() => "Load Selection",
        (Some(ChanRef::VectorMask), Some(l)) if l.vector_mask.is_some() => "Selection Change",
        (Some(ChanRef::Transparency), _) => "Load Transparency",
        (Some(ChanRef::LayerMask), None) => "Load Layer Mask",
        _ => "Load Selection",
    }
}

/// The composite of an RGB document as a luminosity selection, as Photoshop builds one: the composite converted
/// from the document's profile into the working gray (Edit › Color Settings › Gray) with the Color Settings
/// conversion options. The working gray decides how much each tone is selected: with Gray Gamma 2.2 (Adobe RGB's
/// tone curve) a middle grey loads about half selected, with a dot gain gray clearly less, and the 50 % ants move
/// with it. `None` for any other channel or document mode, which loads its values as before. Source: Greg Benz,
/// "How to optimize your gray working space for better luminosity masks" (gregbenzphotography.com).
///
/// Resolved on the calling thread (it needs the session's colour settings); [`Luminosity::gray`] reads and
/// converts the pixels, on a job's worker.
fn composite_luminosity(s: &Session, p: &Value, cmd: &str) -> Result<Option<Luminosity>> {
    let di = doc_index(s, p, "document")?;
    let Some(doc) = s.documents().get(di).map(|st| &st.doc) else { return Ok(None) };
    if doc.mode != ColorMode::Rgb || p.get("channel").and_then(|v| parse_ref(v, doc)) != Some(ChanRef::Composite) {
        return Ok(None);
    }
    // Invert applies to the gray, after the conversion, not to each colour plane.
    let mut plain = p.clone();
    if let Some(m) = plain.as_object_mut() {
        m.remove("invert");
    }
    let src = resolve_source(s, &plain, cmd, false)?;
    let color = s.color();
    let options = TransformOptions { intent: color.settings.intent(), bpc: color.settings.bpc, ..TransformOptions::default() };
    let transform = craft_cms::cached(&document_profile(doc), &color.working(ColorMode::Grayscale), options).map_err(cms_err)?;
    Ok(Some(Luminosity { src, transform, invert: p.get("invert").and_then(Value::as_bool).unwrap_or(false) }))
}

/// A composite luminosity load, resolved by [`composite_luminosity`].
struct Luminosity {
    src: ResolvedSource,
    transform: std::sync::Arc<craft_cms::Transform>,
    invert: bool,
}

impl Luminosity {
    /// The luminosity plane; `None` when the composite did not read as three planes (the caller
    /// then loads the channel's values).
    fn gray(&self, cmd: &str) -> Result<Option<Vec<f32>>> {
        // Pixels converted per call, so the interleaved RGB copy stays small.
        const BAND: usize = 1 << 16;
        let planes = self.src.planes(cmd)?;
        let [red, green, blue] = planes.as_slice() else { return Ok(None) };
        let mut gray = vec![0.0f32; red.len()];
        let mut rgb = Vec::with_capacity(BAND * 3);
        for (((out, r), g), b) in gray.chunks_mut(BAND).zip(red.chunks(BAND)).zip(green.chunks(BAND)).zip(blue.chunks(BAND)) {
            rgb.clear();
            rgb.extend(r.iter().zip(g).zip(b).flat_map(|((&r, &g), &b)| [r, g, b]));
            self.transform.convert_f32(&rgb, 3, out, 1, false).map_err(cms_err)?;
        }
        if self.invert {
            gray.iter_mut().for_each(|v| *v = 1.0 - *v);
        }
        Ok(Some(gray))
    }
}

pub(super) fn load_selection(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "select.loadSelection";
    let mode = match operation(p, "operation") {
        "new" | "replace" => SelectionMode::Replace,
        "add" => SelectionMode::Add,
        "subtract" => SelectionMode::Subtract,
        "intersect" => SelectionMode::Intersect,
        other => return Err(bad(cmd, format!("unknown operation `{other}`"))),
    };
    if p.get("channel").is_none() {
        return Err(bad(cmd, "missing `channel`"));
    }
    // `"targeted"`: the Channels panel's target, as a Photoshop action's "load the target
    // channel" step records it.
    let mut targeted = p.clone();
    if p.get("channel").and_then(Value::as_str) == Some("targeted") {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        targeted["channel"] = match st.channel_view.target {
            ChannelTarget::Composite => json!("composite"),
            ChannelTarget::Color(k) => json!({ "color": k }),
            ChannelTarget::Alpha(i) => json!(i),
            ChannelTarget::LayerMask => json!("mask"),
            ChannelTarget::VectorMask => json!("vectorMask"),
        };
    }
    let p = &targeted;
    // Resolve (and report bad params) now; read the pixels in the job below. An RGB composite
    // loads its luminosity in the working gray; other channels (colour channels, alphas, masks)
    // load their values, as ⌘-clicking them does.
    let luminosity = composite_luminosity(s, p, cmd)?;
    let src = resolve_source(s, p, cmd, true)?;
    // A Selected Areas alpha stores the gray it shows, black where selected (#17641). The
    // conversion is its own inverse, so it commutes with `invert`.
    let source = &s.documents()[doc_index(s, p, "document")?];
    // `{"targeted": true}` reaches `resolve_source` unresolved; it reads the source document's target.
    let alpha = match p.get("channel") {
        Some(v) if *v == json!({"targeted": true}) => match source.channel_view.target {
            ChannelTarget::Alpha(i) => Some(i),
            _ => None,
        },
        Some(v) => match parse_ref(v, &source.doc) {
            Some(ChanRef::Alpha(i)) => Some(i),
            _ => None,
        },
        None => None,
    };
    let source_doc = source.doc.clone();
    let target = s.active().ok_or(EngineError::NoDocument)?;
    let label = load_label(&target.doc, p);
    // Reading the channel renders composites and walks whole planes: seconds on a large
    // document. Run on the UI thread, that froze the window long enough for the Wayland
    // compositor to drop the connection ("Broken pipe"), which closed PhotoCraft with all its
    // documents. As a job it runs on a worker while the window keeps drawing. The target is
    // locked meanwhile, so the selection captured here is still current when the result lands.
    let (old, area) = (target.doc.selection.clone(), target.doc.bounds());
    // Loading into no selection starts one, including Subtract and Intersect thumbnail clicks.
    // A stored selection (even a full tileless surface) keeps its original channel arithmetic.
    let mode = if old.is_none() && matches!(mode, SelectionMode::Subtract | SelectionMode::Intersect) { SelectionMode::Replace } else { mode };
    // Add and Subtract keep the old selection outside the band, while the full-canvas path
    // keeps only the canvas: take the band path only when that is the same thing (the old
    // selection lies within the canvas, as it does unless a transform moved it past an edge,
    // and is unselected where it has no tiles).
    let keeps_outside = matches!(mode, SelectionMode::Add | SelectionMode::Subtract);
    // An imported selection may not be GRAY8: the full-canvas path quantizes it as before.
    let band_matches = !keeps_outside
        || old.as_ref().is_none_or(|m| {
            m.format() == PixelFormat::GRAY8 && m.default_pixel().first().is_none_or(|v| *v == 0.0) && m.content_bounds().intersect(&area) == m.content_bounds()
        });
    let label_owned = label.to_string();
    crate::jobs::run(
        s,
        label,
        true,
        move |ctx| {
            ctx.progress(0.0, "Reading channel");
            // A layer's transparency (⌘-click its thumbnail): only the part the layer covers,
            // combined as a band, never a canvas-sized plane (see `transparency_band`). Neither
            // the luminosity nor an alpha's strength applies to a transparency source.
            if let Some((band, plane)) = band_matches.then(|| src.transparency_band(&|| ctx.cancelled())).flatten() {
                ctx.check()?;
                ctx.progress(0.5, "Making selection");
                return Ok(sel::combine_band_scaled(old.as_ref(), &plane, band, mode));
            }
            let mut plane = match luminosity.map(|l| l.gray(cmd)).transpose()?.flatten() {
                Some(plane) => plane,
                None => src.planes(cmd)?.into_iter().next().ok_or_else(|| bad(cmd, "the channel has no pixels"))?,
            };
            if let Some(ch) = alpha.and_then(|i| source_doc.channels.get(i)) {
                plane.iter_mut().for_each(|v| *v = ch.selection_strength(*v));
            }
            ctx.check()?;
            ctx.progress(0.5, "Making selection");
            // A loaded channel meets the selection with channel arithmetic (multiply, screen), as the
            // reference application combines one: ⌘⇧⌥-clicking the composite again narrows a luminosity
            // selection to brighter tones each time (lights, brighter lights, … up to the pure whites),
            // where min / max would leave it unchanged.
            Ok(sel::combine_scaled(old.as_ref(), &plane, area, mode))
        },
        move |s, selection| {
            let selected = s.edit(&label_owned, |doc, _| {
                doc.selection = selection;
                Ok(doc.selection.is_some())
            })?;
            Ok(json!({ "selected": selected }))
        },
    )
}

// ---------------------------------------------------------------------------------------------
// Quick Mask

pub const BITMAP_QUICK_MASK_REFUSAL: &str = "Could not complete the command because there are no channels available.";

/// Refuse entry before a floating selection drops. The command stays enabled so it can show the alert.
pub(crate) fn admit_quick_mask(s: &Session, id: &str, p: &Value) -> Result<()> {
    if id == "select.editInQuickMaskMode"
        && p.get("on").and_then(Value::as_bool).unwrap_or(true)
        && s.active().is_some_and(|st| st.doc.mode == ColorMode::Bitmap && st.doc.quick_mask.is_none())
    {
        return Err(EngineError::Other(BITMAP_QUICK_MASK_REFUSAL.into()));
    }
    Ok(())
}

/// Quick Mask channel for the current selection: white where selected. No selection is an empty
/// mask that shows no colour: white (nothing masked, as in Photoshop) when the colour indicates
/// masked areas, black (nothing selected) when it indicates selected areas. White and "no
/// selection" are told apart by [`Document::quick_mask_unselected`].
fn quick_mask_from(doc: &Document, o: &QuickMaskOptions) -> AlphaChannel {
    let area = doc.bounds();
    let fmt = channel_format(doc);
    let surface = match &doc.selection {
        Some(s) => plane_surface(&sel::mask_from_surface(Some(s), area), area, fmt),
        None => unselected_surface(area, fmt, o.indicates),
    };
    AlphaChannel { color: o.color, opacity: o.opacity, indicates: o.indicates, ..AlphaChannel::new("Quick Mask", surface) }
}

/// The colourless, nothing-selected Quick Mask for `indicates`.
pub(super) fn unselected_surface(area: Rect, fmt: PixelFormat, indicates: ColorIndicates) -> Surface {
    let mut s = Surface::new(fmt);
    if indicates != ColorIndicates::SelectedAreas {
        s.fill_rect(area, &[1.0]);
    }
    s
}

/// Every pixel of `vals` reads as `target` on the 8-bit grid.
pub(super) fn uniform(vals: &[f32], target: f32) -> bool {
    vals.iter().all(|v| (v - target).abs() <= 0.5 / 255.0)
}

/// The selection a Quick Mask channel turns back into. All white is Select All, unless Quick
/// Mask was entered with no selection and the white is its untouched masked-areas start.
fn selection_from(doc: &Document, ch: &AlphaChannel) -> Option<Surface> {
    let area = doc.bounds();
    let vals = read_plane(&ch.surface, area);
    if doc.quick_mask_unselected && ch.indicates != ColorIndicates::SelectedAreas && uniform(&vals, 1.0) {
        return None;
    }
    sel::combine(None, &vals, area, SelectionMode::Replace)
}

pub(super) fn quick_mask(s: &mut Session, p: &Value) -> Result<Value> {
    let on = s.active().ok_or(EngineError::NoDocument)?.doc.quick_mask.is_some();
    let want = p.get("on").and_then(Value::as_bool).unwrap_or(!on);
    if want == on {
        return Ok(json!({ "quickMask": on }));
    }
    let opts = s.quick_mask_options;
    if want {
        let before = super::view_before_step(s);
        s.edit("Enter Quick Mask", |doc, _| {
            doc.quick_mask = Some(quick_mask_from(doc, &opts));
            doc.quick_mask_unselected = doc.selection.is_none();
            doc.selection = None;
            Ok(())
        })?;
        let mut changed = false;
        if let Some(st) = s.active_mut() {
            let multichannel = st.doc.mode == ColorMode::Multichannel;
            let v = &mut st.channel_view;
            let ink = multichannel && matches!(v.target, ChannelTarget::Alpha(_));
            v.before_quick_mask = ink.then_some(v.target);
            changed = ink;
            v.target = ChannelTarget::Composite;
            v.quick_mask_hidden = false;
        }
        if changed {
            super::keep_view_for_undo_and_redo(s, before);
        }
    } else {
        // A channel that selects nothing, after entering with a selection, leaves "no pixels
        // selected"; the reply says so for the UI's warning (#17492).
        let before = super::view_before_step(s);
        // Taken before the edit: `fix_view` drops it once Quick Mask is off.
        let ink = s.active_mut().and_then(|st| st.channel_view.before_quick_mask.take());
        let no_pixels = match s.edit("Exit Quick Mask", |doc, _| {
            let Some(q) = doc.quick_mask.take() else { return Ok(false) };
            doc.selection = selection_from(doc, &q);
            Ok(!doc.quick_mask_unselected && doc.selection.is_none() && uniform(&read_plane(&q.surface, doc.bounds()), 0.0))
        }) {
            Ok(no_pixels) => no_pixels,
            Err(e) => {
                if let Some(st) = s.active_mut() {
                    st.channel_view.before_quick_mask = ink;
                }
                return Err(e);
            }
        };
        if let Some(ink) = ink
            && let Some(st) = s.active_mut()
            && st.channel_view.target == ChannelTarget::Composite
        {
            st.channel_view.target = ink;
            super::fix_view(st);
            super::keep_view_for_undo_and_redo(s, before);
        }
        if no_pixels {
            return Ok(json!({ "quickMask": false, "noPixels": true }));
        }
    }
    // Quick Mask has its own swatch pair (#17490).
    s.sync_tools_quick_mask();
    Ok(json!({ "quickMask": want }))
}

#[cfg(test)]
#[path = "load_selection_no_selection_tests.rs"]
mod load_selection_no_selection_tests;
