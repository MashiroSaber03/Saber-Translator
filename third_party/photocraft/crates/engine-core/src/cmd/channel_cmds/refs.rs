use super::planes::{color_count, edit_mode, luminosity, read_plane, tone};
use super::view::{color_names, composite_name};
use super::{BlendMode, ColorMode, Document, EngineError, LayerContent, LayerId, Result, Session, Value, blend_channel, from_rgba, sel, to_rgba};

// ---------------------------------------------------------------------------------------------
// Channel references

/// A channel named in params: `"composite"`, a colour name (`"red"`, `"cyan"`, `"lightness"`…),
/// an alpha index (number) or name, `"quickMask"`, `"selection"`, `"transparency"`, `"mask"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChanRef {
    Composite,
    Color(usize),
    Alpha(usize),
    QuickMask,
    Selection,
    Transparency,
    LayerMask,
    /// The layer's vector mask, rasterized (⌘-click its thumbnail, #196).
    VectorMask,
}

/// Resolve channel references; a color-name object cannot fall back to a named alpha channel.
pub fn parse_ref(v: &Value, doc: &Document) -> Option<ChanRef> {
    let mode = edit_mode(doc);
    let is_index = |name: &str| doc.mode == ColorMode::Indexed && name.eq_ignore_ascii_case(composite_name(doc.mode));
    match v {
        Value::Number(n) => n.as_u64().map(|i| ChanRef::Alpha(i as usize)),
        Value::Object(o) => {
            if o.len() == 1
                && let Some(name) = o.get("name").and_then(Value::as_str)
            {
                return doc.channels.iter().position(|c| c.name == name).map(ChanRef::Alpha);
            }
            if let Some(name) = o.get("color").and_then(Value::as_str) {
                if is_index(name) {
                    return Some(ChanRef::Composite);
                }
                let names = color_names(mode);
                let k = names.iter().position(|n| n.eq_ignore_ascii_case(name))?;
                Some(if names.len() == 1 { ChanRef::Composite } else { ChanRef::Color(k) })
            } else if let Some(k) = o.get("color").and_then(Value::as_u64) {
                Some(ChanRef::Color(k as usize))
            } else {
                o.get("alpha").and_then(Value::as_u64).map(|i| ChanRef::Alpha(i as usize))
            }
        }
        Value::String(s) => {
            let l = s.to_ascii_lowercase();
            match l.as_str() {
                "composite" | "merged" => return Some(ChanRef::Composite),
                "quickmask" | "quick mask" => return Some(ChanRef::QuickMask),
                "selection" => return Some(ChanRef::Selection),
                "transparency" => return Some(ChanRef::Transparency),
                "mask" | "layermask" => return Some(ChanRef::LayerMask),
                "vectormask" | "vector mask" => return Some(ChanRef::VectorMask),
                _ => {}
            }
            if l == composite_name(mode).to_ascii_lowercase() {
                return Some(ChanRef::Composite);
            }
            if let Some(k) = color_names(mode).iter().position(|n| n.eq_ignore_ascii_case(&l)) {
                return Some(if color_names(mode).len() == 1 { ChanRef::Composite } else { ChanRef::Color(k) });
            }
            doc.channels.iter().position(|c| c.name == *s).map(ChanRef::Alpha).or_else(|| is_index(s).then_some(ChanRef::Composite))
        }
        _ => None,
    }
}

pub(super) fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

pub(super) fn doc_index(s: &Session, p: &Value, key: &str) -> Result<usize> {
    match crate::commands::int(p, key).and_then(|v| u64::try_from(v).ok()) {
        Some(i) if (i as usize) < s.documents().len() => Ok(i as usize),
        Some(i) => Err(EngineError::Other(format!("no open document {i}"))),
        None => s.active_index().ok_or(EngineError::NoDocument),
    }
}

/// Alpha channel index from `p[key]` (number or name), checked against the document.
pub(super) fn alpha_index(doc: &Document, p: &Value, key: &str, cmd: &str) -> Result<usize> {
    match p.get(key).and_then(|v| parse_ref(v, doc)) {
        Some(ChanRef::Alpha(i)) if i < doc.channels.len() => Ok(i),
        Some(ChanRef::Alpha(i)) => Err(bad(cmd, format!("no alpha channel {i} (document has {})", doc.channels.len()))),
        _ => Err(bad(cmd, format!("`{key}` must name an alpha channel (index or name)"))),
    }
}

// ---------------------------------------------------------------------------------------------
// Sources (Load Selection, Apply Image, Calculations)

/// Native pixel values of a layer or of the merged image over the canvas.
pub(super) fn native_pixels(doc: &Document, layer: Option<LayerId>) -> Result<(Vec<f32>, usize)> {
    let r = doc.bounds();
    let fmt = doc.pixel_format();
    let n = fmt.channels();
    // The source is read as dense samples over the whole canvas, whatever tiles it stores, then
    // returned as `n` native f32 samples per pixel. Refuse a canvas past the working budget
    // before reading (an empty canvas can be 300000 px a side).
    let out = (n as u64).saturating_mul(4);
    match layer {
        Some(id) => {
            let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            let s = match l.surface() {
                Some(s) => s,
                None => {
                    if let LayerContent::Shape(shape) = &l.content {
                        return Ok((photocraft_vector::render_shape(shape, fmt, r).read_region(r), n));
                    }
                    return Err(EngineError::Other(format!("layer \"{}\" has no pixels", l.name)));
                }
            };
            crate::allocation::check_dense(r, (s.channels() as u64).saturating_mul(4).saturating_add(out), "reading this channel source")?;
            if s.format() == fmt {
                return Ok((s.read_region(r), n));
            }
            let raw = s.read_region(r);
            let sf = s.format();
            Ok((raw.chunks_exact(sf.channels()).flat_map(|p| from_rgba(&fmt, to_rgba(&sf, p))).collect(), n))
        }
        None => {
            // The composite is straight RGBA f32.
            crate::allocation::check_dense(r, 16u64.saturating_add(out), "reading this channel source")?;
            let buf = photocraft_compose::render(doc, r);
            Ok((buf.px.iter().flat_map(|p| from_rgba(&fmt, *p)).collect(), n))
        }
    }
}

/// `"layer"` param of a source: a layer id, a layer name (the topmost of that name, as a loaded
/// Photoshop action refers to it), `{"name":"merged"}` for a literal name, `{"background":true}`,
/// or `"merged"` (default).
/// An unknown name or a missing requested Background is an error.
fn source_layer(doc: &Document, p: &Value, cmd: &str) -> Result<Option<LayerId>> {
    let name = match p.get("layer") {
        Some(Value::Number(n)) => return Ok(n.as_u64().map(LayerId)),
        Some(v) if *v == serde_json::json!({"background": true}) => {
            return doc.background().map(|l| Some(l.id)).ok_or_else(|| bad(cmd, "the source document has no Background layer"));
        }
        Some(Value::Object(selector)) => selector
            .get("name")
            .filter(|_| selector.len() == 1)
            .and_then(Value::as_str)
            .ok_or_else(|| bad(cmd, "a source layer selector must be {\"background\":true} or {\"name\":\"layer name\"}"))?,
        Some(Value::String(name)) if !name.is_empty() && name != "merged" => name,
        _ => return Ok(None),
    };
    doc.walk()
        .into_iter()
        .rev()
        .find(|(_, _, l)| l.name == name)
        .map(|(_, _, l)| Some(l.id))
        .ok_or_else(|| bad(cmd, format!("no source layer named \"{name}\"")))
}

/// Planes of channel `r` from document `doc` (`layer` = None: merged). A composite gives one
/// plane per colour channel; everything else gives one plane.
fn ref_planes(doc: &Document, layer: Option<LayerId>, active: Option<LayerId>, r: ChanRef) -> Result<Vec<Vec<f32>>> {
    let area = doc.bounds();
    let colors = color_count(doc);
    Ok(match r {
        ChanRef::Composite | ChanRef::Color(_) => {
            // After `native_pixels` returns its `n` samples per pixel, the colour planes (and for
            // one channel the toned plane) are built beside them: check that peak first, as
            // `native_pixels` only checks its own.
            let n = doc.pixel_format().channels() as u64;
            let toned = u64::from(matches!(r, ChanRef::Color(_)));
            let planes = (colors as u64).saturating_add(toned).saturating_mul(4);
            crate::allocation::check_dense(area, n.saturating_mul(4).saturating_add(planes), "reading this channel source")?;
            let (px, n) = native_pixels(doc, layer)?;
            let planes: Vec<Vec<f32>> = (0..colors).map(|c| px.chunks_exact(n).map(|p| p[c]).collect()).collect();
            match r {
                ChanRef::Color(k) => {
                    let plane = planes.get(k).ok_or_else(|| EngineError::Other(format!("no colour channel {k}")))?;
                    vec![plane.iter().map(|&v| tone(edit_mode(doc), v)).collect()]
                }
                _ => planes,
            }
        }
        ChanRef::Alpha(i) => {
            let ch = doc.channels.get(i).ok_or_else(|| EngineError::Other(format!("no alpha channel {i}")))?;
            let plane = read_plane(&ch.surface, area);
            // A spot channel stores ink (1 = solid) but reads as its tone, as in Photoshop.
            vec![if ch.spot.is_some() { plane.into_iter().map(|v| 1.0 - v).collect() } else { plane }]
        }
        ChanRef::QuickMask => vec![read_plane(&doc.quick_mask.as_ref().ok_or_else(|| EngineError::Other("not in Quick Mask mode".into()))?.surface, area)],
        ChanRef::Selection => vec![sel::mask_from_surface(doc.selection.as_ref(), area)],
        ChanRef::Transparency => {
            let id = layer.or(active).ok_or_else(|| EngineError::Other("transparency needs a layer".into()))?;
            let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            match l.surface() {
                Some(s) => {
                    let mut px = vec![[0.0f32; 4]; area.width() as usize * area.height() as usize];
                    s.read_rgba_into(area, &mut px);
                    vec![px.iter().map(|p| p[3]).collect()]
                }
                // A shape can have no pixel cache yet (for example after loading a document).
                // Use its existing renderer rather than treating it as a canvas-wide fill.
                None => match &l.content {
                    LayerContent::Shape(shape) => vec![
                        photocraft_vector::CompiledShape::new(shape, photocraft_vector::DEFAULT_TOLERANCE, area)
                            .render_rgba(area)
                            .into_iter()
                            .map(|p| p[3])
                            .collect(),
                    ],
                    // Groups, adjustment and fill layers cover the whole canvas.
                    _ => vec![vec![1.0; area.width() as usize * area.height() as usize]],
                },
            }
        }
        ChanRef::LayerMask => {
            let id = layer.or(active).ok_or_else(|| EngineError::Other("layer mask needs a layer".into()))?;
            let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            let m = l.mask.as_ref().ok_or_else(|| EngineError::Other(format!("layer \"{}\" has no mask", l.name)))?;
            vec![read_plane(&m.surface, area)]
        }
        ChanRef::VectorMask => {
            let id = layer.or(active).ok_or_else(|| EngineError::Other("vector mask needs a layer".into()))?;
            let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            let m = l.vector_mask.as_ref().ok_or_else(|| EngineError::Other(format!("layer \"{}\" has no vector mask", l.name)))?;
            // The path's shape, whether or not the mask is enabled (as Photoshop loads it).
            let shape = photocraft_doc::VectorMask { enabled: true, density: 1.0, feather: 0.0, ..m.clone() };
            vec![photocraft_vector::vector_mask_values(&shape, area)]
        }
    })
}

/// One grayscale plane (composites reduce to Gray, as in Calculations).
pub(super) fn gray_plane(doc: &Document, layer: Option<LayerId>, active: Option<LayerId>, r: ChanRef) -> Result<Vec<f32>> {
    let mut planes = ref_planes(doc, layer, active, r)?;
    if planes.len() == 1
        && let Some(only) = planes.pop()
    {
        return Ok(only);
    }
    let fmt = doc.pixel_format();
    // This CMS transform matches the measured default sRGB/RGB8 Gray values (#14512).
    // Other profiles, depths and modes are unmeasured and must keep their existing conversion.
    if fmt.mode == photocraft_color::ColorMode::Rgb
        && fmt.sample == photocraft_color::SampleType::U8
        && let [red, green, blue] = planes.as_slice()
    {
        use craft_cms::{Builtin, TransformOptions};
        use rayon::prelude::*;

        let profile = crate::color_cmds::document_profile(doc);
        if profile.same_bytes(Builtin::Srgb.profile()) {
            let error = |e| EngineError::Other(format!("RGB to Gray conversion failed: {e}"));
            let transform = craft_cms::cached(&profile, Builtin::GrayGamma22.profile(), TransformOptions::default()).map_err(error)?;
            return red
                .par_iter()
                .zip(green)
                .zip(blue)
                .map_init(
                    || [0.0; 16],
                    |out, ((&r, &g), &b)| {
                        transform.eval(&[r, g, b], out).map_err(error)?;
                        Ok(out[0])
                    },
                )
                .collect();
        }
    }
    let n = planes.first().map_or(0, Vec::len);
    let mut px = vec![0.0f32; fmt.channels()];
    Ok((0..n)
        .map(|i| {
            for (c, p) in planes.iter().enumerate() {
                px[c] = p[i];
            }
            if fmt.alpha {
                px[planes.len()] = 1.0;
            }
            luminosity(to_rgba(&fmt, &px))
        })
        .collect())
}

/// A source spec `{document?, layer?, channel, invert?}`, reduced to planes over the canvas of
/// the active document (sizes must match, as in Photoshop).
pub(super) fn source(s: &Session, p: &Value, cmd: &str, gray: bool) -> Result<Vec<Vec<f32>>> {
    resolve_source(s, p, cmd, gray)?.planes(cmd)
}

/// A source spec checked and resolved against the session, ready to read on any thread: the
/// cheap part of [`source`]. Reading its pixels ([`ResolvedSource::planes`]) renders composites
/// and walks whole channels, which on a large document takes seconds, so a background job calls
/// [`resolve_source`] on the UI thread and [`ResolvedSource::planes`] on its worker.
pub(super) struct ResolvedSource {
    doc: std::sync::Arc<Document>,
    r: ChanRef,
    layer: Option<LayerId>,
    active: Option<LayerId>,
    merged_transparency: bool,
    gray: bool,
    invert: bool,
}

pub(super) fn resolve_source(s: &Session, p: &Value, cmd: &str, gray: bool) -> Result<ResolvedSource> {
    let di = doc_index(s, p, "document")?;
    let st = &s.documents()[di];
    let target = s.active().ok_or(EngineError::NoDocument)?;
    if st.doc.size != target.doc.size {
        return Err(bad(cmd, format!("source document \"{}\" is {}×{}; it must match the target size", st.doc.name, st.doc.size.width, st.doc.size.height)));
    }
    // Apply Image reads only a source of the target's bit depth (#14480); its dialog lists no other.
    if cmd == "image.applyImage" && st.doc.depth != target.doc.depth {
        return Err(bad(
            cmd,
            format!(
                "source document \"{}\" is {} bit; it must match the target's bit depth ({} bit)",
                st.doc.name,
                st.doc.depth.bits(),
                target.doc.depth.bits()
            ),
        ));
    }
    let r = if p.get("channel") == Some(&serde_json::json!({"targeted": true})) {
        // Resolve on replay, before the calculation creates a channel. A string selector would
        // collide with an existing alpha named "targeted".
        match st.channel_view.target {
            super::view::ChannelTarget::Color(k) if st.channel_view.selected_colors.len() <= 1 => ChanRef::Color(k),
            super::view::ChannelTarget::Alpha(i) => ChanRef::Alpha(i),
            super::view::ChannelTarget::Composite if color_count(&st.doc) == 1 => ChanRef::Composite,
            _ => return Err(bad(cmd, "the source must target one colour or alpha channel")),
        }
    } else {
        p.get("channel").map_or(Some(ChanRef::Composite), |v| parse_ref(v, &st.doc)).ok_or_else(|| bad(cmd, "unknown `channel`"))?
    };
    let layer = source_layer(&st.doc, p, cmd)?;
    Ok(ResolvedSource {
        doc: st.doc.clone(),
        r,
        layer,
        active: st.active_layer,
        // An explicit merged transparency source reads all visible layers. An omitted layer
        // retains the existing active-layer transparency behavior.
        merged_transparency: r == ChanRef::Transparency && p.get("layer").is_some_and(|v| v == "merged"),
        gray,
        invert: p.get("invert").and_then(Value::as_bool).unwrap_or(false),
    })
}

impl ResolvedSource {
    /// A layer's transparency over only the part of the canvas it can cover, as `(band, plane)`:
    /// the plane is the layer's alpha inside `band` and the layer is transparent outside it.
    /// `None` when the source is not one layer's own transparency with a transparent default
    /// pixel (merged, inverted, a Background without alpha, a shape with no pixel cache): use
    /// [`Self::planes`] then.
    ///
    /// [`Self::planes`] reads the whole canvas as RGBA `f32` to keep one channel of it: on a
    /// gigapixel canvas that is tens of gigabytes of working memory and seconds of conversion,
    /// even for a layer that covers a corner. This reads the alpha samples alone, only inside
    /// the layer's tiles, in parallel rows.
    /// `canceled` is asked between batches of rows: once it says so the rest are left unread
    /// (the caller then drops the result).
    pub(super) fn transparency_band(&self, canceled: &dyn Fn() -> bool) -> Option<(photocraft_geom::Rect, Vec<f32>)> {
        if self.r != ChanRef::Transparency || self.merged_transparency || self.invert {
            return None;
        }
        let doc = &*self.doc;
        let s = doc.layer(self.layer.or(self.active)?)?.surface()?;
        let fmt = s.format();
        if !fmt.alpha {
            return None;
        }
        let a = fmt.mode.color_channels();
        // Untiled pixels read as the default pixel: it must be transparent for them to be skipped.
        if s.default_pixel().get(a).is_none_or(|v| *v != 0.0) {
            return None;
        }
        let band = s.tile_bounds().intersect(&doc.bounds());
        if band.is_empty() {
            return Some((photocraft_geom::Rect::EMPTY, Vec::new()));
        }
        let w = band.width() as usize;
        let mut plane = vec![0.0f32; w * band.height() as usize];
        // Rows in parallel, a batch at a time, checking for cancellation between batches.
        const BATCH_ROWS: usize = 256;
        for (k, batch) in plane.chunks_mut(w * BATCH_ROWS).enumerate() {
            if canceled() {
                break;
            }
            let row = |(i, out): (usize, &mut [f32])| s.sample_row_strided(band.y0 + (k * BATCH_ROWS + i) as i32, band.x0, 1, a, out);
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                batch.par_chunks_mut(w).enumerate().for_each(row);
            }
            #[cfg(target_arch = "wasm32")]
            batch.chunks_mut(w).enumerate().for_each(row);
        }
        Some((band, plane))
    }

    /// The source's planes over its document's canvas (the heavy part of [`source`]).
    pub(super) fn planes(&self, cmd: &str) -> Result<Vec<Vec<f32>>> {
        let doc = &*self.doc;
        let mut planes = if self.merged_transparency {
            vec![photocraft_compose::render(doc, doc.bounds()).px.iter().map(|p| p[3]).collect()]
        } else if self.gray {
            vec![gray_plane(doc, self.layer, self.active, self.r)?]
        } else {
            ref_planes(doc, self.layer, self.active, self.r)?
        };
        // Guard every caller (`.remove(0)` / `src[0]`) against an empty source.
        if planes.is_empty() {
            return Err(bad(cmd, "the source has no channels"));
        }
        if self.invert {
            for pl in &mut planes {
                for v in pl.iter_mut() {
                    *v = 1.0 - *v;
                }
            }
        }
        Ok(planes)
    }
}

// ---------------------------------------------------------------------------------------------
// Blending (Apply Image / Calculations)

/// Apply Image / Calculations blending: the separable layer modes, Darker Color and Lighter Color,
/// plus Add and Subtract with scale and offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blending {
    Mode(BlendMode),
    Add { scale: f32, offset: f32 },
    Subtract { scale: f32, offset: f32 },
}

impl Blending {
    pub fn parse(p: &Value) -> std::result::Result<Self, String> {
        let name = p.get("blending").and_then(Value::as_str).unwrap_or("multiply");
        let scale = p.get("scale").and_then(Value::as_f64).unwrap_or(1.0).clamp(1.0, 2.0) as f32;
        let offset = p.get("offset").and_then(Value::as_f64).unwrap_or(0.0).clamp(-255.0, 255.0) as f32 / 255.0;
        match name.to_ascii_lowercase().as_str() {
            "add" => Ok(Blending::Add { scale, offset }),
            "subtract" => Ok(Blending::Subtract { scale, offset }),
            other => match crate::commands::parse_blend(other) {
                Some(m)
                    if (m.is_separable() || matches!(m, BlendMode::DarkerColor | BlendMode::LighterColor))
                        && !matches!(m, BlendMode::Dissolve | BlendMode::PassThrough) =>
                {
                    Ok(Blending::Mode(m))
                }
                _ => Err(format!("unsupported blending `{other}`")),
            },
        }
    }

    /// Darker Color or Lighter Color: they take the whole pixel from whichever side has the lower
    /// or higher luminosity, so a colour target blends them per pixel, not with [`Self::apply`].
    pub fn whole_pixel(self) -> Option<BlendMode> {
        match self {
            Blending::Mode(m @ (BlendMode::DarkerColor | BlendMode::LighterColor)) => Some(m),
            _ => None,
        }
    }

    /// Blend `top` (the source) onto `base` (the target). On one plane Darker Color and Lighter
    /// Color are Darken and Lighten.
    pub fn apply(self, base: f32, top: f32) -> f32 {
        match self {
            Blending::Mode(BlendMode::DarkerColor) => blend_channel(BlendMode::Darken, base, top),
            Blending::Mode(BlendMode::LighterColor) => blend_channel(BlendMode::Lighten, base, top),
            Blending::Mode(m) => blend_channel(m, base, top),
            Blending::Add { scale, offset } => (base + top) / scale + offset,
            Blending::Subtract { scale, offset } => (base - top) / scale + offset,
        }
        .clamp(0.0, 1.0)
    }
}

/// A source spec from `p[key]`, or from flat `<prefix>Document` / `<prefix>Layer` /
/// `<prefix>Channel` / `<prefix>Invert` keys (what the generic dialog form sends).
pub(crate) fn source_spec(p: &Value, key: &str, prefix: &str) -> Option<Value> {
    if let Some(v) = p.get(key) {
        return Some(v.clone());
    }
    let mut m = serde_json::Map::new();
    for (k, field) in [("document", "Document"), ("layer", "Layer"), ("channel", "Channel"), ("invert", "Invert")] {
        match p.get(format!("{prefix}{field}")) {
            None | Some(Value::Null) => {}
            Some(Value::String(s))
                if s.is_empty()
                    || (k == "layer"
                        && s == "merged"
                        && !p.get(format!("{prefix}Channel")).and_then(Value::as_str).is_some_and(|channel| channel.eq_ignore_ascii_case("transparency"))) => {}
            Some(v) => {
                m.insert(k.into(), v.clone());
            }
        }
    }
    (!m.is_empty()).then_some(Value::Object(m))
}

pub(super) fn mask_plane(s: &Session, p: &Value, cmd: &str) -> Result<Option<Vec<f32>>> {
    match source_spec(p, "mask", "mask") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
        Some(m) if m.get("channel").is_none_or(|c| c == "none") => Ok(None),
        Some(m) => Ok(Some(source(s, &m, cmd, true)?.remove(0))),
    }
}

#[cfg(test)]
#[path = "calculations_gray_channel_tests.rs"]
mod calculations_gray_channel_tests;
