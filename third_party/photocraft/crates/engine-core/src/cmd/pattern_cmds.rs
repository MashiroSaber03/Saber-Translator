//! Patterns: Edit › Define Pattern, the pattern library (`pattern.*`), Layer › New Fill Layer ›
//! Pattern, Edit › Fill with a pattern and brush textures from library patterns.
//!
//! Two places hold patterns, as in Photoshop:
//! - the **library** ([`PatternLibrary`], on the [`Session`]): built-in procedural patterns plus
//!   defined and imported ones. Library edits are app state, not document history.
//! - the **document** ([`photocraft_doc::Document::patterns`]): the patterns its layers use
//!   (saved in PSD `Patt` blocks and `.pcraft`). Commands that apply a pattern copy it into the
//!   document in the same history step, so a document always renders on its own.
//!
//! Patterns are referenced by `"pattern": id | name` (document first, then library).

use photocraft_color::{ColorMode, PixelFormat};
use photocraft_doc::{Color, Document, Fill, Layer, LayerContent, Pattern, Rect};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::preset_store::PresetStoreExt;
use crate::{EngineError, Result, Session};

pub use crate::state::{PatternLibrary, builtin};

/// Whether `p` is a built-in pattern as shipped (same id, name, size and pixels): those are never
/// saved. A built-in replaced by an import, or renamed, is the user's and is.
pub(crate) fn is_pristine_builtin(p: &Pattern, builtins: &[Pattern]) -> bool {
    builtins.iter().any(|b| b.id == p.id && b.name == p.name && (b.width, b.height) == (p.width, p.height) && b.surface == p.surface)
}

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn always(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

fn has_pattern(s: &Session) -> std::result::Result<(), String> {
    if s.patterns.items.is_empty() && s.active().is_none_or(|d| d.doc.patterns.is_empty()) { Err("no patterns".into()) } else { Ok(()) }
}

/// `p` with its full pixels: a saved pattern held as a preview is read from the preset store.
pub fn full(s: &Session, p: &Pattern) -> std::result::Result<Pattern, String> {
    if !s.patterns.stored.contains_key(&p.id) {
        return Ok(p.clone());
    }
    let st = s.preset_store().ok_or_else(|| format!("pattern \"{}\" is not loaded: no preset store", p.display_name()))?;
    let mut f = st.load_pattern(&p.id).map_err(|e| format!("pattern \"{}\" could not be loaded: {e}", p.display_name()))?;
    f.name = p.name.clone();
    Ok(f)
}

/// The library pattern `key` names (the panel's selection or the first for an empty key).
fn library_pattern<'a>(s: &'a Session, key: &str) -> Option<&'a Pattern> {
    if key.is_empty() {
        return crate::presets::patterns::current(s).or(s.patterns.items.first());
    }
    photocraft_doc::pattern::find(&s.patterns.items, key, key)
}

/// The id of the pattern [`resolve`] finds, without reading a saved pattern's pixels: for checks
/// and lookups that don't paint.
pub fn resolve_id(s: &Session, key: &str) -> Option<String> {
    if !key.is_empty()
        && let Some(d) = s.active()
        && let Some(p) = photocraft_doc::pattern::find(&d.doc.patterns, key, key)
    {
        return Some(p.id.clone());
    }
    library_pattern(s, key).map(|p| p.id.clone())
}

/// Finds a pattern by id or name: the active document's first, then the library. An empty key
/// picks the first library pattern (Photoshop's default). `None` also when a saved pattern's
/// pixels can't be read (see [`resolve_param`] for the reason).
pub fn resolve(s: &Session, key: &str) -> Option<Pattern> {
    if !key.is_empty()
        && let Some(d) = s.active()
        && let Some(p) = photocraft_doc::pattern::find(&d.doc.patterns, key, key)
    {
        return Some(p.clone());
    }
    full(s, library_pattern(s, key)?).ok()
}

pub fn resolve_param(s: &Session, cmd: &str, p: &Value) -> Result<Pattern> {
    let key = p.get("pattern").and_then(Value::as_str).unwrap_or("");
    resolve_or_named(s, key, p).map_err(|e| bad(cmd, e)).and_then(|pat| paintable(cmd, pat))
}

/// The pattern `key` names, or with a `patternName` in `p` (an imported action's pattern recorded
/// with both an id and a name) the pattern with id `key`: the active document's, then the
/// library's, by id alone, and only when that id is installed nowhere the one `patternName`
/// names, as the reference application plays such a step. The error says why: no such pattern,
/// or a saved library pattern whose pixels can't be read.
pub(crate) fn resolve_or_named(s: &Session, key: &str, p: &Value) -> std::result::Result<Pattern, String> {
    use photocraft_doc::pattern::find;
    let name = p.get("patternName").and_then(Value::as_str).filter(|n| !n.is_empty());
    // `find` with an empty name looks up the id alone; both empty find nothing.
    let in_doc = |id: &str, name: &str| s.active().and_then(|d| find(&d.doc.patterns, id, name)).map(|p| (p, false));
    let by_key = |k: &str| in_doc(k, k).or_else(|| library_pattern(s, k).map(|p| (p, true)));
    let found = match name {
        // The name is a name: another pattern whose id happens to equal it doesn't count.
        Some(n) => in_doc(key, "")
            .or_else(|| find(&s.patterns.items, key, "").map(|p| (p, true)))
            .or_else(|| in_doc("", n))
            .or_else(|| find(&s.patterns.items, "", n).map(|p| (p, true))),
        None => by_key(key),
    };
    match found {
        Some((pat, false)) => Ok(pat.clone()),
        Some((pat, true)) => full(s, pat),
        None => Err(match name {
            Some(n) => format!("no pattern \"{n}\" (id \"{key}\"; see pattern.list)"),
            None => format!("no pattern \"{key}\" (see pattern.list)"),
        }),
    }
}

/// `pat`, or the reason it would paint nothing: a pattern too large for the compositor renders as
/// transparent, so a command that would use one says so up front.
fn paintable(cmd: &str, pat: Pattern) -> Result<Pattern> {
    match pat.paint_problem() {
        Some(why) => Err(bad(cmd, format!("pattern \"{}\" would paint nothing: {why}", pat.display_name()))),
        None => Ok(pat),
    }
}

/// Copies `pat` into the document's patterns unless it is already there (by id).
pub fn ensure_in_doc(doc: &mut Document, pat: &Pattern) {
    if !doc.patterns.iter().any(|p| p.id == pat.id) {
        doc.patterns.push(pat.clone());
    }
}

/// Resolves the pattern of a Pattern Overlay / pattern stroke built from params (its `name`
/// holds the requested key) into a real pattern: returns the effect with name and id filled in,
/// plus the pattern to copy into the document.
pub fn resolve_effect(s: &Session, fx: photocraft_doc::Effect) -> Result<(photocraft_doc::Effect, Option<Pattern>)> {
    use photocraft_doc::Effect;
    match fx {
        Effect::PatternOverlay { common, name, id, scale, angle, link, phase } => {
            let key = if id.is_empty() { name } else { id };
            let pat = resolve(s, &key).ok_or_else(|| bad("layer.layerStyle.patternOverlay", format!("no pattern \"{key}\" (see pattern.list)")))?;
            let pat = paintable("layer.layerStyle.patternOverlay", pat)?;
            Ok((Effect::PatternOverlay { common, name: pat.name.clone(), id: pat.id.clone(), scale, angle, link, phase }, Some(pat)))
        }
        other => Ok((other, None)),
    }
}

fn info(p: &Pattern, size: (u32, u32), in_doc: bool, in_library: bool) -> Value {
    let f = p.surface.format();
    json!({
        "id": p.id, "name": p.display_name(), "storedName": p.name, "width": size.0, "height": size.1,
        "mode": format!("{:?}", f.mode), "depth": format!("{:?}", f.sample), "alpha": f.alpha,
        "inDocument": in_doc, "inLibrary": in_library,
        "paintable": p.is_paintable(), "paintProblem": p.paint_problem(),
    })
}

fn list(s: &mut Session, _: &Value) -> Result<Value> {
    let doc_pats: Vec<Pattern> = s.active().map(|d| d.doc.patterns.clone()).unwrap_or_default();
    let size = |p: &Pattern| s.patterns.stored.get(&p.id).copied().unwrap_or((p.width, p.height));
    let mut out: Vec<Value> = s.patterns.items.iter().map(|p| info(p, size(p), doc_pats.iter().any(|d| d.id == p.id), true)).collect();
    out.extend(doc_pats.iter().filter(|d| !s.patterns.items.iter().any(|p| p.id == d.id)).map(|p| info(p, (p.width, p.height), true, false)));
    Ok(Value::Array(out))
}

/// Pixels composited at a time by [`composite_surface`]: a band's render and conversion buffers
/// stay a few tens of MB however large the pattern.
const BAND_PIXELS: u32 = 1 << 20;

/// The visible composite over `r` as a surface in the document's pixel format (with alpha), and
/// whether every pixel of it is opaque.
fn composite_surface(doc: &Document, r: Rect) -> (Surface, bool) {
    composite_surface_in_bands(doc, r, (BAND_PIXELS / r.width().max(1)).max(1))
}

/// [`composite_surface`], `band_rows` rows at a time. Rendering and converting one band at a
/// time, and noting opacity as it goes, keeps an 8000 × 8000 pattern (64 MP, about 1 GB per full
/// `f32` copy) from holding several full-size copies at once. Opacity is judged on the stored
/// samples, as the surface quantizes them: an alpha of 0.999 in an 8-bit document is stored as 255.
fn composite_surface_in_bands(doc: &Document, r: Rect, band_rows: u32) -> (Surface, bool) {
    let df = doc.pixel_format();
    let fmt = PixelFormat::new(df.mode, df.sample, true);
    let n = fmt.channels();
    let (width, height) = (r.width(), r.height());
    let mut s = Surface::new(fmt);
    let mut opaque = true;
    let mut px = Vec::new();
    let mut top = 0;
    while top < height {
        let rows = band_rows.min(height - top);
        let buf = photocraft_compose::render(doc, Rect::new(r.x0, r.y0 + top as i32, r.x1, r.y0 + (top + rows) as i32));
        px.clear();
        px.resize(buf.px.len() * n, 0.0f32);
        for (o, p) in px.chunks_exact_mut(n).zip(&buf.px) {
            photocraft_raster::from_rgba_into(&fmt, *p, o);
        }
        let band = Rect::new(0, top as i32, width as i32, (top + rows) as i32);
        s.write_region(band, &px);
        if opaque {
            opaque = s.read_region(band).chunks_exact(n).all(|q| q[n - 1] >= 1.0);
        }
        top += rows;
    }
    (s, opaque)
}

/// The name Define Pattern gives a pattern without one: the active document's name without its
/// extension ("Pattern" without a document), numbered past the library's existing names. The
/// Define Pattern dialog starts from it.
pub fn default_name(s: &Session) -> String {
    let doc_name = s.active().map(|st| st.doc.name.clone()).unwrap_or_default();
    let base =
        std::path::Path::new(&doc_name).file_stem().map(|x| x.to_string_lossy().to_string()).filter(|b| !b.is_empty()).unwrap_or_else(|| "Pattern".into());
    let taken = |n: &str| s.patterns.items.iter().any(|q| q.name == n);
    if !taken(&base) {
        return base;
    }
    (2..).map(|i| format!("{base} {i}")).find(|n| !taken(n)).unwrap_or(base)
}

/// Longest edge Define Pattern accepts. Its area is limited too, to what the compositor holds
/// (`Pattern::working_bytes`): 8000 x 8000 at 8 bits, and fewer pixels at 16 bits and float,
/// where the working copy is larger per pixel. What is accepted always paints.
const MAX_DEFINE_EDGE: u32 = 8000;

fn define(s: &mut Session, p: &Value) -> Result<Value> {
    let sample = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format().sample;
    define_with_max_pixels(s, p, photocraft_doc::pattern::max_paint_pixels(sample))
}

/// Define a pattern with a bound on its pixel count.
fn define_with_max_pixels(s: &mut Session, p: &Value, max_px: u64) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let doc = &st.doc;
    let r = capture_bounds(doc, p, max_px)?;
    let (mut surf, opaque) = composite_surface(doc, r);
    // Opaque patterns drop their alpha channel (as Photoshop does).
    if opaque {
        let fmt = surf.format();
        surf = surf.convert(PixelFormat::new(fmt.mode, fmt.sample, false));
    }
    let name = match p.get("name").and_then(Value::as_str) {
        Some(n) if !n.trim().is_empty() => n.to_string(),
        _ => default_name(s),
    };
    let mut pat = Pattern { source_mode: Some(doc.mode), ..Pattern::new(name, surf, r.width(), r.height()) };
    let mut table_id = false;
    if doc.mode == ColorMode::Indexed
        && let Some(table) = doc.color_table.clone()
    {
        // Retain an existing legacy ID only when it is already valid for these Indexed colors.
        let matching_legacy = s.patterns.items.iter().any(|entry| {
            entry.id == pat.id
                && entry.source_mode == Some(ColorMode::Indexed)
                && entry.source_table.as_ref().is_some_and(|source| source.colors == table.colors)
        });
        if matching_legacy {
            pat.source_table = Some(table);
        } else {
            pat = pat.with_indexed_source(table);
            table_id = true;
        }
    }
    let id = pat.id.clone();
    let embedded = doc.patterns.iter().find(|entry| entry.id == id);
    let out = info(&pat, (pat.width, pat.height), embedded.is_some(), true);
    // Painting resolves the document's pattern before the library's. Repair its source metadata
    // as an undoable edit, keeping the embedded pixels and name as they are.
    if embedded.is_some_and(|entry| entry.source_table.is_none())
        && let Some(table) = &pat.source_table
    {
        s.edit("Define Pattern", |doc, _| {
            for entry in doc.patterns.iter_mut().filter(|entry| entry.id == id && entry.source_table.is_none()) {
                entry.source_mode = pat.source_mode;
                entry.source_table = Some(table.clone());
            }
            Ok(())
        })?;
    }
    // A .pat round trip retains the ID but drops the source metadata. A new definition
    // can restore it through the library's normal replacement and cache invalidation path.
    let existing = s.patterns.items.iter().find(|q| q.id == id);
    if existing.is_none_or(|entry| table_id && entry.source_table.is_none()) {
        s.patterns.upsert(pat);
    }
    Ok(json!({"pattern": id, "info": out}))
}

/// The default Define Pattern capture, with the same empty-area and size checks as the command.
/// Dialog previews use this before rendering so an invalid capture never allocates a full tile.
pub fn default_capture_bounds(s: &Session) -> Result<Rect> {
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    capture_bounds(doc, &Value::Null, photocraft_doc::pattern::max_paint_pixels(doc.pixel_format().sample))
}

fn capture_bounds(doc: &Document, p: &Value, max_px: u64) -> Result<Rect> {
    let cmd = "edit.definePattern";
    let r = match p.get("rect").and_then(Value::as_array) {
        Some(a) if a.len() == 4 => {
            let v: Vec<i32> = a.iter().map(|x| x.as_f64().unwrap_or(0.0).round() as i32).collect();
            Rect::new(v[0], v[1], v[2], v[3])
        }
        _ => doc.selection.as_ref().map_or(doc.bounds(), |m| m.content_bounds()),
    }
    .intersect(&doc.bounds());
    if r.is_empty() {
        return Err(bad(cmd, "the area is empty"));
    }
    if r.width() > MAX_DEFINE_EDGE || r.height() > MAX_DEFINE_EDGE {
        return Err(bad(cmd, "patterns are limited to 8000 × 8000 px"));
    }
    // A pattern the compositor could not hold would define but paint nothing: 8 bits go to the
    // edge limit, 16-bit documents to 33,554,432 px in all, float to 16,777,216 (4096 × 4096).
    let sample = doc.pixel_format().sample;
    if u64::from(r.width()) * u64::from(r.height()) > max_px {
        return Err(bad(cmd, format!("patterns in a {}-bit document are limited to {max_px} px in all", sample.bytes() * 8)));
    }
    Ok(r)
}

fn library_index(s: &Session, cmd: &str, p: &Value) -> Result<usize> {
    let key = p.get("pattern").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing `pattern` (id or name)"))?;
    let found =
        photocraft_doc::pattern::find(&s.patterns.items, key, key).map(|f| f.id.clone()).ok_or_else(|| bad(cmd, format!("no library pattern \"{key}\"")))?;
    Ok(s.patterns.items.iter().position(|q| q.id == found).unwrap_or(0))
}

fn rename(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "pattern.rename";
    let name = p.get("name").and_then(Value::as_str).filter(|n| !n.trim().is_empty()).ok_or_else(|| bad(cmd, "missing `name`"))?.to_string();
    let i = library_index(s, cmd, p)?;
    let id = s.patterns.items[i].id.clone();
    s.patterns.items[i].name = name.clone();
    // A copy stored in the document is renamed too (a document edit, so undoable).
    if s.active().is_some_and(|d| d.doc.patterns.iter().any(|q| q.id == id)) {
        s.edit("Rename Pattern", |doc, _| {
            for q in doc.patterns.iter_mut().filter(|q| q.id == id) {
                q.name = name.clone();
            }
            Ok(())
        })?;
    }
    Ok(json!({"pattern": id, "name": name}))
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let i = library_index(s, "pattern.delete", p)?;
    let pat = s.patterns.items.remove(i);
    s.patterns.stored.remove(&pat.id);
    Ok(json!({"deleted": pat.id}))
}

fn import(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "pattern.import";
    // A file on disk, or its bytes (a dropped file, the web build).
    let bytes = match (p.get("path").and_then(Value::as_str), p.get("data").and_then(Value::as_str)) {
        (Some(path), _) => std::fs::read(path).map_err(|e| EngineError::Other(format!("{path}: {e}")))?,
        (None, Some(b64)) => photocraft_paint::tile::b64_decode(b64).ok_or_else(|| bad(cmd, "`data` is not base64"))?,
        (None, None) => return Err(bad(cmd, "missing `path` (.pat file) or `data`")),
    };
    let pats = photocraft_io::pattern_map::read_pat(&bytes).map_err(EngineError::Other)?;
    let mut ids = Vec::new();
    for pat in pats {
        ids.push(pat.id.clone());
        s.patterns.stored.remove(&pat.id);
        s.patterns.upsert(pat);
    }
    Ok(json!({"imported": ids, "count": ids.len()}))
}

fn export(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "pattern.export";
    let path = p.get("path").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing `path`"))?;
    let pats: Vec<Pattern> = match p.get("patterns").and_then(Value::as_array) {
        Some(keys) => {
            keys.iter().filter_map(Value::as_str).map(|k| resolve(s, k).ok_or_else(|| bad(cmd, format!("no pattern \"{k}\"")))).collect::<Result<_>>()?
        }
        None => s.patterns.items.iter().map(|p| full(s, p).map_err(|e| bad(cmd, e))).collect::<Result<_>>()?,
    };
    let bytes = photocraft_io::pattern_map::write_pat(&pats).map_err(EngineError::Other)?;
    crate::file_cmds::write_file(path, &bytes)?;
    Ok(json!({"path": path, "count": pats.len(), "bytes": bytes.len()}))
}

/// A pattern's scale, angle, link and phase from `p`. The angle is normalised to (-180, 180];
/// a non-finite angle or a phase beyond ±`MAX_PHASE` is an error (it would render NaN).
pub fn placement(cmd: &str, p: &Value) -> Result<(f32, f32, bool, (f32, f32))> {
    let scale = p.get("scale").and_then(Value::as_f64).unwrap_or(100.0) as f32;
    let max = crate::pattern_fill_cmds::MAX_PHASE;
    let a = p.get("phase").and_then(Value::as_array);
    let c = |i: usize| {
        let v = a.and_then(|a| a.get(i)).and_then(Value::as_f64).unwrap_or(0.0);
        (v.is_finite() && v.abs() <= max).then_some(v as f32).ok_or_else(|| bad(cmd, format!("`phase` needs finite coordinates within ±{max}")))
    };
    let phase = (c(0)?, c(1)?);
    let angle = crate::gradient_fill_cmds::angle_param(cmd, p, 0.0)?;
    Ok(((scale / 100.0).clamp(0.01, 10.0), angle, p.get("link").and_then(Value::as_bool).unwrap_or(true), phase))
}

/// The edit of `layer.newFillLayer.pattern`: a Pattern Fill layer of `pat` placed as `p` asks,
/// above `active`. The Pattern Fill dialog previews it on a copy of the document.
pub(crate) fn insert_fill_layer(
    doc: &mut Document,
    active: &mut Option<photocraft_doc::LayerId>,
    pat: &Pattern,
    p: &Value,
    default_mask: bool,
) -> Result<photocraft_doc::LayerId> {
    let (scale, angle, link, phase) = placement("layer.newFillLayer.pattern", p)?;
    ensure_in_doc(doc, pat);
    let fill = Fill::Pattern { name: pat.name.clone(), scale, id: pat.id.clone(), angle, link, phase };
    let mut l = Layer::new(doc.next_layer_name("Pattern Fill"), LayerContent::Fill(fill));
    crate::commands::mask_new_layer(doc, &mut l, p, "layer.newFillLayer.pattern", default_mask)?;
    // Like Photoshop, an empty pixel layer selected becomes the fill layer instead of getting one
    // above it; it keeps its place, opacity and blending, and a name the user gave it.
    if let Some(id) = *active
        && crate::layer_place::is_empty_pixel_layer(doc, id)
    {
        let target = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if is_default_layer_name(&target.name) {
            target.name = l.name;
        }
        target.content = l.content;
        target.mask = l.mask;
        target.vector_mask = l.vector_mask;
        return Ok(id);
    }
    let id = crate::layer_place::insert_new(doc, *active, l, crate::layer_place::Place::Auto);
    *active = Some(id);
    Ok(id)
}

/// A name new layers get ("Layer 3"), so not one the user chose.
fn is_default_layer_name(name: &str) -> bool {
    name.strip_prefix("Layer ").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// `layer.newFillLayer.pattern`: a Pattern Fill layer above the active one, masked as the Layers panel's Use Default Masks on Fill Layers option says.
fn new_fill_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let pat = resolve_param(s, "layer.newFillLayer.pattern", p)?;
    let default_mask = crate::commands::layer_panel_option(s, "useDefaultMasksOnFillLayers", true);
    let id = s.edit("New Pattern Fill Layer", |doc, active| insert_fill_layer(doc, active, &pat, p, default_mask))?;
    Ok(json!({"layer": id.0, "pattern": pat.id}))
}

/// `brush.texturePattern`: use a pattern as the brush texture, converted to grey as the luminance of its composite over white.
fn brush_texture(s: &mut Session, p: &Value) -> Result<Value> {
    let pat = resolve_param(s, "brush.texturePattern", p)?;
    let n = pat.is_paintable().then(|| usize::try_from(pat.pixel_count()).ok()).flatten();
    let Some(n) = n else {
        return Err(bad("brush.texturePattern", "the pattern is empty or too large to paint"));
    };
    // Brush textures are grey: luminance of the composite over white.
    // Read a band of rows at a time: a whole-tile RGBA copy would cost 16 bytes a pixel.
    let mut lum: Vec<f32> = Vec::new();
    lum.try_reserve_exact(n).map_err(|_| bad("brush.texturePattern", "not enough memory for the pattern"))?;
    for_each_band(&pat, pat.width, pat.height, |band| {
        lum.extend(band.iter().map(|q| {
            let l = 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2];
            l * q[3] + (1.0 - q[3])
        }));
    });
    let tile = photocraft_paint::GrayTile::from_f32(pat.width, pat.height, &lum);
    let t = &mut s.tools.brush.texture;
    t.pattern = photocraft_paint::Pattern::Tile(tile);
    t.enabled = p.get("enabled").and_then(Value::as_bool).unwrap_or(true);
    if let Some(sc) = p.get("scale").and_then(Value::as_f64) {
        t.scale = (sc as f32 / 100.0).clamp(0.01, 10.0);
    }
    Ok(json!({"pattern": pat.id}))
}

/// A swatch colour for UIs (average of the tile), straight RGB.
pub fn average_color(p: &Pattern) -> Color {
    // A pattern too large to paint is averaged over its paintable top-left corner.
    let side = photocraft_doc::pattern::MAX_PAINT_PIXELS.isqrt() as u32;
    let (w, h) = (p.width.min(side), p.height.min(side));
    let mut s = [0.0f32; 3];
    for_each_band(p, w, h, |band| s = band.iter().fold(s, |a, q| [a[0] + q[0], a[1] + q[1], a[2] + q[2]]));
    let n = (u64::from(w) * u64::from(h)).max(1) as f32;
    Color::rgb(s[0] / n, s[1] / n, s[2] / n)
}

/// Calls `f` with the straight RGBA pixels of the top-left `w × h` corner of `p`, a band of rows
/// at a time in row-major order.
fn for_each_band(p: &Pattern, w: u32, h: u32, mut f: impl FnMut(&[[f32; 4]])) {
    let mut band = Vec::new();
    for top in (0..h).step_by(photocraft_doc::pattern::BAND_ROWS as usize) {
        let bottom = (top + photocraft_doc::pattern::BAND_ROWS).min(h);
        band.clear();
        band.resize(w as usize * (bottom - top) as usize, [0.0f32; 4]);
        p.surface.read_rgba_into(Rect::new(0, top as i32, w as i32, bottom as i32), &mut band);
        f(&band);
    }
}

/// A layer mask is the edit target: the active pixel layer's or group's mask is targeted, the active layer is an
/// adjustment layer with a mask, which is what it edits, or every colour channel is hidden with no alpha channel shown, so
/// the mask is the picture (as the desktop's target rule reads it). A shown filter mask is not the layer mask. Define
/// Pattern and Define Brush Preset are greyed then (#18232).
pub fn layer_mask_targeted(s: &Session) -> bool {
    let Some(st) = s.active() else { return false };
    let Some(layer) = st.active_layer.and_then(|id| st.doc.layer(id)).filter(|l| l.mask.is_some()) else { return false };
    if crate::mask_view_cmds::current(st).is_some_and(|v| v.filter) {
        return false;
    }
    match st.channel_view.target {
        crate::channel_cmds::ChannelTarget::LayerMask => true,
        crate::channel_cmds::ChannelTarget::Composite if st.doc.quick_mask.is_none() => {
            let view = &st.channel_view;
            let colors_off = view.visible_colors(crate::channel_cmds::color_count(&st.doc)) == 0;
            let alpha_on = (0..st.doc.channels.len()).any(|i| view.alpha_shown(i));
            matches!(layer.content, LayerContent::Adjustment(_)) || (colors_off && !alpha_on)
        }
        _ => false,
    }
}

fn can_define(s: &Session) -> std::result::Result<(), String> {
    has_doc(s)?;
    if layer_mask_targeted(s) { Err("a layer mask is the target".into()) } else { Ok(()) }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "edit.definePattern",
            label: "Define Pattern…",
            menu: &["Edit"],
            shortcut: None,
            params: r##"{"name":text,"rect":[x0,y0,x1,y1]?} → {"pattern":id} (name: default the document's name numbered past the library's names; rect: default the selection bounds or else the canvas; added to the library from the visible composite)"##,
            enabled: can_define,
            journal: true,
            run: define,
        },
        CommandSpec {
            id: "pattern.list",
            label: "Patterns",
            menu: &[],
            shortcut: None,
            params: "{} → [{id,name,width,height,mode,depth,inDocument,inLibrary}]",
            enabled: always,
            journal: false,
            run: list,
        },
        CommandSpec {
            id: "pattern.rename",
            label: "Rename Pattern",
            menu: &[],
            shortcut: None,
            params: r##"{"pattern":id|name,"name":str}"##,
            enabled: has_pattern,
            journal: true,
            run: rename,
        },
        CommandSpec {
            id: "pattern.delete",
            label: "Delete Pattern",
            menu: &[],
            shortcut: None,
            params: r##"{"pattern":id|name} (library only; documents keep their copy)"##,
            enabled: has_pattern,
            journal: true,
            run: delete,
        },
        CommandSpec {
            id: "pattern.import",
            label: "Import Patterns…",
            menu: &[],
            shortcut: None,
            params: r##"{"path":".pat file"?,"data":base64 bytes? (instead of a path),"group":string? (file name; accepted, currently unused: patterns go to the library)} → {imported:[ids],count}"##,
            enabled: always,
            journal: true,
            run: import,
        },
        CommandSpec {
            id: "pattern.export",
            label: "Export Patterns…",
            menu: &[],
            shortcut: None,
            params: r##"{"path":".pat file","patterns":[id|name]? (default: the whole library)}"##,
            enabled: has_pattern,
            journal: true,
            run: export,
        },
        CommandSpec {
            id: "layer.newFillLayer.pattern",
            label: "Pattern…",
            menu: &["Layer", "New Fill Layer"],
            shortcut: None,
            params: r##"{"pattern":id|name?=first library pattern,"patternName":name? (then `pattern` is an id; the name is used when no pattern has that id),"scale":1..1000=100,"angle":deg=0,"link":bool=true,"phase":[x,y]?,"path":"work"|saved path name|{…path}? (the active path: becomes the vector mask; else the selection is the layer mask)}"##,
            enabled: has_doc,
            journal: true,
            run: new_fill_layer,
        },
        CommandSpec {
            id: "brush.texturePattern",
            label: "Brush Texture Pattern",
            menu: &[],
            shortcut: None,
            params: r##"{"pattern":id|name,"scale":1..1000?,"enabled":bool=true} (sets the session brush's Texture to that pattern)"##,
            enabled: has_pattern,
            journal: true,
            run: brush_texture,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::SampleType;
    use photocraft_doc::LayerId;

    fn session(depth: u64) -> Session {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 40, "height": 30, "depth": depth})).unwrap();
        s
    }

    fn pixel(s: &Session, x: i32, y: i32) -> [f32; 4] {
        let b = photocraft_compose::render(&s.active().unwrap().doc, Rect::new(x, y, x + 1, y + 1));
        b.px[0]
    }

    #[test]
    fn preview_bounds_keep_command_selection_clipping_and_script_rect_rules() {
        let mut s = session(8);
        assert_eq!(default_capture_bounds(&s).unwrap(), s.active().unwrap().doc.bounds());
        let mut selection = Surface::new(PixelFormat::GRAY8);
        selection.fill_rect(Rect::new(-2, 3, 7, 9), &[1.0]);
        std::sync::Arc::make_mut(s.active_mut().unwrap().doc_mut()).selection = Some(selection);
        assert_eq!(default_capture_bounds(&s).unwrap(), Rect::new(0, 3, 7, 9));
        let result = define(&mut s, &json!({"rect": [10.2, 11.8, 15.4, 17.1]})).unwrap();
        assert_eq!(result["info"]["width"], 5);
        assert_eq!(result["info"]["height"], 5);
        std::sync::Arc::make_mut(s.active_mut().unwrap().doc_mut()).selection = Some(Surface::new(PixelFormat::GRAY8));
        assert!(default_capture_bounds(&s).unwrap_err().to_string().contains("the area is empty"));
        assert!(define(&mut s, &Value::Null).unwrap_err().to_string().contains("the area is empty"));
    }

    #[test]
    fn library_has_builtins_and_lists() {
        let mut s = crate::session();
        let v = s.execute("pattern.list", json!({})).unwrap();
        assert!(v.as_array().unwrap().len() >= 6);
        assert!(v[0]["id"].as_str().unwrap().len() == 36);
        // Built-in ids are stable across sessions.
        assert_eq!(builtin()[0].id, crate::session().patterns.items[0].id);
    }

    /// Review of the 8000 px cap: compositing a band of rows at a time gives the pixels and the
    /// opacity of one pass, at every depth, whatever the band height.
    #[test]
    fn banded_compositing_matches_a_single_pass() {
        for depth in [8u64, 16, 32] {
            for transparent in [false, true] {
                let mut s = crate::session();
                let background = if transparent { "transparent" } else { "white" };
                s.execute("file.new", json!({"width": 40, "height": 30, "depth": depth, "background": background})).unwrap();
                crate::tests::fill_active(&mut s, Some(Rect::new(3, 4, 23, 17)), "#336699");
                let doc = &s.active().unwrap().doc;
                let area = Rect::new(2, 1, 38, 29);
                let all = Rect::new(0, 0, 36, 28);
                let (whole, whole_opaque) = composite_surface_in_bands(doc, area, 28);
                for band_rows in [1, 5, 27] {
                    let (banded, opaque) = composite_surface_in_bands(doc, area, band_rows);
                    assert_eq!(opaque, whole_opaque, "depth {depth}, transparent {transparent}, bands of {band_rows}");
                    assert_eq!(banded.read_region(all), whole.read_region(all), "depth {depth}, transparent {transparent}, bands of {band_rows}");
                }
                assert_eq!(whole_opaque, !transparent);
            }
        }
    }

    /// Review of the banded composite: opacity is the stored samples', so an alpha an 8-bit
    /// document stores as 255 is opaque and a float document's 0.999 is not.
    #[test]
    fn alpha_that_stores_as_opaque_counts_as_opaque() {
        for (depth, opaque) in [(8u64, true), (32, false)] {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 8, "height": 8, "depth": depth, "background": "transparent"})).unwrap();
            crate::tests::fill_active(&mut s, None, "#336699");
            s.execute("layer.setProps", json!({"opacity": 0.999})).unwrap();
            let (_, all_opaque) = composite_surface_in_bands(&s.active().unwrap().doc, Rect::new(0, 0, 8, 8), 3);
            assert_eq!(all_opaque, opaque, "depth {depth}");
        }
    }

    /// A pattern at the area limit is paintable and renders; production permits 8000×8000 at 8 bits.
    #[test]
    fn a_pattern_at_the_area_limit_is_defined_and_paints() {
        let mut s = crate::session();
        assert_eq!(MAX_DEFINE_EDGE, 8000);
        assert!(photocraft_doc::pattern::max_paint_pixels(SampleType::U8) >= 8000 * 8000);
        assert_eq!(photocraft_doc::pattern::working_bytes_for(8000 * 8000, SampleType::U8), 8000 * 8000 * 4);
        let (side, max_px) = (80, 80 * 80);
        s.execute("file.new", json!({"width": side, "height": side, "depth": 8})).unwrap();
        crate::tests::fill_active(&mut s, None, "#336699");
        assert!(define_with_max_pixels(&mut s, &json!({"name": "Too large"}), max_px - 1).is_err());
        define_with_max_pixels(&mut s, &json!({"name": "Largest"}), max_px).unwrap();
        let p = s.patterns.items.iter().find(|p| p.name == "Largest").unwrap();
        assert_eq!((p.width, p.height), (side, side));
        // A small pattern uses the expanded float representation, unlike the largest 8-bit one.
        assert!(p.is_paintable() && p.working_bytes() == max_px * 16);
        s.execute("file.new", json!({"width": 40, "height": 30, "depth": 8})).unwrap();
        s.execute("layer.newFillLayer.pattern", json!({"pattern": "Largest"})).unwrap();
        let [r, g, b, a] = pixel(&s, 5, 5);
        assert!(a == 1.0 && (r - 0.2).abs() < 0.01 && (g - 0.4).abs() < 0.01 && (b - 0.6).abs() < 0.01, "{:?}", [r, g, b, a]);
    }

    #[test]
    fn pattern_fill_layer_renders_at_every_depth_and_undoes() {
        for depth in [8u64, 16, 32] {
            let mut s = session(depth);
            let r = s.execute("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard"})).unwrap();
            let id = LayerId(r["layer"].as_u64().unwrap());
            let st = s.active().unwrap();
            assert_eq!(st.doc.patterns.len(), 1, "copied into the document");
            assert!(matches!(&st.doc.layer(id).unwrap().content, LayerContent::Fill(Fill::Pattern { .. })));
            // Checkerboard: 8 px squares of 0.8 and 1.0 grey from the canvas origin.
            let (a, b) = (pixel(&s, 1, 1), pixel(&s, 9, 1));
            assert!((a[0] - 0.8).abs() < 0.01 && (b[0] - 1.0).abs() < 0.01, "{depth}: {a:?} {b:?}");
            s.undo();
            assert!(s.active().unwrap().doc.patterns.is_empty());
            assert!(s.execute("layer.newFillLayer.pattern", json!({"pattern": "nope"})).is_err());
        }
    }

    #[test]
    fn pattern_placement_rejects_non_finite_angle_and_phase() {
        // 1e39 overflowed f32 to infinity: a NaN render, and a fill layer .pcraft refused to save.
        let mut s = session(8);
        let n = s.active().unwrap().doc.layers.len();
        for bad in [json!({"angle": 1e39}), json!({"angle": "x"}), json!({"phase": [1e39, 0]}), json!({"phase": [0, -1e300]})] {
            let mut p = json!({"pattern": "Checkerboard", "contents": "pattern", "x": 1, "y": 1});
            p.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
            assert!(s.execute("layer.newFillLayer.pattern", p).is_err(), "{bad}");
        }
        assert_eq!(s.active().unwrap().doc.layers.len(), n);
        // The angle is normalised to (-180, 180] like the Pattern Fill dialog's.
        let r = s.execute("layer.newFillLayer.pattern", json!({"pattern": "Checkerboard", "angle": 270, "phase": [3, -4]})).unwrap();
        let id = LayerId(r["layer"].as_u64().unwrap());
        let Some(LayerContent::Fill(Fill::Pattern { angle, phase, .. })) = s.active().unwrap().doc.layer(id).map(|l| &l.content) else { panic!() };
        assert_eq!((*angle, *phase), (-90.0, (3.0, -4.0)));
    }

    #[test]
    fn a_pattern_too_large_to_paint_is_refused_not_allocated() {
        // width × height overflows u32: this panicked (debug) or wrapped (release).
        let mut s = session(8);
        let huge = Pattern {
            id: "huge".into(),
            name: "Huge".into(),
            width: 65_536,
            height: 65_536,
            source_mode: None,
            source_table: None,
            surface: Surface::new(PixelFormat::RGBA8),
        };
        s.patterns.items.push(huge);
        let e = s.execute("brush.texturePattern", json!({"pattern": "huge"})).unwrap_err();
        assert!(e.to_string().contains("would paint nothing") && e.to_string().contains("65536 × 65536"), "{e}");
    }
}
