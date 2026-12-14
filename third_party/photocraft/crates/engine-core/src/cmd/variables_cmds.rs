//! Image › Variables and Data Sets, and the File menu's data-set import/export — Photoshop's
//! data-driven graphics. Define variables that bind a layer's visibility, text or pixels to named
//! data slots, then apply a data set (a row of values) to render a variation. Everything is
//! headless and scriptable, so an agent can bind a template once and batch-render many files over
//! the CLI/MCP (`file.export.dataSetsAsFiles`).

use std::sync::Arc;

use photocraft_algo::resample::{Resample, resize_surface, translate_surface};
use photocraft_doc::text::{ParagraphRun, TextRun};
use photocraft_doc::variables::Value as VarValue;
use photocraft_doc::{DataSet, DataValue, Document, LayerContent, LayerId, PixelAlign, PixelMethod, VarKind, VariableDef, Variables};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn has_data_sets(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or_else(|| "no document".to_string())?;
    if st.doc.variables.data_sets.is_empty() {
        return Err("no data sets in document".into());
    }
    Ok(())
}

/// File > Import > Variable Data Sets needs variables to fill: without any, every header column
/// is an unknown name and the import makes empty data sets (#13920).
fn has_variables(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or_else(|| "no document".to_string())?;
    if st.doc.variables.defs.is_empty() {
        return Err("no variables in document".into());
    }
    Ok(())
}

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

// --------------------------------------------------------------------------- parse helpers

fn parse_kind(v: &Value) -> Option<VarKind> {
    match v.get("type").and_then(Value::as_str)? {
        "visibility" => Some(VarKind::Visibility),
        "textReplacement" | "text" => Some(VarKind::TextReplacement),
        "pixelReplacement" | "pixel" => {
            let method = match v.get("method").and_then(Value::as_str) {
                Some("fill") => PixelMethod::Fill,
                Some("asIs") => PixelMethod::AsIs,
                Some("conform") => PixelMethod::Conform,
                _ => PixelMethod::Fit,
            };
            let align = match v.get("align").and_then(Value::as_str) {
                Some("topLeft") => PixelAlign::TopLeft,
                Some("topCenter") => PixelAlign::TopCenter,
                Some("topRight") => PixelAlign::TopRight,
                Some("centerLeft") => PixelAlign::CenterLeft,
                Some("centerRight") => PixelAlign::CenterRight,
                Some("bottomLeft") => PixelAlign::BottomLeft,
                Some("bottomCenter") => PixelAlign::BottomCenter,
                Some("bottomRight") => PixelAlign::BottomRight,
                _ => PixelAlign::Center,
            };
            let clip = v.get("clip").and_then(Value::as_bool).unwrap_or(false);
            Some(VarKind::PixelReplacement { method, align, clip })
        }
        _ => None,
    }
}

fn kind_json(k: &VarKind) -> Value {
    match k {
        VarKind::Visibility => json!({"type": "visibility"}),
        VarKind::TextReplacement => json!({"type": "textReplacement"}),
        VarKind::PixelReplacement { method, align, clip } => {
            let a = format!("{align:?}");
            let align = a[..1].to_lowercase() + &a[1..];
            json!({
                "type": "pixelReplacement",
                "method": method,
                "align": align,
                "clip": clip,
            })
        }
    }
}

/// `a` with `b`'s fields added (both are JSON objects).
fn merged(mut a: Value, b: Value) -> Value {
    if let (Some(ao), Value::Object(bo)) = (a.as_object_mut(), b) {
        ao.extend(bo);
    }
    a
}

fn value_json(v: &VarValue) -> Value {
    match v {
        VarValue::Visibility(b) => json!({"kind": "visibility", "value": b}),
        VarValue::Text(t) => json!({"kind": "text", "value": t}),
        VarValue::Pixels(p) => json!({"kind": "pixels", "value": p}),
    }
}

fn parse_value(v: &Value) -> Option<VarValue> {
    let var = v.get("variable").and_then(Value::as_str)?.to_string();
    let _ = var; // the caller keeps the name
    match v.get("kind").and_then(Value::as_str) {
        Some("visibility") => Some(VarValue::Visibility(v.get("value").and_then(Value::as_bool)?)),
        Some("text") => Some(VarValue::Text(v.get("value").and_then(Value::as_str)?.to_string())),
        Some("pixels") => Some(VarValue::Pixels(v.get("value").and_then(Value::as_str)?.to_string())),
        _ => None,
    }
}

/// Mutate the document's variables without a history step (config, not a canvas edit).
fn set_vars(s: &mut Session, f: impl FnOnce(&mut Variables)) -> Result<()> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    let mut doc = (*st.doc).clone();
    f(&mut doc.variables);
    *st.doc_mut() = Arc::new(doc);
    st.revision += 1;
    st.record_unknown_damage();
    st.last_damage = Some(photocraft_geom::Rect::EMPTY);
    st.record_damage();
    Ok(())
}

// --------------------------------------------------------------------------- commands

fn define(s: &mut Session, p: &Value) -> Result<Value> {
    let defs_in = p.get("defs").and_then(Value::as_array).ok_or_else(|| bad("image.variables.define", "need `defs`"))?;
    let doc = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    let mut defs = Vec::with_capacity(defs_in.len());
    for d in defs_in {
        let name = d.get("name").and_then(Value::as_str).ok_or_else(|| bad("image.variables.define", "a def needs `name`"))?;
        let layer = LayerId(d.get("layer").and_then(Value::as_u64).ok_or_else(|| bad("image.variables.define", "a def needs `layer`"))?);
        if doc.layer(layer).is_none() {
            return Err(EngineError::NoLayer(layer));
        }
        let kind = parse_kind(d).ok_or_else(|| bad("image.variables.define", "a def needs a valid `type`"))?;
        if defs.iter().any(|e: &VariableDef| e.name == name) {
            return Err(bad("image.variables.define", format!("duplicate variable `{name}`")));
        }
        defs.push(VariableDef { name: name.to_string(), layer, kind });
    }
    set_vars(s, |v| v.defs = defs)?;
    list(s)
}

fn data_sets(s: &mut Session, p: &Value) -> Result<Value> {
    let rows = p.get("dataSets").and_then(Value::as_array).ok_or_else(|| bad("image.variables.dataSets", "need `dataSets`"))?;
    let mut sets = Vec::with_capacity(rows.len());
    for r in rows {
        let name = r.get("name").and_then(Value::as_str).ok_or_else(|| bad("image.variables.dataSets", "a data set needs `name`"))?;
        let mut values = Vec::new();
        for v in r.get("values").and_then(Value::as_array).into_iter().flatten() {
            let variable = v.get("variable").and_then(Value::as_str).ok_or_else(|| bad("image.variables.dataSets", "a value needs `variable`"))?;
            let value = parse_value(v).ok_or_else(|| bad("image.variables.dataSets", "a value needs `kind` and `value`"))?;
            values.push(DataValue { variable: variable.to_string(), value });
        }
        sets.push(DataSet { name: name.to_string(), values });
    }
    let append = p.get("append").and_then(Value::as_bool).unwrap_or(false);
    set_vars(s, |v| {
        if append {
            v.data_sets.extend(sets);
        } else {
            v.data_sets = sets;
        }
    })?;
    list(s)
}

/// Apply one data set's values to the document (visibility, text, pixels). A history step.
fn apply_to_doc(doc: &mut Document, vars: &Variables, set: &DataSet) -> Result<()> {
    for dv in &set.values {
        let Some(def) = vars.def(&dv.variable) else { continue };
        match (&def.kind, &dv.value) {
            (VarKind::Visibility, VarValue::Visibility(show)) => {
                if let Some(l) = doc.layer_mut(def.layer) {
                    l.visible = *show;
                }
            }
            (VarKind::TextReplacement, VarValue::Text(text)) => {
                let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
                if let Some(l) = doc.layer_mut(def.layer)
                    && let LayerContent::Text(t) = &mut l.content
                {
                    // As in Photoshop, the new text takes the style of the first character it
                    // replaces (and its paragraph's settings): clearing the runs fell back to the
                    // summary style and lost weight, italic, tracking, caps… (#2742).
                    let style = t.char_runs().into_iter().next().map(|r| r.style).unwrap_or_default();
                    let para = t.paragraph_runs().into_iter().next().map(|r| r.style).unwrap_or_default();
                    t.text = text.clone();
                    t.runs = vec![TextRun { len: t.text.len(), style }];
                    t.paragraphs = vec![ParagraphRun { len: t.text.len(), style: para }];
                    t.sync_summary();
                    // The compositor draws a type layer from its cache: clearing it left the
                    // layer blank until some other edit re-rendered it (#990).
                    crate::type_cmds::refresh_at(dpi, format, t);
                }
            }
            (VarKind::PixelReplacement { method, align, clip }, VarValue::Pixels(path)) => {
                replace_pixels(doc, def.layer, path, *method, *align, *clip)?;
            }
            _ => {} // value type doesn't match the variable kind: skip
        }
    }
    Ok(())
}

/// Replace a pixel layer's content with an image file, scaled (method) and aligned.
fn replace_pixels(doc: &mut Document, layer: LayerId, path: &str, method: PixelMethod, align: PixelAlign, clip: bool) -> Result<()> {
    let target = doc.layer(layer).and_then(|l| l.surface()).map(|s| s.content_bounds()).filter(|r| !r.is_empty()).unwrap_or_else(|| doc.bounds());
    if target.is_empty() {
        return Ok(());
    }
    let fmt = doc.pixel_format();
    // The path is stored in the document's data sets.
    let file = crate::doc_path::resolve(path).map_err(|why| crate::doc_path::refusal("the image", path, why))?;
    let bytes = std::fs::read(&file).map_err(|e| match e.kind() {
        // The reference application's alert; the error also names the file (#14500).
        std::io::ErrorKind::NotFound => EngineError::Other(format!("{DATA_SET_FILE_MISSING} ({path})")),
        _ => EngineError::Other(format!("read `{path}`: {e}")),
    })?;
    let src = crate::file_cmds::import(path, &bytes)?;
    let img = crate::file_cmds::flattened(&src, fmt);
    let (iw, ih) = (src.size.width.max(1) as f64, src.size.height.max(1) as f64);
    let (tw, th) = (target.width() as f64, target.height() as f64);
    let (sx, sy) = match method {
        PixelMethod::Fit => {
            let k = (tw / iw).min(th / ih);
            (k, k)
        }
        PixelMethod::Fill => {
            let k = (tw / iw).max(th / ih);
            (k, k)
        }
        PixelMethod::Conform => (tw / iw, th / ih),
        PixelMethod::AsIs => (1.0, 1.0),
    };
    let scaled = if (sx - 1.0).abs() > 1e-9 || (sy - 1.0).abs() > 1e-9 { resize_surface(&img, sx, sy, Resample::Bicubic) } else { img };
    let (sw, sh) = (iw * sx, ih * sy);
    // Aligned placement within the target rect.
    let fx = match align {
        PixelAlign::TopLeft | PixelAlign::CenterLeft | PixelAlign::BottomLeft => 0.0,
        PixelAlign::TopRight | PixelAlign::CenterRight | PixelAlign::BottomRight => 1.0,
        _ => 0.5,
    };
    let fy = match align {
        PixelAlign::TopLeft | PixelAlign::TopCenter | PixelAlign::TopRight => 0.0,
        PixelAlign::BottomLeft | PixelAlign::BottomCenter | PixelAlign::BottomRight => 1.0,
        _ => 0.5,
    };
    let dx = (target.x0 as f64 + (tw - sw) * fx).round() as i32;
    let dy = (target.y0 as f64 + (th - sh) * fy).round() as i32;
    let placed = translate_surface(&scaled, dx, dy);
    let placed = if clip { photocraft_algo::resample::crop_surface(&placed, target) } else { placed };
    if let Some(l) = doc.layer_mut(layer)
        && let LayerContent::Raster(sfc) = &mut l.content
    {
        *sfc = placed;
    }
    Ok(())
}

/// Pixel Replacement reads image files, so an untrusted session's gate judges each path a data
/// set would read: whether it is applied or exported, the path is document data.
fn authorize_pixel_paths(s: &Session, set: &DataSet) -> Result<()> {
    if let Some(auth) = s.authorize {
        for dv in &set.values {
            if let VarValue::Pixels(path) = &dv.value {
                auth("image.applyDataSet", &json!({"path": path}))?;
            }
        }
    }
    Ok(())
}

fn apply_data_set(s: &mut Session, p: &Value) -> Result<Value> {
    let (set, idx) = resolve_set(s, p, "image.applyDataSet")?;
    let vars = s.active().ok_or(EngineError::NoDocument)?.doc.variables.clone();
    authorize_pixel_paths(s, &set)?;
    // One history state named exactly "Apply Data Set", whatever the set is called (#14498).
    let label = "Apply Data Set";
    if replaces_locked_text(&s.active().ok_or(EngineError::NoDocument)?.doc, &vars, &set) {
        // As in the reference application, nothing of the set is applied, but the attempt is
        // still a history state (one that changes nothing), and the alert names no layer (#14499).
        s.edit(label, |_, _| Ok(()))?;
        return Err(EngineError::Other(DATA_SET_LAYER_LOCKED.into()));
    }
    match s.edit(label, |doc, _| apply_to_doc(doc, &vars, &set)) {
        // A missing replacement file applies nothing of the set (the edit is dropped whole), but
        // the attempt is still a history state that changes nothing, as for a locked layer (#14500).
        Err(EngineError::Other(m)) if m.starts_with(DATA_SET_FILE_MISSING) => {
            s.edit(label, |_, _| Ok(()))?;
            return Err(EngineError::Other(m));
        }
        r => r?,
    }
    set_vars(s, |v| v.active = Some(idx))?;
    Ok(json!({"applied": set.name, "index": idx}))
}

/// The document as `image.applyDataSet {"index": index}` would leave it, built without touching the
/// session: the Apply Data Set dialog's Preview (#14496). It reads replacement images as the
/// command does (the same path gate, relative to the document) and fails as a whole, so a set
/// that can't be applied never gives a partly applied preview.
pub fn data_set_preview(s: &Session, index: usize) -> Result<Document> {
    let (set, _) = resolve_set(s, &json!({"index": index}), "image.applyDataSet")?;
    authorize_pixel_paths(s, &set)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let _authorization = crate::jobs::render_authorization_scope(s.authorize);
    let _document = crate::doc_path::scope(st.path.as_deref().map(std::path::Path::new));
    // The command refuses a set that replaces locked text and applies none of it (#14499).
    if replaces_locked_text(&st.doc, &st.doc.variables, &set) {
        return Err(EngineError::Other(DATA_SET_LAYER_LOCKED.into()));
    }
    let mut doc = (*st.doc).clone();
    apply_to_doc(&mut doc, &st.doc.variables, &set)?;
    Ok(doc)
}

/// The reference application's alert when Apply Data Set would replace the text of a layer
/// under Lock All.
pub const DATA_SET_LAYER_LOCKED: &str = "Could not apply data set because the layer is locked.";

/// The reference application's alert when a Pixel Replacement value names a file that does not
/// exist. The command's error starts with it and names the file in parentheses.
pub const DATA_SET_FILE_MISSING: &str = "Could not apply data set because the replacement file was not found.";

/// Whether `set` has a Text value for a type layer with its own Lock All. Visibility and Pixel
/// Replacement values still apply to locked layers, as in the reference application; partial
/// locks and a locked group were not measured and keep applying (#14499).
fn replaces_locked_text(doc: &Document, vars: &Variables, set: &DataSet) -> bool {
    set.values.iter().any(|dv| {
        matches!(dv.value, VarValue::Text(_))
            && vars.def(&dv.variable).is_some_and(|def| {
                matches!(def.kind, VarKind::TextReplacement) && doc.layer(def.layer).is_some_and(|l| l.locks.all && matches!(l.content, LayerContent::Text(_)))
            })
    })
}

/// Resolve a data set from `{name}` or `{index}`.
fn resolve_set(s: &Session, p: &Value, cmd: &str) -> Result<(DataSet, usize)> {
    let vars = &s.active().ok_or(EngineError::NoDocument)?.doc.variables;
    if let Some(name) = p.get("name").and_then(Value::as_str) {
        let i = vars.data_set_index(name).ok_or_else(|| bad(cmd, format!("no data set `{name}`")))?;
        Ok((vars.data_sets[i].clone(), i))
    } else if let Some(i) = p.get("index").and_then(Value::as_u64) {
        let i = i as usize;
        vars.data_sets.get(i).map(|d| (d.clone(), i)).ok_or_else(|| bad(cmd, format!("no data set at index {i}")))
    } else {
        Err(bad(cmd, "need `name` or `index`"))
    }
}

/// Import data sets from a CSV: the header row holds variable names, each later row is a data set.
/// A value is a boolean (true/false) for a Visibility variable, a path for a Pixel Replacement
/// variable, else text. The first column may be a data-set name (header empty or `DataSet`).
fn import_data_sets(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p.get("path").and_then(Value::as_str).ok_or_else(|| bad("file.import.variableDataSets", "need `path`"))?;
    let text = std::fs::read_to_string(path).map_err(|e| EngineError::Other(format!("read `{path}`: {e}")))?;
    import_data_sets_text(s, &text, p)
}

/// The body of `file.import.variableDataSets` over CSV text already read: automation reads the
/// file beneath its read root and hands the text over (#3216).
pub fn import_data_sets_text(s: &mut Session, text: &str, p: &Value) -> Result<Value> {
    let delim = p.get("delimiter").and_then(Value::as_str).and_then(|d| d.bytes().next()).unwrap_or(b',');
    // Excel's "CSV UTF-8" starts with a byte order mark that is not part of the first header cell.
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let vars = s.active().ok_or(EngineError::NoDocument)?.doc.variables.clone();
    let mut records = csv_records(text).filter(|r| !r.trim().is_empty());
    let header: Vec<String> = records.next().map(|h| split_csv(h, delim)).unwrap_or_default();
    if header.is_empty() {
        return Err(bad("file.import.variableDataSets", "empty CSV"));
    }
    let named = header[0].trim().is_empty() || header[0].eq_ignore_ascii_case("dataset");
    let mut sets = Vec::new();
    for (row, record) in records.enumerate() {
        let cells = split_csv(record, delim);
        let name = if named {
            cells.first().cloned().filter(|c| !c.trim().is_empty()).unwrap_or_else(|| format!("Data Set {}", row + 1))
        } else {
            format!("Data Set {}", row + 1)
        };
        let start = if named { 1 } else { 0 };
        let mut values = Vec::new();
        for (ci, var) in header.iter().enumerate().skip(start) {
            let Some(cell) = cells.get(ci) else { continue };
            let Some(def) = vars.def(var) else { continue };
            let value = match def.kind {
                VarKind::Visibility => VarValue::Visibility(cell.trim().eq_ignore_ascii_case("true")),
                VarKind::PixelReplacement { .. } => VarValue::Pixels(cell.clone()),
                VarKind::TextReplacement => VarValue::Text(cell.clone()),
            };
            values.push(DataValue { variable: var.clone(), value });
        }
        sets.push(DataSet { name, values });
    }
    let n = sets.len();
    s.edit("Import Data Sets", |doc, _| {
        doc.variables.data_sets = sets;
        Ok(())
    })?;
    Ok(json!({"imported": n}))
}

/// Split logical CSV records without changing line endings inside quoted fields.
fn csv_records(text: &str) -> impl Iterator<Item = &str> {
    let mut chars = text.char_indices();
    let mut start = 0;
    std::iter::from_fn(move || {
        let mut quoted = false;
        for (end, c) in chars.by_ref() {
            if c == '"' {
                // An escaped quote pair toggles twice, leaving the surrounding state intact.
                quoted = !quoted;
            } else if c == '\n' && !quoted {
                let record = text.get(start..end)?;
                start = end.saturating_add(1);
                return Some(record.strip_suffix('\r').unwrap_or(record));
            }
        }
        let record = text.get(start..)?;
        start = text.len();
        (!record.is_empty()).then_some(record)
    })
}

/// Minimal CSV field splitter with double-quote support.
fn split_csv(line: &str, delim: u8) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let delim = char::from(delim);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    let _ = chars.next();
                } else {
                    in_q = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_q = true;
        } else if c == delim {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

/// Apply each data set to a copy of the document and export it, as a layered PSD by default.
/// Returns the files and encoder warnings, with optional skip/stop results for missing images.
fn export_as_files(s: &mut Session, p: &Value) -> Result<Value> {
    let dir = p.get("dir").and_then(Value::as_str).ok_or_else(|| bad("file.export.dataSetsAsFiles", "need `dir`"))?.to_string();
    // The directory appears only once the batch has been planned, as it always did, so a batch
    // rejected for colliding names still leaves no directory behind.
    let mut made_dir = false;
    let report = export_data_sets_report_with(s, p, |name, bytes| {
        if !made_dir {
            std::fs::create_dir_all(&dir).map_err(|e| EngineError::Other(format!("mkdir `{dir}`: {e}")))?;
            made_dir = true;
        }
        crate::file_cmds::write_file(&format!("{dir}/{name}"), bytes)
    })?;
    let files: Vec<String> = report.files.iter().map(|name| format!("{dir}/{name}")).collect();
    Ok(report.json(files))
}

/// What a data-set export with a `missingImage` mode does when a set's Pixel Replacement image
/// does not exist (#13767).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MissingImage {
    /// The export ends with the missing-file error; the files written before it stay (the default).
    Error,
    /// The set is left out, listed in `skipped`, and the export goes on.
    Skip,
    /// The export ends without an error at that set; the result names it in `stopped`.
    Stop,
}

/// The data set a `missingImage: "stop"` export stopped at: its name, its 0-based position in the
/// batch (the `start` that resumes after it is `index + 1`), how many sets come after it and the
/// missing-file error it would have ended with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoppedDataSet {
    pub name: String,
    pub index: usize,
    pub remaining: usize,
    pub error: String,
}

/// What a data-set export did: the filenames written, in order, the sets left out for a missing
/// replacement image (`missingImage: "skip"`) and the set a `"stop"` export stopped at.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DataSetsExportReport {
    pub files: Vec<String>,
    pub skipped: Vec<String>,
    pub warnings: Vec<String>,
    pub stopped: Option<StoppedDataSet>,
}

impl DataSetsExportReport {
    /// The command's result, with `files` as the caller names them (joined to its folder).
    pub fn json(&self, files: Vec<String>) -> Value {
        let count = files.len();
        let mut out = json!({"files": files, "count": count, "warnings": self.warnings});
        // Listed only when a set was left out, so an export without a missing image reads as before.
        if !self.skipped.is_empty() {
            out["skipped"] = json!(self.skipped);
        }
        if let Some(stop) = &self.stopped {
            out["stopped"] = json!({"name": stop.name, "index": stop.index, "remaining": stop.remaining, "error": stop.error});
        }
        out
    }
}

/// The bodies of `file.export.dataSetsAsFiles`, streamed to `write` as a single-component
/// filename plus its bytes: one layered PSD per data set by default (`extension` only changes the
/// case of `.psd`), or one file in another `format`. The whole batch is planned first,
/// so colliding names are rejected before any file is written, and automation writes exactly
/// these bytes beneath its write root (#3216) — the two paths cannot drift. Returns the
/// filenames written, in order.
pub fn export_data_sets_with(s: &Session, p: &Value, write: impl FnMut(&str, &[u8]) -> Result<()>) -> Result<Vec<String>> {
    export_data_sets_report_with(s, p, write).map(|report| report.files)
}

/// [`export_data_sets_with`] that also says which sets a missing replacement image left out or
/// stopped at (`missingImage`, #13767). `start` resumes a batch at that 0-based position: the
/// sets before it are not written, and `{index}` keeps counting from the first set.
pub fn export_data_sets_report_with(s: &Session, p: &Value, mut write: impl FnMut(&str, &[u8]) -> Result<()>) -> Result<DataSetsExportReport> {
    let missing = match p.get("missingImage") {
        None | Some(Value::Null) => MissingImage::Error,
        Some(v) => match v.as_str() {
            Some("error") => MissingImage::Error,
            Some("skip") => MissingImage::Skip,
            Some("stop") => MissingImage::Stop,
            _ => return Err(bad("file.export.dataSetsAsFiles", "`missingImage` must be \"error\", \"skip\" or \"stop\"")),
        },
    };
    let start = match p.get("start") {
        None | Some(Value::Null) => 0,
        Some(v) => {
            v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| bad("file.export.dataSetsAsFiles", "`start` must be a whole number from 0"))?
        }
    };
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let original = st.doc.clone();
    let vars = original.variables.clone();
    let wanted: Option<Vec<String>> = p.get("dataSets").and_then(Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect());
    // Each chosen set keeps its place among the document's data sets, whatever its name repeats (CodeRabbit on #16239).
    let chosen: Vec<(usize, &DataSet)> = vars.data_sets.iter().enumerate().filter(|(_, d)| wanted.as_ref().is_none_or(|w| w.contains(&d.name))).collect();
    let positions: Vec<usize> = chosen.iter().map(|(i, _)| *i).collect();
    let sets: Vec<DataSet> = chosen.into_iter().map(|(_, d)| d.clone()).collect();
    if sets.is_empty() {
        return Err(bad("file.export.dataSetsAsFiles", "no data sets to export"));
    }
    if start >= sets.len() {
        return Err(bad("file.export.dataSetsAsFiles", format!("`start` {start} is past the last of {} data sets", sets.len())));
    }
    // Judge every image path before anything is written, as Apply Data Set does.
    for set in &sets {
        authorize_pixel_paths(s, set)?;
    }
    // The dialog writes only PSD (#13754); the command's `format` keeps every other format for
    // agents and scripts. Omitted or null means a layered PSD. Checked after the image paths so a
    // refused path keeps its error. A value that is not a string is an error, never silently
    // ignored. The format becomes each file's extension, so it is a bare name (`png`, `.jpg`), as
    // in Export Layers to Files: a separator or `..` in it would place files outside `dir`.
    let format: String = match p.get("format") {
        None | Some(Value::Null) => "psd".into(),
        Some(Value::String(f)) => crate::file_cmds::bare_format(f)
            .ok_or_else(|| bad("file.export.dataSetsAsFiles", format!("`format` is a format name such as `psd` or `png`, not `{f}`")))?,
        Some(other) => return Err(bad("file.export.dataSetsAsFiles", format!("`format` is a format name, not {other}"))),
    };
    let is_psd = format == "psd";
    // A PSD's extension is `.psd` (default) or `.PSD`: only the case changes (#13754). Another
    // format names its files after the format; `extension` is PSD-only.
    let extension = match p.get("extension") {
        None | Some(Value::Null) => format.as_str(),
        Some(other) if !is_psd => {
            return Err(bad("file.export.dataSetsAsFiles", format!("`extension` applies to PSD only, not to format `{format}` (got {other})")));
        }
        Some(Value::String(e)) if matches!(e.as_str(), ".psd" | "psd") => "psd",
        Some(Value::String(e)) if matches!(e.as_str(), ".PSD" | "PSD") => "PSD",
        Some(other) => return Err(bad("file.export.dataSetsAsFiles", format!("`extension` is `.psd` or `.PSD`, not {other}"))),
    };
    // Every format is written through the shared save path as Save As writes it: the document's
    // own encoding (a JPEG at its quality, a WebP lossy or lossless as it was opened), with the
    // File Handling preferences that apply to PSD/PSB (image previews, Maximize Compatibility)
    // and .pcraft (full-size composite). Ask When Saving has no dialog here, so it saves them,
    // as Save As does. The command takes no other save params.
    let file_handling = &s.prefs().file_handling;
    let save = crate::file_cmds::SaveOpts {
        image_previews: file_handling.image_previews != crate::prefs::Ask::Never,
        psd_maximize_compatibility: file_handling.maximize_psd_compatibility != crate::prefs::Ask::Never,
        pcraft_full_composite: file_handling.pcraft_full_composite,
        ..Default::default()
    };
    // Callers outside `Session::execute` (headless workspace exports) carry the session's gate
    // and the document's path into `encode` and `apply_to_doc`: a PSD embeds no file a linked
    // smart object names, and stored relative paths resolve as they do through the command.
    let _authorization = crate::jobs::render_authorization_scope(s.authorize);
    let _document = crate::doc_path::scope(st.path.as_deref().map(std::path::Path::new));
    // Filename template: `{name}` (the data-set name, with only the characters illegal in file names replaced), `{index}`
    // (1-based, three digits), `{number}`, `{paddedNumber}`, `{document}`. Default `{name}`.
    let template = p.get("naming").and_then(Value::as_str).unwrap_or("{name}");
    // A document name is not a path: a separator in it, or a stem of `.` / `..` before a `/` in
    // the template, must not leave `dir`.
    let doc_stem: String = original
        .name
        .rsplit_once('.')
        .map_or(original.name.as_str(), |(a, _)| a)
        .chars()
        .map(|c| if c.is_control() || "/\\<>:\"|?*".contains(c) { '_' } else { c })
        .collect();
    let doc_stem = if matches!(doc_stem.as_str(), "" | "." | "..") { "_".to_string() } else { doc_stem };
    // Plan the whole batch before writing: sanitised names or a constant template may collide.
    // Match the case-insensitive comparison used by the other batch exporters.
    let mut claimed = std::collections::HashMap::new();
    let mut names = Vec::new();
    // As in Photoshop (#13758): a data set name keeps its spaces and other legal characters, and only the nine
    // characters Windows refuses are mapped, one for one. Typed text in `naming` maps the same ones, except the
    // separators `/` and `\`, which make folders there. `{number}` is the set's place among the document's data
    // sets, `{paddedNumber}` the same padded to the digits of their count.
    let file_char = |c: char| match c {
        '/' | '\\' | '|' => '_',
        ':' | '*' | '?' => '-',
        '"' => '\'',
        '<' => '(',
        '>' => ')',
        c if c.is_control() => '_',
        c => c,
    };
    let typed: String = template.chars().map(|c| if c == '/' || c == '\\' { c } else { file_char(c) }).collect();
    let width = vars.data_sets.len().to_string().len();
    for (n, set) in sets.iter().enumerate() {
        let safe: String = set.name.chars().map(file_char).collect();
        // A name of only dots and spaces (`.`, `..`, `...`) would name the folder itself, or resolve to its parent before
        // a `/` in the template (Windows trims them).
        let safe = if safe.chars().all(|c| c == '.' || c == ' ') { "_".to_string() } else { safe };
        let number = positions.get(n).copied().unwrap_or(n) + 1;
        // One pass over the template: a token inside an inserted value is not expanded again.
        let index = format!("{:03}", n + 1);
        let number_text = number.to_string();
        let padded = format!("{number:0width$}");
        let stem = expand_tokens(
            &typed,
            &[
                ("{name}", safe.as_str()),
                ("{index}", index.as_str()),
                ("{number}", number_text.as_str()),
                ("{paddedNumber}", padded.as_str()),
                ("{document}", doc_stem.as_str()),
            ],
        );
        // Each folder the template makes is checked too: `{document}/{name}` of `nul.psd` would
        // otherwise write into the `nul` device.
        let name: String = format!("{stem}.{extension}")
            .split_inclusive(['/', '\\'])
            .map(|part| {
                let sep = ["/", "\\"].into_iter().find(|s| part.ends_with(s)).unwrap_or("");
                crate::file_cmds::portable_device_name(part.strip_suffix(sep).unwrap_or(part).to_string()) + sep
            })
            .collect();
        if let Some(first) = claimed.insert(collision_key(&name), &set.name) {
            return Err(bad(
                "file.export.dataSetsAsFiles",
                format!("data sets `{first}` and `{}` resolve to the same output `{name}`; include {{index}} in `naming` to use distinct filenames", set.name),
            ));
        }
        names.push(name);
    }
    let prefix = format!("{format}: ");
    let mut report = DataSetsExportReport::default();
    for (n, (set, name)) in sets.iter().zip(&names).enumerate().skip(start) {
        let mut doc = (*original).clone();
        match apply_to_doc(&mut doc, &vars, set) {
            Ok(()) => {}
            // Only a replacement file that does not exist: one that can't be read or decoded is
            // still an error in every mode.
            Err(EngineError::Other(m)) if missing != MissingImage::Error && m.starts_with(DATA_SET_FILE_MISSING) => {
                if missing == MissingImage::Skip {
                    report.skipped.push(set.name.clone());
                    continue;
                }
                report.stopped = Some(StoppedDataSet { name: set.name.clone(), index: n, remaining: sets.len() - n - 1, error: m });
                break;
            }
            Err(e) => return Err(e),
        }
        // The shared encoder: linked-file resolution against the document, the encoder's
        // warnings and the allocation checkpoint apply as in Save As. `encode` names its format
        // (`psd: …`); the data set's name replaces it. Other errors (memory) keep their kind.
        let (bytes, warnings) = crate::file_cmds::encode(&doc, &format, save).map_err(|e| match e {
            EngineError::Other(m) => EngineError::Other(format!("export `{}`: {}", set.name, m.strip_prefix(prefix.as_str()).unwrap_or(&m))),
            other => other,
        })?;
        write(name, &bytes)?;
        report.files.push(name.clone());
        report.warnings.extend(warnings.into_iter().map(|w| format!("{}: {w}", set.name)));
    }
    Ok(report)
}

/// What two planned outputs must differ by: the path compared case-insensitively, with the trailing dots and spaces of
/// each folder segment dropped as Windows does, so `A./out.png` and `A/out.png` are the same file (CodeRabbit on #16239).
fn collision_key(name: &str) -> String {
    name.split(['/', '\\']).map(|segment| segment.trim_end_matches(['.', ' '])).collect::<Vec<_>>().join("/").to_lowercase()
}

/// `template` with each token replaced by its value in one pass: what a value contains is appended as it is, so a data
/// set named `{number}` stays literal.
fn expand_tokens(template: &str, tokens: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    'next: while let Some(c) = rest.chars().next() {
        for (token, value) in tokens {
            if let Some(after) = rest.strip_prefix(token) {
                out.push_str(value);
                rest = after;
                continue 'next;
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

fn list(s: &mut Session) -> Result<Value> {
    let v = &s.active().ok_or(EngineError::NoDocument)?.doc.variables;
    Ok(json!({
        "defs": v.defs.iter().map(|d| {
            merged(json!({"name": d.name, "layer": d.layer.0}), kind_json(&d.kind))
        }).collect::<Vec<_>>(),
        "dataSets": v.data_sets.iter().map(|ds| json!({
            "name": ds.name,
            "values": ds.values.iter().map(|dv| {
                merged(json!({"variable": dv.variable}), value_json(&dv.value))
            }).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "active": v.active,
    }))
}

macro_rules! spec {
    ($id:expr, $label:expr, $menu:expr, $params:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: $menu, shortcut: None, params: $params, enabled: has_doc, journal: true, run: $run }
    };
    ($id:expr, $label:expr, $menu:expr, $params:expr, $enabled:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: $menu, shortcut: None, params: $params, enabled: $enabled, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "image.variables.define",
            "Define…",
            &["Image", "Variables"],
            "{defs:[{name, layer:id, type:visibility|textReplacement|pixelReplacement, method?:fit|fill|asIs|conform, align?, clip?}]} → {defs,dataSets,active}",
            |s, p| define(s, p)
        ),
        spec!(
            "image.variables.dataSets",
            "Data Sets…",
            &["Image", "Variables"],
            "{dataSets:[{name, values:[{variable, kind:visibility|text|pixels, value}]}], append?} → {defs,dataSets,active}",
            |s, p| data_sets(s, p)
        ),
        spec!(
            "image.applyDataSet",
            "Apply Data Set…",
            &["Image"],
            "{name|index} → {applied, index}: sets layer visibility/text/pixels from the data set (one history step)",
            has_data_sets,
            |s, p| apply_data_set(s, p)
        ),
        spec!(
            "file.import.variableDataSets",
            "Variable Data Sets…",
            &["File", "Import"],
            "{path, delimiter?} → {imported}: CSV header = variable names, each row a data set (first column may be the data-set name)",
            has_variables,
            |s, p| import_data_sets(s, p)
        ),
        spec!(
            "file.export.dataSetsAsFiles",
            "Data Sets as Files…",
            &["File", "Export"],
            "{dir, format?:psd|png|jpg|tif|webp|psb|… (a bare format name), extension?:\".psd\"|\".PSD\" (PSD only), dataSets?[names], missingImage?:error|skip|stop, start?:n, naming?:\"{name}|{index}|{number}|{paddedNumber}|{document}\"} → {files,count,warnings,skipped?,stopped?:{name,index,remaining,error}}: apply each data set and write it as a layered PSD (default) or in another `format`, as Save As writes that format; colliding filenames are rejected before writing (include {index} to disambiguate). Missing replacements error by default, or can be skipped or stop the batch; start resumes from its 0-based index without renumbering files",
            has_data_sets,
            |s, p| export_as_files(s, p)
        ),
        CommandSpec {
            id: "variables.list",
            label: "List Variables",
            menu: &[],
            shortcut: None,
            journal: false,
            params: "{} → {defs,dataSets,active}",
            enabled: has_doc,
            run: |s, _| list(s),
        },
    ]
}

#[cfg(test)]
mod export_file_name_chars_tests;
#[cfg(test)]
mod import_history_tests;
#[cfg(test)]
mod import_visibility_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod import_enabled_tests;

#[cfg(test)]
mod locked_text_layer_tests;

#[cfg(test)]
mod missing_file_tests;

#[cfg(test)]
mod apply_history_name_tests;
