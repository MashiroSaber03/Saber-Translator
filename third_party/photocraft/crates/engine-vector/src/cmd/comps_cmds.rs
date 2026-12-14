//! Window › Layer Comps: capture, apply and manage layer comps (`layerComp.*`), plus
//! File › Export › Layer Comps to Files.
//!
//! A comp records every layer's visibility, position and appearance; its three options choose
//! which of them applying restores (see [`photocraft_doc::comps`]). Comps live in the document,
//! so every change here is one undoable history step. Commands that act on "the" comp take
//! `"comp": id | name` and default to the comp applied (or created) last.

use photocraft_doc::comps::{capture_states, layer_position, next_comp_id};
use photocraft_doc::{CompAppearance, CompLayerState, Document, LayerComp, LayerId};
use photocraft_engine_core::artboard_cmds;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::file_cmds::{SaveOpts, join, native_doc, sanitize, save_doc, stem, str_param};
use crate::{EngineError, Result, Session};

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

fn has_comps(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.layer_comps.is_empty() { Err("the document has no layer comps".into()) } else { Ok(()) }
}

fn has_last_state(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.last_document_state.is_some() { Ok(()) } else { Err("no comp has been applied over the document state".into()) }
}

fn export_comps(s: &Session) -> std::result::Result<(), String> {
    native_doc(s)?;
    has_comps(s)
}

/// The comp a command acts on: `"comp"` as an id or a name, else the last applied comp.
fn comp_param(doc: &Document, p: &Value, cmd: &str) -> Result<u32> {
    match p.get("comp") {
        Some(v @ Value::Number(_)) => {
            let id = crate::commands::u32_id(cmd, "comp", v)?;
            doc.comp(id).map(|c| c.id).ok_or_else(|| bad(cmd, format!("no layer comp with id {id}")))
        }
        Some(Value::String(name)) => {
            doc.layer_comps.iter().find(|c| c.name == *name).map(|c| c.id).ok_or_else(|| bad(cmd, format!("no layer comp named \"{name}\"")))
        }
        Some(_) => Err(bad(cmd, "\"comp\" must be a comp id or name")),
        None => doc
            .last_applied_comp
            .filter(|id| doc.comp(*id).is_some())
            .or_else(|| doc.layer_comps.first().map(|c| c.id))
            .ok_or_else(|| bad(cmd, "the document has no layer comps")),
    }
}

fn index_of(doc: &Document, id: u32) -> usize {
    doc.layer_comps.iter().position(|c| c.id == id).unwrap_or(0)
}

fn flag(p: &Value, key: &str, default: bool) -> bool {
    p.get(key).and_then(Value::as_bool).unwrap_or(default)
}

/// Restores `comp`'s recorded state (only what its options select; `all` forces everything).
/// Layers deleted since the capture are skipped. Position-locked layers still move, as in
/// Photoshop, because the comp is not a user drag.
pub fn apply_comp(doc: &mut Document, comp: &LayerComp, all: bool) {
    let (vis, pos, app) = if all { (true, true, true) } else { (comp.apply_visibility, comp.apply_position, comp.apply_appearance) };
    // Walk order (parents before children): a moved artboard carries its children, which are
    // then placed absolutely, so the result does not depend on how far the parent moved.
    let order: Vec<LayerId> = doc.walk().into_iter().map(|(_, _, l)| l.id).collect();
    for id in order {
        let Some(st) = comp.state(id) else { continue };
        if pos
            && let Some((x, y)) = st.position
            && let Some((cx, cy)) = doc.layer(id).and_then(layer_position)
            && (x, y) != (cx, cy)
            // Recorded positions can come from files; a move that does not fit an `i32` is
            // skipped rather than wrapped onto some other position (#1017).
            && let (Some(dx), Some(dy)) = (x.checked_sub(cx), y.checked_sub(cy))
        {
            let snapshot = doc.clone();
            if let Some(l) = doc.layer_mut(id) {
                crate::commands::translate_layer(&snapshot, l, dx, dy);
                crate::vector_cmds::translate_vectors(&snapshot, l, f64::from(dx), f64::from(dy));
            }
        }
        let Some(l) = doc.layer_mut(id) else { continue };
        if vis && let Some(v) = st.visible {
            l.visible = v;
        }
        if app && let Some(a) = &st.appearance {
            l.blend = a.blend;
            l.opacity = a.opacity;
            l.fill_opacity = a.fill_opacity;
            l.effects = a.effects.clone();
        }
    }
}

fn new_comp(s: &mut Session, p: &Value) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let name = p.get("name").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| {
        let names: Vec<&str> = d.doc.layer_comps.iter().map(|c| c.name.as_str()).collect();
        // `names.len() + 1` candidates always include a free one.
        (1..=names.len() + 1).map(|n| format!("Layer Comp {n}")).find(|n| !names.contains(&n.as_str())).unwrap_or_else(|| "Layer Comp".into())
    });
    let comment = p.get("comment").and_then(Value::as_str).unwrap_or_default().to_string();
    let (v, pos, a) = (flag(p, "visibility", true), flag(p, "position", true), flag(p, "appearance", true));
    let id = s.edit("New Layer Comp", |doc, _| {
        let id = next_comp_id(doc);
        let comp = LayerComp { id, name, comment, apply_visibility: v, apply_position: pos, apply_appearance: a, states: capture_states(doc) };
        doc.layer_comps.push(comp);
        doc.last_applied_comp = Some(id);
        Ok(id)
    })?;
    Ok(json!({"comp": id}))
}

/// Refresh the requested comp property without capturing the properties it will retain.
fn update_comp(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layerComp.update";
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let what = p.get("what").and_then(Value::as_str).unwrap_or("all");
    if !matches!(what, "all" | "visibility" | "position" | "appearance") {
        return Err(bad(cmd, format!("unknown \"what\" `{what}` (all|visibility|position|appearance)")));
    }
    let every = p.get("comp").and_then(Value::as_str) == Some("*");
    let ids: Vec<u32> = if every { d.doc.layer_comps.iter().map(|c| c.id).collect() } else { vec![comp_param(&d.doc, p, cmd)?] };
    let label = match what {
        "visibility" => "Update Layer Comp Visibility",
        "position" => "Update Layer Comp Position",
        "appearance" => "Update Layer Comp Appearance",
        _ => "Update Layer Comp",
    };
    s.edit(label, |doc, _| {
        let now = if what == "all" {
            capture_states(doc)
        } else {
            doc.walk()
                .into_iter()
                .map(|(_, _, l)| CompLayerState {
                    layer: l.id,
                    visible: (what == "visibility").then_some(l.visible),
                    position: if what == "position" { layer_position(l) } else { None },
                    appearance: (what == "appearance").then(|| CompAppearance {
                        blend: l.blend,
                        opacity: l.opacity,
                        fill_opacity: l.fill_opacity,
                        effects: l.effects.clone(),
                    }),
                })
                .collect()
        };
        for id in &ids {
            let Some(c) = doc.layer_comps.iter_mut().find(|c| c.id == *id) else { continue };
            if what == "all" {
                c.states = now.clone();
                continue;
            }
            // One property: refresh it on every live layer, keep the others as recorded.
            let mut states: Vec<CompLayerState> = Vec::with_capacity(now.len());
            for n in &now {
                let mut st = c.state(n.layer).cloned().unwrap_or(CompLayerState { layer: n.layer, visible: None, position: None, appearance: None });
                match what {
                    "visibility" => st.visible = n.visible,
                    "position" => st.position = n.position,
                    _ => st.appearance = n.appearance.clone(),
                }
                states.push(st);
            }
            c.states = states;
        }
        Ok(())
    })?;
    Ok(json!({"updated": ids}))
}

/// Whether the live layout still matches the properties the last applied comp restores.
/// Compare only on comp application: ordinary edits must not scan pixel bounds each frame.
fn matches_last_comp(doc: &Document, now: &[CompLayerState]) -> bool {
    let Some(comp) = doc.last_applied_comp.and_then(|id| doc.comp(id)) else { return false };
    let saved: std::collections::HashMap<_, _> = comp.states.iter().map(|st| (st.layer, st)).collect();
    now.len() == saved.len()
        && now.iter().all(|live| {
            saved.get(&live.layer).is_some_and(|saved| {
                (!comp.apply_visibility || saved.visible.is_none() || saved.visible == live.visible)
                    && (!comp.apply_position || saved.position.is_none() || saved.position == live.position)
                    && (!comp.apply_appearance || saved.appearance.is_none() || saved.appearance == live.appearance)
            })
        })
}

fn apply(s: &mut Session, id: u32, label: &str) -> Result<Value> {
    s.edit(label, |doc, _| {
        let comp = doc.comp(id).cloned().ok_or_else(|| EngineError::Other(format!("no layer comp with id {id}")))?;
        // Ordinary edits can leave last_applied_comp pointing at an outdated layout (#919).
        // Preserve the edited layout, but keep the original backup while cycling unedited comps.
        let states = capture_states(doc);
        if !matches_last_comp(doc, &states) {
            doc.last_document_state = Some(LayerComp {
                id: 0,
                name: "Last Document State".into(),
                comment: String::new(),
                apply_visibility: true,
                apply_position: true,
                apply_appearance: true,
                states,
            });
        }
        apply_comp(doc, &comp, false);
        doc.last_applied_comp = Some(id);
        Ok(())
    })?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let missing = d.doc.comp(id).map(|c| c.missing_layers(&d.doc).len()).unwrap_or(0);
    Ok(json!({"comp": id, "missingLayers": missing}))
}

/// Resolve recorded comp forms without confusing panel indexes with persisted ids.
fn recorded_comp(doc: &Document, selector: &Value) -> Result<Option<u32>> {
    const CMD: &str = "layerComp.apply";
    let fields = selector.as_object().filter(|fields| fields.len() == 1).ok_or_else(|| bad(CMD, "comp reference needs one index, id or ordinal"))?;
    if let Some(index) = fields.get("index") {
        if let Some(index) = index.as_u64() {
            let index = u32::try_from(index).map_err(|_| bad(CMD, "comp index must be a 32-bit integer"))?;
            return Ok(index.checked_sub(1).and_then(|index| usize::try_from(index).ok()).and_then(|index| doc.layer_comps.get(index)).map(|comp| comp.id));
        }
        if index.as_i64().is_some_and(|index| index < 0 && i32::try_from(index).is_ok()) {
            return Ok(None);
        }
        return Err(bad(CMD, "comp index must be a 32-bit integer"));
    }
    if let Some(id) = fields.get("id") {
        let id = crate::commands::u32_id(CMD, "comp id", id)?;
        return doc.comp(id).map(|comp| Some(comp.id)).ok_or_else(|| bad(CMD, format!("no layer comp with id {id}")));
    }
    let ordinal = fields.get("ordinal").and_then(Value::as_str).ok_or_else(|| bad(CMD, "comp reference needs an index, id or ordinal"))?;
    match ordinal {
        "Trgt" | "Nxt" | "Prvs" => Ok(doc.last_applied_comp.filter(|id| doc.comp(*id).is_some()).or_else(|| doc.layer_comps.first().map(|comp| comp.id))),
        "Frst" | "Lst" | "Al" => Ok(doc.layer_comps.first().map(|comp| comp.id)),
        _ => Err(bad(CMD, format!("unsupported comp ordinal {ordinal}"))),
    }
}

/// Apply the selected comp; a 32-bit index outside the comp list is a no-op.
fn apply_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    if let Some(selector @ Value::Object(_)) = p.get("comp") {
        let Some(id) = recorded_comp(&d.doc, selector)? else { return Ok(json!({"comp": null, "unchanged": true})) };
        return apply(s, id, "Apply Layer Comp");
    }
    let id = comp_param(&d.doc, p, "layerComp.apply")?;
    apply(s, id, "Apply Layer Comp")
}

/// How an action records Apply Layer Comp: by the comp's name, as Photoshop does. Comp ids are
/// local to a document, so a recorded id would apply whichever comp of another document has it
/// (#7181); by name the step finds that document's comp of the name, or stops with an error.
/// The comp is the one just applied, so `{}` and `null` (the last applied) record its name too.
pub(crate) fn recorded_apply(s: &Session, mut p: Value) -> Value {
    if p.get("comp").is_some_and(Value::is_object) {
        return p;
    }
    let Some(d) = s.active() else { return p };
    let Some(comp) = d.doc.last_applied_comp.and_then(|id| d.doc.comp(id)) else { return p };
    // `null` params run as `{}` (the last applied comp), so they are recorded by name too.
    if p.is_null() {
        p = json!({});
    }
    if let Value::Object(m) = &mut p {
        m.insert("comp".into(), json!(comp.name));
    }
    p
}

fn step(s: &mut Session, delta: i64) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let n = d.doc.layer_comps.len() as i64;
    let cur = d.doc.last_applied_comp.and_then(|id| d.doc.layer_comps.iter().position(|c| c.id == id));
    let next = match cur {
        Some(i) => (i as i64 + delta).rem_euclid(n),
        None if delta > 0 => 0,
        None => n - 1,
    };
    let id = d.doc.layer_comps[next as usize].id;
    apply(s, id, "Apply Layer Comp")
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let id = comp_param(&d.doc, p, "layerComp.delete")?;
    s.edit("Delete Layer Comp", |doc, _| {
        doc.layer_comps.retain(|c| c.id != id);
        if doc.last_applied_comp == Some(id) {
            doc.last_applied_comp = None;
        }
        Ok(())
    })?;
    Ok(json!({"deleted": id}))
}

fn reorder(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "layerComp.reorder";
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let id = comp_param(doc, p, CMD)?;
    let index = p
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|i| *i < doc.layer_comps.len())
        .ok_or_else(|| bad(CMD, "index must name a position in the comp list"))?;
    let from = index_of(doc, id);
    if from != index {
        s.edit("Reorder Layer Comp", |doc, _| {
            let comp = doc.layer_comps.remove(from);
            doc.layer_comps.insert(index, comp);
            Ok(())
        })?;
    }
    Ok(json!({"comp": id, "index": index}))
}

fn duplicate(s: &mut Session, p: &Value) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let id = comp_param(&d.doc, p, "layerComp.duplicate")?;
    let new = s.edit("Duplicate Layer Comp", |doc, _| {
        let i = index_of(doc, id);
        let mut c = doc.layer_comps[i].clone();
        c.id = next_comp_id(doc);
        c.name = format!("{} copy", c.name);
        let nid = c.id;
        doc.layer_comps.insert(i + 1, c);
        Ok(nid)
    })?;
    Ok(json!({"comp": new}))
}

fn rename(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layerComp.rename";
    let name = str_param(p, "name", cmd)?.to_string();
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let id = comp_param(&d.doc, p, cmd)?;
    s.edit("Rename Layer Comp", |doc, _| {
        let i = index_of(doc, id);
        doc.layer_comps[i].name = name;
        Ok(())
    })?;
    Ok(json!({"comp": id}))
}

fn set_comment(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layerComp.setComment";
    let comment = p.get("comment").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing \"comment\""))?.to_string();
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let id = comp_param(&d.doc, p, cmd)?;
    s.edit("Layer Comp Options", |doc, _| {
        let i = index_of(doc, id);
        doc.layer_comps[i].comment = comment;
        Ok(())
    })?;
    Ok(json!({"comp": id}))
}

fn set_options(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layerComp.setOptions";
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let id = comp_param(&d.doc, p, cmd)?;
    let get = |k: &str| p.get(k).and_then(Value::as_bool);
    let (v, pos, a, name) = (get("visibility"), get("position"), get("appearance"), p.get("name").and_then(Value::as_str).map(str::to_string));
    if v.is_none() && pos.is_none() && a.is_none() && name.is_none() && p.get("comment").is_none() {
        return Err(bad(cmd, "give \"visibility\", \"position\", \"appearance\", \"name\" or \"comment\""));
    }
    let comment = p.get("comment").and_then(Value::as_str).map(str::to_string);
    s.edit("Layer Comp Options", |doc, _| {
        let i = index_of(doc, id);
        let c = &mut doc.layer_comps[i];
        if let Some(v) = v {
            c.apply_visibility = v;
        }
        if let Some(v) = pos {
            c.apply_position = v;
        }
        if let Some(v) = a {
            c.apply_appearance = v;
        }
        if let Some(n) = name {
            c.name = n;
        }
        if let Some(n) = comment {
            c.comment = n;
        }
        Ok(())
    })?;
    Ok(json!({"comp": id}))
}

fn restore_last(s: &mut Session) -> Result<Value> {
    s.edit("Restore Last Document State", |doc, _| {
        let last = doc.last_document_state.clone().ok_or_else(|| EngineError::Other("no Last Document State".into()))?;
        apply_comp(doc, &last, true);
        doc.last_applied_comp = None;
        Ok(())
    })?;
    Ok(Value::Null)
}

/// Comps that refer to deleted layers (Photoshop's warning triangle). `"clear": true` drops
/// those stale states as one history step: from `"comp"` only when given (Clear Layer Comp
/// Warning), else from every comp (Clear All Layer Comp Warnings). `"comp"` also limits the
/// report to that comp; an unknown comp is an error and changes nothing.
fn update_warnings(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layerComp.updateWarnings";
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let only = match p.get("comp") {
        None | Some(Value::Null) => None,
        Some(_) => Some(comp_param(&d.doc, p, cmd)?),
    };
    let warnings: Vec<Value> = d
        .doc
        .layer_comps
        .iter()
        .filter(|c| only.is_none_or(|id| c.id == id))
        .filter_map(|c| {
            let missing = c.missing_layers(&d.doc);
            (!missing.is_empty()).then(|| json!({"comp": c.id, "name": c.name, "missingLayers": missing.iter().map(|l| l.0).collect::<Vec<_>>()}))
        })
        .collect();
    let n = warnings.len();
    if flag(p, "clear", false) && n > 0 {
        let label = if only.is_some() { "Clear Layer Comp Warning" } else { "Clear All Layer Comp Warnings" };
        s.edit(label, |doc, _| {
            let live: std::collections::HashSet<LayerId> = doc.walk().into_iter().map(|(_, _, l)| l.id).collect();
            for c in doc.layer_comps.iter_mut().filter(|c| only.is_none_or(|id| c.id == id)) {
                c.states.retain(|st| live.contains(&st.layer));
            }
            Ok(())
        })?;
    }
    Ok(json!({"warnings": warnings, "count": n}))
}

fn list(s: &mut Session) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let comps: Vec<Value> = d
        .doc
        .layer_comps
        .iter()
        .map(|c| {
            json!({
                "id": c.id, "name": c.name, "comment": c.comment,
                "visibility": c.apply_visibility, "position": c.apply_position, "appearance": c.apply_appearance,
                "layers": c.states.len(), "missingLayers": c.missing_layers(&d.doc).len(),
            })
        })
        .collect();
    Ok(json!({"comps": comps, "lastApplied": d.doc.last_applied_comp, "hasLastDocumentState": d.doc.last_document_state.is_some()}))
}

/// File › Export › Layer Comps to Files: one file per comp, named
/// `<prefix>_<index>_<comp name>[_<comp comment>].<ext>`, as the reference application names them (#13940). The
/// comment is added only when it is not blank. Spaces in the comp name and comment become `-` for PNG and stay for the
/// other formats; both go through [`sanitize`]. TIFF is written as `.tif` and JPEG as `.jpg`.
fn comps_to_files(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "file.export.layerCompsToFiles";
    let dir = destination(p)?;
    let format = p.get("format").and_then(Value::as_str).unwrap_or("png").trim_start_matches('.').to_ascii_lowercase();
    // The dialog's File Type list (#13947): `png8` and `png24` are PNG files written as indexed or truecolour.
    let (ext, png_kind) = match format.as_str() {
        "tiff" => ("tif", PngKind::Plain),
        "jpeg" => ("jpg", PngKind::Plain),
        "targa" => ("tga", PngKind::Plain),
        "png8" | "png-8" => ("png", PngKind::Indexed),
        "png24" | "png-24" => ("png", PngKind::Truecolour),
        other if !other.is_empty() && other.bytes().all(|b| b.is_ascii_alphanumeric()) => (other, PngKind::Plain),
        other => return Err(bad(cmd, format!("unknown file type `{other}`"))),
    };
    // PNG file names use dashes for spaces (measured); the other formats keep them.
    let part = |text: &str| if ext == "png" { sanitize(text).replace(' ', "-") } else { sanitize(text) };
    let mut save = SaveOpts::from_params(s, p, cmd)?;
    // A TIFF keeps the layers and layer comps, as the PSD does, unless the caller passes `"tiffLayers": false` (#13948).
    if p.get("tiffLayers").is_none() {
        save.tiff_layers = true;
    }
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let prefix = p.get("prefix").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| stem(&d.doc.name));
    let doc = d.doc.clone();
    let chosen: Vec<u32> = match p.get("comps") {
        Some(Value::Array(a)) => a.iter().map(|v| crate::commands::u32_id(cmd, "comps", v)).collect::<Result<Vec<_>>>()?,
        _ if flag(p, "selectedOnly", false) => vec![comp_param(&doc, &json!({}), cmd)?],
        _ => doc.layer_comps.iter().map(|c| c.id).collect(),
    };
    let matching: Vec<(usize, &LayerComp)> = doc.layer_comps.iter().enumerate().filter(|(_, c)| chosen.contains(&c.id)).collect();
    if matching.is_empty() {
        return Err(bad(cmd, "no matching layer comps"));
    }
    // Index off: two comps can end up with one name, and the second file would replace the first, so the run is refused
    // before anything is written.
    let with_index = flag(p, "index", true);
    let names: Vec<String> = matching
        .iter()
        .map(|(i, c)| {
            let comment = if c.comment.trim().is_empty() { String::new() } else { part(&c.comment) };
            comp_file_name(&sanitize(&prefix), with_index.then_some(*i), &part(&c.name), &comment, ext)
        })
        .collect();
    if !with_index {
        let mut seen = std::collections::HashSet::new();
        if let Some(name) = names.iter().find(|name| !seen.insert(name.to_lowercase())) {
            return Err(bad(cmd, format!("more than one layer comp would be written to `{name}`: turn the index on, or rename a comp")));
        }
    }
    let mut files = Vec::new();
    for ((_, c), name) in matching.iter().copied().zip(&names) {
        let mut one = (*doc).clone();
        apply_comp(&mut one, c, false);
        one.last_applied_comp = Some(c.id);
        let path = join(&dir, name);
        match png_kind {
            PngKind::Plain => {
                save_doc(&one, &path, save)?;
            }
            PngKind::Indexed => artboard_cmds::write_png8(&one, &path, cmd)?,
            PngKind::Truecolour => artboard_cmds::write_png24(&one, &path, save)?,
        }
        files.push(path);
    }
    // Like the reference application, leave the document on the last exported comp, one "Apply Layer Comp" state each.
    // A run that fails while writing returns before this point and leaves the document and its history as they were.
    let ids: Vec<u32> = matching.iter().map(|(_, c)| c.id).collect();
    for id in ids {
        apply(s, id, "Apply Layer Comp")?;
    }
    Ok(json!({"files": files}))
}

/// The folder Layer Comps to Files writes to (#13953): `dir` (or `output`), which must be given and exist. The folder is
/// not created, and the checks come before anything is written.
fn destination(p: &Value) -> Result<String> {
    let nonblank = |key| p.get(key).and_then(Value::as_str).filter(|path| !path.trim().is_empty());
    let dir = nonblank("dir").or_else(|| nonblank("output")).ok_or_else(|| EngineError::Other("Please specify destination.".into()))?;
    #[cfg(not(target_arch = "wasm32"))]
    if matches!(std::path::Path::new(dir).try_exists(), Ok(false)) {
        return Err(EngineError::Other(format!("Destination does not exist: {dir}")));
    }
    Ok(dir.to_string())
}

/// How a PNG file of Layer Comps to Files is written.
#[derive(Clone, Copy)]
enum PngKind {
    /// Not a PNG-8 or PNG-24 type: the format's own encoder.
    Plain,
    /// PNG-8: an indexed (palette) PNG, transparent areas kept as alpha 0.
    Indexed,
    /// PNG-24: a truecolour PNG.
    Truecolour,
}

/// The longest file name most file systems take: 255 bytes (and a name of at most 255 UTF-8 bytes
/// is at most 255 UTF-16 units, Windows' limit).
const MAX_FILE_NAME_BYTES: usize = 255;

/// `<prefix>_<index>_<name>[_<comment>].<ext>`, at most [`MAX_FILE_NAME_BYTES`] long. A name that
/// doesn't fit loses the end of its comment first (the whole comment, with its `_`, when none of it
/// fits), then of the comp name, then of the prefix, and a part that is cut leaves out the parts
/// after it; the index and extension always stay. Each cut falls between characters.
/// Without an `index` (the dialog's index checkbox off, #13941) the name is `<prefix>_<name>[_<comment>].<ext>`.
fn comp_file_name(prefix: &str, index: Option<usize>, name: &str, comment: &str, ext: &str) -> String {
    let index = index.map_or_else(|| "_".to_owned(), |index| format!("_{index:04}_"));
    let room = MAX_FILE_NAME_BYTES.saturating_sub(index.len() + 1 + ext.len());
    // Once a part is cut, the parts after it are left out, even where a few bytes are still free.
    let kept_prefix = clip_bytes(prefix, room);
    let room = if kept_prefix.len() < prefix.len() { 0 } else { room - kept_prefix.len() };
    let kept_name = clip_bytes(name, room);
    let room = if kept_name.len() < name.len() { 0 } else { room - kept_name.len() };
    let (prefix, name, comment) = (kept_prefix, kept_name, clip_bytes(comment, room.saturating_sub(1)));
    let comment = if comment.is_empty() { String::new() } else { format!("_{comment}") };
    format!("{prefix}{index}{name}{comment}.{ext}")
}

/// `text` when it fits in `max` bytes, else its longest start that does without splitting a
/// character, with any spaces the cut leaves at its end trimmed.
fn clip_bytes(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let end = text.char_indices().map(|(i, c)| i + c.len_utf8()).take_while(|&end| end <= max).last().unwrap_or(0);
    text.get(..end).unwrap_or_default().trim_end()
}

pub fn specs() -> Vec<CommandSpec> {
    macro_rules! spec {
        ($id:expr, $label:expr, $menu:expr, $params:expr, $enabled:expr, $run:expr) => {
            CommandSpec { id: $id, label: $label, menu: $menu, shortcut: None, params: $params, enabled: $enabled, journal: true, run: $run }
        };
    }
    vec![
        spec!(
            "layerComp.new",
            "New Layer Comp…",
            &[],
            r##"{"name":str="Layer Comp N","comment":str="","visibility":bool=true,"position":bool=true,"appearance":bool=true} → {comp}"##,
            has_doc,
            new_comp
        ),
        spec!(
            "layerComp.update",
            "Update Layer Comp",
            &[],
            r##"{"comp":id|name|"*"? (default: last applied; "*" = all),"what":"all|visibility|position|appearance"="all"}"##,
            has_comps,
            update_comp
        ),
        spec!(
            "layerComp.apply",
            "Apply Layer Comp",
            &[],
            r##"{"comp":id|name|{"index":int}|{"id":uint}|{"ordinal":"Trgt|Nxt|Prvs|Frst|Lst|Al"}? (default: last applied; typed index is one-based panel order, invalid indexes do nothing)} → {comp, missingLayers}"##,
            has_comps,
            apply_cmd
        ),
        spec!("layerComp.previous", "Apply Previous Layer Comp", &[], "{}", has_comps, |s, _| step(s, -1)),
        spec!("layerComp.next", "Apply Next Layer Comp", &[], "{}", has_comps, |s, _| step(s, 1)),
        spec!("layerComp.delete", "Delete Layer Comp", &[], r##"{"comp":id|name?}"##, has_comps, delete),
        spec!("layerComp.reorder", "Reorder Layer Comp", &[], r##"{"comp":id|name?,"index":integer (zero-based final position)}"##, has_comps, reorder),
        spec!("layerComp.duplicate", "Duplicate Layer Comp", &[], r##"{"comp":id|name?} → {comp}"##, has_comps, duplicate),
        spec!("layerComp.rename", "Rename Layer Comp", &[], r##"{"comp":id|name?,"name":str}"##, has_comps, rename),
        spec!("layerComp.setComment", "Layer Comp Comment", &[], r##"{"comp":id|name?,"comment":str}"##, has_comps, set_comment),
        spec!(
            "layerComp.setOptions",
            "Layer Comp Options…",
            &[],
            r##"{"comp":id|name?,"visibility":bool?,"position":bool?,"appearance":bool?,"name":str?,"comment":str?}"##,
            has_comps,
            set_options
        ),
        spec!("layerComp.restoreLastDocumentState", "Restore Last Document State", &[], "{}", has_last_state, |s, _| restore_last(s)),
        spec!(
            "layerComp.updateWarnings",
            "Layer Comp Warnings",
            &[],
            r##"{"comp":id|name? (default: every comp; limits the report and the clear to that comp),"clear":bool=false (drop states of deleted layers)} → {warnings:[{comp,name,missingLayers}],count}"##,
            has_doc,
            update_warnings
        ),
        CommandSpec {
            journal: false,
            ..spec!(
                "layerComp.list",
                "List Layer Comps",
                &[],
                "{} → {comps:[{id,name,comment,visibility,position,appearance,layers,missingLayers}],lastApplied,hasLastDocumentState}",
                has_doc,
                |s, _| list(s)
            )
        },
        spec!(
            "file.export.layerCompsToFiles",
            "Layer Comps to Files…",
            &["File", "Export"],
            r##"{"dir":folder (must be given and exist, or the run fails and writes nothing; no folder is created),"format":"bmp|jpg|pdf|psd|tga|tiff|png8|png24"="png" (the dialog's File Type list: PDF one file per comp, png8 an indexed PNG that keeps transparency, png24 a truecolour PNG; targa, jpeg, png-8 and png-24 are accepted too, as are other extensions the encoder writes; an unknown type is an error and writes nothing; the dialog starts at psd, scripts at png),"prefix":str=document name,"index":bool=true (the running number after the prefix; off, \"<prefix>_<comp name>…\" names, and two comps with one resulting name are an error that writes nothing),"selectedOnly":bool=false (without comps, only the last applied comp; the dialog sends the comp selected in the Layer Comps panel as comps),"comps":[id]? (these comps, whatever selectedOnly says),"quality":0..12?,"tiffLayers":bool=true (TIFF: keep the layers and layer comps, with the first page the comp's flattened image; false writes a flat TIFF)} → {files} (one "<prefix>_<index>_<comp name>[_<comment>].<ext>" per comp, the index 4 digits from 0000 in panel order and the comment only when not blank: spaces in the name and comment become "-" in PNG and stay in other formats, characters a file name can't hold become "_", and TIFF and JPEG are written as .tif and .jpg; a name past 255 bytes is cut from the end of the comment first, then of the comp name, then of the prefix, keeping the index and extension)"##,
            export_comps,
            comps_to_files
        ),
    ]
}

#[cfg(test)]
#[path = "comps_cmds/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "comps_cmds/layer_comps_to_files_history_tests.rs"]
mod layer_comps_to_files_history_tests;

#[cfg(test)]
#[path = "comps_cmds/layer_comps_to_files_names_tests.rs"]
mod layer_comps_to_files_names_tests;

#[cfg(test)]
#[path = "comps_cmds/layer_comps_to_files_tiff_tests.rs"]
mod layer_comps_to_files_tiff_tests;

#[cfg(test)]
#[path = "comps_cmds/layer_comps_to_files_types_tests.rs"]
mod layer_comps_to_files_types_tests;

#[cfg(test)]
#[path = "comps_cmds/layer_comps_to_files_destination_tests.rs"]
mod layer_comps_to_files_destination_tests;

#[cfg(test)]
#[path = "comps_cmds/layer_comps_to_files_index_tests.rs"]
mod layer_comps_to_files_index_tests;
