//! The Layers panel row menu's Copy Shape Attributes and Paste Shape Attributes (#18487), as
//! measured in the reference application:
//! - Copy takes one shape layer's fill and its whole stroke (on or off, width, alignment, caps,
//!   joins, dashes, colour, opacity); a layer without a stroke copies "no stroke". It adds no
//!   history step and is offered only while one layer is selected.
//! - Paste puts them on every selected shape layer in one history step, named as the reference
//!   names it. Each target keeps its path, live shape, Align Edges and layer opacity; pasting "no
//!   stroke" removes the target's stroke.
//!
//! A selection with other layers than shape layers in it was not measured: Paste is off there.

use photocraft_doc::{Fill, LayerContent, LayerId, Pattern};
use photocraft_engine_core::CopiedShapeAttributes;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::vector_cmds::{layer_id, refresh_shape, shape_attributes_paste_refusal, shape_look_locked};
use crate::{EngineError, Result, Session};

pub const COPY: &str = "layer.copyShapeAttributes";
pub const PASTE: &str = "layer.pasteShapeAttributes";

/// The history step a paste makes, the reference application's name for it.
const PASTE_STEP: &str = "Set Shape Layer Fill";

fn is_shape(s: &Session, id: LayerId) -> bool {
    s.active().and_then(|d| d.doc.layer(id)).is_some_and(|l| matches!(l.content, LayerContent::Shape(_)))
}

fn copy_enabled(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.selected_layers().len() > 1 {
        return Err("more than one layer is selected".into());
    }
    let id = d.active_layer.ok_or("no active layer")?;
    if is_shape(s, id) { Ok(()) } else { Err("the active layer is not a shape layer".into()) }
}

/// The layers a paste changes: `layer`, or every selected layer.
fn paste_targets(s: &Session, p: &Value) -> Result<Vec<LayerId>> {
    if p.get("layer").is_some_and(|v| !v.is_null()) {
        return Ok(vec![layer_id(s, p)?]);
    }
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let ids = d.selected_layers().to_vec();
    if ids.is_empty() { Err(EngineError::Other("no layer selected".into())) } else { Ok(ids) }
}

fn paste_enabled(s: &Session) -> std::result::Result<(), String> {
    let ids = paste_targets(s, &json!({})).map_err(|e| e.to_string())?;
    shape_attributes_paste_refusal(s, &ids)
}

/// The patterns of `doc` that `fills` refer to, found as the pattern lookup finds them (by id, else by name: a
/// fill made by name stores no id), each fill bound to the id of the pattern it found.
fn bind_patterns<'a>(doc: &photocraft_doc::Document, fills: impl IntoIterator<Item = &'a mut Fill>) -> Vec<Pattern> {
    let mut out: Vec<Pattern> = Vec::new();
    for fill in fills {
        if let Fill::Pattern { id, name, .. } = fill
            && let Some(pattern) = photocraft_doc::pattern::find(&doc.patterns, id, name)
        {
            id.clone_from(&pattern.id);
            if !out.iter().any(|p| p.id == pattern.id) {
                out.push(pattern.clone());
            }
        }
    }
    out
}

/// Adds the copied `patterns` to `doc` and returns the id each pasted reference must use instead of its copied
/// one. A pattern already there under the same id is reused only when it is the same pattern; another one that
/// shares the id keeps its id and its uses, and the copy is added under a fresh id (or found again under it on a
/// later paste).
fn add_patterns(doc: &mut photocraft_doc::Document, patterns: Vec<Pattern>) -> Vec<(String, String)> {
    let mut renamed = Vec::new();
    for pattern in patterns {
        match doc.patterns.iter().find(|p| p.id == pattern.id) {
            None => doc.patterns.push(pattern),
            Some(same) if *same == pattern => {}
            Some(_) => {
                let copied = pattern.id.clone();
                let mut n = 2u32;
                let id = loop {
                    let id = format!("{copied}-{n}");
                    match doc.patterns.iter().find(|p| p.id == id) {
                        Some(p) if Pattern { id: copied.clone(), ..p.clone() } == pattern => break id,
                        Some(_) => n = n.saturating_add(1),
                        None => {
                            doc.patterns.push(Pattern { id: id.clone(), ..pattern });
                            break id;
                        }
                    }
                };
                renamed.push((copied, id));
            }
        }
    }
    renamed
}

fn copy(s: &mut Session, p: &Value) -> Result<Value> {
    let id = layer_id(s, p)?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let l = d.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let LayerContent::Shape(shape) = &l.content else {
        return Err(EngineError::Other(format!("layer {} is {} {} layer, not a shape layer", id.0, l.content.article(), l.content.kind_name())));
    };
    let (mut fill, mut stroke) = (shape.fill.clone(), shape.stroke.clone());
    let patterns = bind_patterns(&d.doc, fill.iter_mut().chain(stroke.as_mut().map(|stroke| &mut stroke.paint)));
    s.shape_attributes_clipboard = Some(CopiedShapeAttributes { fill, stroke, patterns });
    Ok(Value::Null)
}

fn paste(s: &mut Session, p: &Value) -> Result<Value> {
    let CopiedShapeAttributes { mut fill, mut stroke, patterns } =
        s.shape_attributes_clipboard.clone().ok_or_else(|| EngineError::Other("no shape attributes have been copied".into()))?;
    let ids = paste_targets(s, p)?;
    let pattern = fill.iter().chain(stroke.as_ref().map(|stroke| &stroke.paint)).any(|f| matches!(f, Fill::Pattern { .. }));
    {
        let d = s.active().ok_or(EngineError::NoDocument)?;
        for &id in &ids {
            let l = d.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            if !matches!(l.content, LayerContent::Shape(_)) {
                return Err(EngineError::Other(format!("layer {} is {} {} layer, not a shape layer", id.0, l.content.article(), l.content.kind_name())));
            }
            if shape_look_locked(&d.doc, id) {
                return Err(EngineError::Other(format!("shape layer {} is locked", id.0)));
            }
        }
    }
    s.edit(PASTE_STEP, |doc, _| {
        // Pasted into another document, the fill and stroke still find their patterns, as a layer copied across does.
        for (copied, id) in add_patterns(doc, patterns) {
            for paint in fill.iter_mut().chain(stroke.as_mut().map(|stroke| &mut stroke.paint)) {
                if let Fill::Pattern { id: used, .. } = paint
                    && *used == copied
                {
                    used.clone_from(&id);
                }
            }
        }
        for &id in &ids {
            let path = doc.path_of(id).ok_or(EngineError::NoLayer(id))?;
            let l = doc.layer_at_mut(&path).ok_or(EngineError::NoLayer(id))?;
            // Taken out while the document renders it, then put back.
            let LayerContent::Shape(mut shape) = std::mem::replace(&mut l.content, LayerContent::Fill(Fill::Solid(photocraft_color::Color::BLACK))) else {
                return Err(EngineError::NoLayer(id));
            };
            shape.fill = fill.clone();
            shape.stroke = stroke.clone();
            refresh_shape(doc, &mut shape);
            doc.layer_at_mut(&path).ok_or(EngineError::NoLayer(id))?.content = LayerContent::Shape(shape);
        }
        Ok(())
    })?;
    let mut out = json!({ "layers": ids.iter().map(|id| id.0).collect::<Vec<_>>() });
    // The shape renderer draws no pattern yet: the layer keeps the pattern fill or stroke, but it shows empty.
    if pattern {
        out["warnings"] = json!(["a pattern fill or stroke on a shape layer is kept but not drawn yet"]);
    }
    Ok(out)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: COPY,
            label: "Copy Shape Attributes",
            menu: &[],
            shortcut: None,
            params: r#"{"layer":id?} (no layer: the active shape layer) copies its fill and stroke for Paste Shape Attributes"#,
            enabled: copy_enabled,
            run: copy,
            journal: true,
        },
        CommandSpec {
            id: PASTE,
            label: "Paste Shape Attributes",
            menu: &[],
            shortcut: None,
            params: r#"{"layer":id?} (no layer: every selected layer, all shape layers) → {"layers": [id…], "warnings"?: [text]}; puts the copied fill and stroke on them in one step"#,
            enabled: paste_enabled,
            run: paste,
            journal: true,
        },
    ]
}
