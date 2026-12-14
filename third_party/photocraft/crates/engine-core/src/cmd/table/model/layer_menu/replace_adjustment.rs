use photocraft_doc::LayerContent;
use serde_json::{Value, json};

use crate::cmd::{CommandSpec, EngineError, Result, Session, bad, has_doc, layer_param};

const ID: &str = "layer.replaceAdjustment";

pub(super) fn spec() -> CommandSpec {
    CommandSpec {
        id: ID,
        label: "Replace Adjustment",
        menu: &[],
        shortcut: None,
        params: r#"{"layer":id?,"kind":str} (kind from Layer › New Adjustment Layer; the target keeps its identity and other properties)"#,
        enabled: has_doc,
        run,
        journal: true,
    }
}

fn run(s: &mut Session, params: &Value) -> Result<Value> {
    let kind = params.get("kind").and_then(Value::as_str).ok_or_else(|| bad(ID, "kind must name an adjustment"))?;
    let id = layer_param(s, params)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let LayerContent::Adjustment(current) = &layer.content else {
        return Err(bad(ID, "the target must be an adjustment layer"));
    };
    let replacement = crate::adjust_params::default_for(kind, doc.mode)?;
    if std::mem::discriminant(current) == std::mem::discriminant(&replacement) {
        return Ok(json!({"layer": id.0}));
    }
    s.edit("Replace Adjustment", |doc, _| {
        doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?.content = LayerContent::Adjustment(replacement);
        Ok(json!({"layer": id.0}))
    })
}
