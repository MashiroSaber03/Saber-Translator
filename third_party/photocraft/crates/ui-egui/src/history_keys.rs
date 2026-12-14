//! The history coalesce key of a gesture, one rule for every control that edits the document
//! through `EditEvent`s: the events of one drag or typed value share a key, so the engine records
//! them as one step.

use craft::behavior::EditEvent;

/// The coalesce key for `event` under `prefix`: `prefix:<gesture id>` while a gesture runs
/// (`Update`, `Commit`, `Cancel`), `None` for `Begin` (the first edit opens the step) and for
/// `Set` (belongs to no gesture, so the engine records a step of its own).
pub(crate) fn coalesce<T>(prefix: &str, event: &EditEvent<T>) -> Option<String> {
    match event {
        EditEvent::Begin { .. } => None,
        _ => event.id().map(|id| format!("{prefix}:{}", id.0)),
    }
}

/// Resolve a typed Layers field's key just before dispatch, after any earlier panel actions ran.
/// `last` is the previous typed commit's key and the document revision right after it: anything
/// that moved the revision since (a layer selection, also of the active layer, an edit, undo)
/// starts a new state.
pub(crate) fn layer_field(session: &photocraft_engine::Session, pending: &str, last: Option<&(String, u64)>) -> Option<String> {
    let prefix = pending.strip_prefix("layer-field:")?;
    let state = session.active()?;
    let prefix = format!("layer-field:{prefix}{}:", session.active_layer_changes());
    if let Some((command, params)) = session.journal.last()
        && command == "layer.setProps"
        && let Some(previous) = params.get("coalesce").and_then(serde_json::Value::as_str)
        && previous.starts_with(&prefix)
        && state.coalesce.as_deref() == Some(previous)
        && last.is_some_and(|(key, revision)| key == previous && *revision == state.revision)
    {
        return Some(previous.to_owned());
    }
    Some(format!("{prefix}{}", state.revision))
}
