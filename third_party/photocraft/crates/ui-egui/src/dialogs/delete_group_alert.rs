//! Deleting a group with layers in it asks what to delete (#17361): the group and its contents (the
//! default), only the group, keeping its layers in its place, or nothing. An empty group, another
//! kind of layer and a multi-selection are deleted as before, without asking.
//!
//! The prompt is a `StandardPrompt` on the dialog host and the held delete travels in its tag:
//! `ui.dialog.confirm` deletes the group and its contents, `ui.dialog.set` with
//! `"choice": "alternate"` then `ui.dialog.confirm` deletes only the group, and `ui.dialog.cancel`
//! deletes nothing. Scripted `layer.delete` never asks; its `groupOnly` param picks Group Only.

use craft::ui::dialog::{PromptAnswer, PromptChoice, StandardPrompt};
use photocraft_doc::{LayerContent, LayerId};
use serde_json::{Value, json};

use super::alerts;
use crate::PhotocraftApp;

const COMMAND: &str = "layer.delete";

/// What the alert asked about: the document, the group and the selection. The answer runs only
/// while the document and the selection are still these.
pub(crate) struct PendingGroupDelete {
    doc: u64,
    group: u64,
    selected: Vec<u64>,
}

/// The one group `params` deletes when it has layers in it, resolved the way `layer.delete`
/// resolves it: a multi-selection without `layer` deletes every selected layer, and a `layer` id,
/// name or index names its layer. A `layer` the engine refuses asks nothing, so the engine reports it.
fn target_group(app: &PhotocraftApp, params: &Value) -> Option<(LayerId, String)> {
    let state = app.session.active()?;
    if params.get("layer").is_none() && state.selected_layers().len() > 1 {
        return None;
    }
    let id = photocraft_engine::cmd::layer_param(&app.session, params).ok()?;
    let layer = state.doc.layer(id)?;
    match &layer.content {
        LayerContent::Group(group) if !group.children.is_empty() => Some((id, layer.name.clone())),
        _ => None,
    }
}

/// Opens the alert when a person deletes one group that has layers in it; `None` lets the delete
/// run (or the next question ask) as before.
pub fn intercept(app: &mut PhotocraftApp, command: &str, params: &Value) -> Option<Result<Value, String>> {
    if app.automation_input || command != COMMAND || params.get("groupOnly").is_some() {
        return None;
    }
    let (group, name) = target_group(app, params)?;
    let state = app.session.active()?;
    let tag = PendingGroupDelete { doc: state.doc.id.0, group: group.0, selected: state.selected_layers().iter().map(|id| id.0).collect() };
    let prompt = StandardPrompt::custom(crate::i18n::fmt(tl!("Delete the group “{group}” and its contents or delete only the group?"), &[("group", &name)]))
        .title(tl!("Delete Group").to_owned())
        .button(PromptChoice::Proceed, tl!("Group and Contents").to_owned())
        .button(PromptChoice::Alternate, tl!("Group Only").to_owned())
        .button(PromptChoice::Cancel, tl!("Cancel").to_owned())
        .tag(tag);
    Some(match alerts::open_prompt(app, prompt) {
        Ok(id) => Ok(json!({"dialog": id.value(), "confirmationPending": true})),
        Err(_) => Err(tl!("Answer the open question first, then delete the group again.").to_owned()),
    })
}

/// The `PROMPTS` entry: Group and Contents deletes the group with its layers, Group Only keeps
/// them in its place, Cancel deletes nothing. `false` for another family's answer.
pub(crate) fn answer(app: &mut PhotocraftApp, _ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    let Some(pending) = answer.take_tag::<PendingGroupDelete>() else { return false };
    let group_only = match answer.choice {
        PromptChoice::Proceed => false,
        PromptChoice::Alternate => true,
        _ => return true,
    };
    if let Err(error) = confirm(app, pending, group_only) {
        alerts::report_error(app, error);
    }
    true
}

fn confirm(app: &mut PhotocraftApp, pending: PendingGroupDelete, group_only: bool) -> Result<Value, String> {
    let state = app.session.active().ok_or(tl!("The document is closed"))?;
    if pending.doc != state.doc.id.0 || pending.selected != state.selected_layers().iter().map(|id| id.0).collect::<Vec<_>>() {
        return Err(tl!("The document or selected layers changed. Please request deletion again.").into());
    }
    app.run_command(COMMAND, json!({"layer": pending.group, "groupOnly": group_only}))
}

#[cfg(test)]
#[path = "delete_group_alert_tests.rs"]
mod tests;
