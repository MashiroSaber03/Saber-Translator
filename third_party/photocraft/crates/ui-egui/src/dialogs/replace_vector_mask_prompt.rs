//! Confirmation for replacing an existing vector mask or a shape path by dragging a vector mask.

use craft::ui::dialog::{PromptAnswer, PromptChoice, StandardPrompt};
use photocraft_doc::LayerId;
use photocraft_engine::vector_cmds::VectorMaskDropTarget;
use serde_json::{Value, json};

use super::alerts;
use crate::PhotocraftApp;

const PREF: &str = "layer.vectorMask.replace";
const COMMAND: &str = "layer.vectorMask.moveTo";

pub(crate) struct ReplaceVectorMask {
    document: u64,
    revision: u64,
    from: LayerId,
    to: LayerId,
    copy: bool,
    target: VectorMaskDropTarget,
}

impl ReplaceVectorMask {
    pub(crate) fn pref(&self) -> Option<&'static str> {
        (self.target == VectorMaskDropTarget::ExistingMask).then_some(PREF)
    }
}

fn move_action(from: LayerId, to: LayerId, copy: bool, replace: bool) -> (String, Value) {
    (COMMAND.into(), json!({"layer": from.0, "to": to.0, "copy": copy, "replace": replace}))
}

pub(crate) fn action_or_prompt(app: &mut PhotocraftApp, from: LayerId, to: LayerId, copy: bool, target: VectorMaskDropTarget) -> Option<(String, Value)> {
    let message = match target {
        VectorMaskDropTarget::ExistingMask if alerts::dismissed(app, PREF) => return Some(move_action(from, to, copy, true)),
        VectorMaskDropTarget::ExistingMask => tl!("Replace Vector Mask?"),
        VectorMaskDropTarget::ShapePath => tl!("Replace the Shape's Path?"),
        VectorMaskDropTarget::EmptyMask => return Some(move_action(from, to, copy, false)),
    };
    let (document, revision) = app.session.active().map(|state| (state.doc.id.0, state.revision))?;
    let request = ReplaceVectorMask { document, revision, from, to, copy, target };
    let mut prompt = StandardPrompt::custom(message.to_owned())
        .title(tl!("PhotoCraft").to_owned())
        .button(PromptChoice::Proceed, tl!("Yes").to_owned())
        .button(PromptChoice::Cancel, tl!("No").to_owned());
    if request.pref().is_some() {
        prompt = prompt.dont_show_again();
    }
    let _ = alerts::open_prompt(app, prompt.tag(request));
    None
}

pub(crate) fn answer(app: &mut PhotocraftApp, _ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    let Some(request) = answer.take_tag::<ReplaceVectorMask>() else { return false };
    if answer.choice != PromptChoice::Proceed {
        return true;
    }
    let active = app.session.active().map(|state| (state.doc.id.0, state.revision));
    if active != Some((request.document, request.revision)) {
        alerts::report_error(app, tl!("The document changed. Drag the mask again to replace it.").to_string());
        return true;
    }
    let (command, params) = move_action(request.from, request.to, request.copy, true);
    match app.run(&command, params) {
        Ok(_) if answer.skip => {
            if let Some(pref) = request.pref() {
                alerts::remember_skip(app, pref);
            }
        }
        Ok(_) => {}
        Err(error) => alerts::report_error(app, error),
    }
    true
}
