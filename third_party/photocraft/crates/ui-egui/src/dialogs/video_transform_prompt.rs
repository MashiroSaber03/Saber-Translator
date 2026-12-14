//! Ask before an Edit transform converts a video layer to an embedded Smart Object.

use craft::behavior::IconId;
use craft::ui::dialog::{DialogId, PromptAnswer, PromptChoice, StandardPrompt};
use photocraft_doc::{DocId, LayerId};
use serde_json::json;

use super::alerts;
use crate::PhotocraftApp;

pub(crate) const PREF: &str = "edit.freeTransform.videoLayer";

pub(crate) struct VideoTransform {
    target: (DocId, u64, LayerId),
    command: String,
}

/// A dialog id pauses the command. A saved warning preference converts first so the caller can continue.
pub(crate) fn before_begin(app: &mut PhotocraftApp, command: &str) -> Result<Option<DialogId>, String> {
    let Some(target) = crate::transform_tool::video_layer_to_convert(app) else { return Ok(None) };
    if alerts::dismissed(app, PREF) {
        convert(app, target.2)?;
        return Ok(None);
    }
    let prompt = StandardPrompt::custom(tl!("Transforming a video layer requires converting it to a smart object layer."))
        .title(tl!("Free Transform"))
        .icon(IconId::new("warning"))
        .button(PromptChoice::Proceed, tl!("Convert"))
        .button(PromptChoice::Cancel, tl!("Cancel"))
        .dont_show_again()
        .tag(VideoTransform { target, command: command.to_owned() });
    Ok(Some(alerts::open_prompt(app, prompt).unwrap_or_else(|open| open)))
}

fn convert(app: &mut PhotocraftApp, layer: LayerId) -> Result<(), String> {
    app.run("layer.smartObjects.convertToSmartObject", json!({"layer": layer.0})).map(|_| ())
}

pub(crate) fn answer(app: &mut PhotocraftApp, ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    let Some(ask) = answer.take_tag::<VideoTransform>() else { return false };
    if answer.choice == PromptChoice::Proceed {
        let result = if crate::transform_tool::video_layer_to_convert(app) == Some(ask.target) {
            convert(app, ask.target.2).and_then(|_| crate::menus::invoke(app, ctx, &ask.command, json!({})).map(|_| ()))
        } else {
            Err(tl!("The video layer changed before it could be converted.").into())
        };
        match result {
            Ok(()) if answer.skip => alerts::remember_skip(app, PREF),
            Ok(()) => {}
            Err(error) => alerts::report_error(app, error),
        }
    }
    true
}
