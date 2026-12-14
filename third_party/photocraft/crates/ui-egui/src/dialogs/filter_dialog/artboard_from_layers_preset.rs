//! Artboard from Layers' Preset menu (#14575): Custom, then the artboard presets New Artboard offers. Picking one fills
//! Width and Height with its size; changing either afterwards shows Custom again. OK sends the menu's entry as `preset`.
//!
//! [`reconcile`] follows each pass of the dialog host and each `ui.dialog.set`, so a confirm that follows a script's set
//! sends the same values a draw would have shown.

use craft::ui::dialog::dialog_id;
use craft::ui::patterns::form_dialogs::{FieldValue, HostedParamDialog, Param, ParamKind};
use craft::ui::runtime::env::Label;
use photocraft_engine::artboard_cmds::PRESETS;

use crate::PhotocraftApp;

pub(super) const COMMAND: &str = "layer.new.artboardFromLayers";
/// The row's key, and the command param it sends.
pub(super) const KEY: &str = "preset";
/// The menu entry the Width and Height last took their values from (or showed on opening).
const APPLIED: &str = "__presetApplied";

/// The Preset row, in place of the spec's plain text: Custom first, then the presets New Artboard lists.
pub(super) fn row(label: Label) -> Param {
    let mut options = vec![(String::new(), Label::from(tl!("Custom")))];
    options.extend(PRESETS.iter().map(|p| (p.0.to_owned(), Label::from(crate::i18n::t(p.0).to_owned()))));
    Param::new(KEY, label, ParamKind::choice(options, Some(String::new())))
}

/// The size of the preset named `name`.
fn size_of(name: &str) -> Option<(i64, i64)> {
    PRESETS.iter().find(|(n, _, _)| *n == name).map(|(_, w, h)| (i64::from(*w), i64::from(*h)))
}

/// Keeps Preset and the size fields in step: a newly picked preset fills them, a changed size shows Custom.
pub(crate) fn reconcile(app: &mut PhotocraftApp) {
    let Some(dialog) = app.framework.dialogs.get_mut_by_id::<HostedParamDialog>(dialog_id(COMMAND)) else { return };
    let fields = dialog.fields();
    let preset = fields.text(KEY).unwrap_or_default().to_owned();
    let shown = (fields.int("width"), fields.int("height"));
    // Without a baseline the dialog opened on Custom, so a preset set before the first pass still fills Width and Height.
    let applied = fields.text(APPLIED).unwrap_or_default().to_owned();
    if preset != applied {
        if let Some((w, h)) = size_of(&preset) {
            dialog.set_field("width", FieldValue::Number(w as f64));
            dialog.set_field("height", FieldValue::Number(h as f64));
        }
        dialog.set_field(APPLIED, FieldValue::Text(preset));
    } else if let Some((w, h)) = size_of(&preset)
        && shown != (Some(w), Some(h))
    {
        dialog.set_field(KEY, FieldValue::Text(String::new()));
        dialog.set_field(APPLIED, FieldValue::Text(String::new()));
    }
}

#[cfg(test)]
#[path = "artboard_from_layers_preset_tests.rs"]
mod tests;
