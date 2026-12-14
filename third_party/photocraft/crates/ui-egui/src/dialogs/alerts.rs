//! Alerts and plain prompts on the dialog host: the one place that opens a notice or a
//! `StandardPrompt`, the "Don't show again" preference those prompts share, and the readers that tell
//! which family's prompt is open.
//!
//! The host keeps one `StandardPrompt` open at a time, so every family opens through
//! [`open_prompt`] (a second open is refused, not replaced) and tags its prompt with its own type.
//! [`prompt_tagged`] and [`prompt_tag`] find the open prompt by that tag.

use craft::behavior::IconId;
use craft::ui::dialog::{Alert, DialogId, HostedAlert, PromptAnswer, PromptChoice, StackDialog, StandardPrompt};
use photocraft_engine::prefs::{RESET_WARNING_DIALOGS, WARNING_DIALOG_RESTORED};
use serde_json::{Value, json};

use crate::PhotocraftApp;

/// The tag of an alert opened by [`alert_once`] or [`info_once`]: the dialog preference its "Don't show again" box sets.
pub(crate) struct AlertOnce {
    pref: &'static str,
}

struct ResetWarningDialogs;

/// The title every alert of the app carries.
const TITLE: &str = "PhotoCraft";

/// Shows `alert` on the host. One alert is open at a time, and the same message opened again while it
/// is up adds nothing: the open alert's id comes back.
pub fn show(app: &mut PhotocraftApp, alert: Alert<'static>) -> DialogId {
    let dialog = HostedAlert::new(alert);
    let message = |dialog: &HostedAlert| dialog.json_fields().and_then(|fields| fields.get("message").and_then(Value::as_str).map(str::to_owned));
    let host = &mut app.framework.dialogs;
    if let Some(open) = host.get::<HostedAlert>()
        && message(open) == message(&dialog)
    {
        return open.id();
    }
    host.open(dialog)
}

/// An alert titled "PhotoCraft" with `message` and OK; see [`show`] for the one-per-message rule.
pub fn alert(app: &mut PhotocraftApp, message: impl Into<String>) -> DialogId {
    show(app, Alert::new(TITLE, message.into()))
}

/// `message` with OK and "Don't show again", as the reference shows for warnings such as the
/// Content-Aware Move tool's "No pixels are selected.". `None` once the box was ticked for `pref`.
///
/// Escape answers OK (the prompt has no Cancel), so a ticked box is kept on OK and on Escape.
pub fn alert_once(app: &mut PhotocraftApp, message: impl Into<String>, pref: &'static str) -> Option<DialogId> {
    if dismissed(app, pref) {
        return None;
    }
    let prompt =
        StandardPrompt::custom(message.into()).title(TITLE).button(PromptChoice::Proceed, tl!("OK").to_owned()).dont_show_again().tag(AlertOnce { pref });
    open_prompt(app, prompt).ok().or_else(|| prompt_tagged::<AlertOnce>(app))
}

/// [`alert_once`] with Continue (the default, Enter) and Cancel (Escape) instead of OK, as the
/// reference shows for the Spot Healing Brush's Alt-click (#12563). Neither button acts: the caller
/// has already refused what opened it. The ticked box is kept on Continue, as on [`alert_once`]'s OK.
/// `None` once the box was ticked for `pref`.
pub fn alert_once_continue(app: &mut PhotocraftApp, message: impl Into<String>, pref: &'static str) -> Option<DialogId> {
    if dismissed(app, pref) {
        return None;
    }
    let prompt = StandardPrompt::custom(message.into())
        .title(TITLE)
        .button(PromptChoice::Proceed, tl!("Continue").to_owned())
        .button(PromptChoice::Cancel, tl!("Cancel").to_owned())
        .dont_show_again()
        .tag(AlertOnce { pref });
    open_prompt(app, prompt).ok().or_else(|| prompt_tagged::<AlertOnce>(app))
}

/// Whether "Don't show again" was ticked on the question remembered as `pref`.
pub fn dismissed(app: &PhotocraftApp, pref: &str) -> bool {
    app.session.prefs().dialogs.get(pref).and_then(|v| v.get("skip")).and_then(Value::as_bool) == Some(true)
}

/// Whether Reset All Warning Dialogs brought back the question remembered as `pref` and it has not shown since.
pub(crate) fn restored(app: &PhotocraftApp, pref: &str) -> bool {
    app.session.prefs().dialogs.get(pref).and_then(|value| value.get(WARNING_DIALOG_RESTORED)).and_then(Value::as_bool) == Some(true)
}

/// Confirms the immediate reset independently of the Preferences window's draft.
pub(crate) fn ask_reset_warning_dialogs(app: &mut PhotocraftApp) {
    let prompt = StandardPrompt::custom(tl!("Show previously dismissed warning dialogs again?"))
        .title(tl!("Preferences"))
        .icon(IconId::new("info"))
        .button(PromptChoice::Proceed, tl!("OK"))
        .button(PromptChoice::Cancel, tl!("Cancel"))
        .tag(ResetWarningDialogs);
    let _ = open_prompt(app, prompt);
}

fn warning_pref(prompt: &StandardPrompt) -> Option<&'static str> {
    use super::{assign_profile_layers_alert, delete_layer_prompt, live_shape_prompt, mask_trash_prompt, replace_layer_mask_prompt, video_transform_prompt};
    use crate::analysis::note_alerts::{DELETE_NOTE_PREF, NoteQuestion};

    if let Some(once) = prompt.tag_as::<AlertOnce>() {
        Some(once.pref)
    } else if prompt.tag_as::<delete_layer_prompt::PendingDelete>().is_some() {
        Some(delete_layer_prompt::PREF)
    } else if prompt.tag_as::<live_shape_prompt::LiveShapeAsk>().is_some() {
        Some(live_shape_prompt::PREF)
    } else if prompt.tag_as::<video_transform_prompt::VideoTransform>().is_some() {
        Some(video_transform_prompt::PREF)
    } else if prompt.tag_as::<assign_profile_layers_alert::AssignProfileAsk>().is_some() {
        Some(assign_profile_layers_alert::PREF)
    } else if matches!(prompt.tag_as::<NoteQuestion>(), Some(NoteQuestion::Delete { .. })) {
        Some(DELETE_NOTE_PREF)
    } else if prompt.tag_as::<replace_layer_mask_prompt::ReplaceMask>().is_some() {
        Some(replace_layer_mask_prompt::PREF)
    } else if let Some(replace) = prompt.tag_as::<super::replace_vector_mask_prompt::ReplaceVectorMask>() {
        replace.pref()
    } else if let Some(trash) = prompt.tag_as::<mask_trash_prompt::MaskTrash>() {
        trash.pref()
    } else {
        None
    }
}

/// Apply the reset's initial checkbox value once, before the prompt first receives input.
pub(crate) fn feed_restored_warning(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(prompt) = app.framework.dialogs.get_mut::<StandardPrompt>() else { return };
    let Some(pref) = warning_pref(prompt) else { return };
    let restored = app.session.prefs().dialogs.get(pref).and_then(|value| value.get(WARNING_DIALOG_RESTORED)).and_then(Value::as_bool) == Some(true);
    if restored && prompt.set_json_field(ctx, "skip", json!(true)).is_ok() {
        app.session.edit_prefs(|prefs| prefs.dialogs.remove(pref));
    }
}

/// [`alert_once`] with the catalog's info icon beside the message, as the reference shows for the
/// Content-Aware Fill workspace's Custom sampling alert (#16693). The other alerts keep their look.
pub fn info_once(app: &mut PhotocraftApp, message: impl Into<String>, pref: &'static str) -> Option<DialogId> {
    if dismissed(app, pref) {
        return None;
    }
    let prompt = StandardPrompt::custom(message.into())
        .title(TITLE)
        .icon(IconId::new("info"))
        .button(PromptChoice::Proceed, tl!("OK").to_owned())
        .dont_show_again()
        .tag(AlertOnce { pref });
    open_prompt(app, prompt).ok().or_else(|| prompt_tagged::<AlertOnce>(app))
}

/// Whether the warning reset restored the question remembered as `pref`: its box then starts ticked, once. For the
/// questions drawn outside the dialog host, which [`feed_restored_warning`] does not reach.
pub(crate) fn take_restored(app: &mut PhotocraftApp, pref: &str) -> bool {
    let restored = app.session.prefs().dialogs.get(pref).and_then(|value| value.get(WARNING_DIALOG_RESTORED)).and_then(Value::as_bool) == Some(true);
    if restored {
        app.session.edit_prefs(|prefs| prefs.dialogs.remove(pref));
    }
    restored
}

/// Keeps "Don't show again" for the question remembered as `pref`, with the other dialog preferences.
pub fn remember_skip(app: &mut PhotocraftApp, pref: &str) {
    remember_skip_or(app, pref, tl!("The preference could not be saved: {error}"));
}

/// [`remember_skip`] with `failure` (a template with `{error}`) as the status text when the preference
/// could not be saved.
pub(crate) fn remember_skip_or(app: &mut PhotocraftApp, pref: &str, failure: &str) {
    app.session.edit_prefs(|prefs| {
        prefs.dialogs.insert(pref.into(), json!({"skip": true}));
    });
    if let Err(error) = crate::prefs_ui::save_preferences(app) {
        app.ui.status = crate::i18n::fmt(failure, &[("error", &error)]);
        app.ui.status_error = true;
    }
}

/// Reports a refused answer in the status bar: a prompt's answer has no reply to carry the error.
pub(crate) fn report_error(app: &mut PhotocraftApp, error: impl Into<String>) {
    app.ui.status = error.into();
    app.ui.status_error = true;
}

/// Reports the `Err` of a prompt's answer; the value of an `Ok` is dropped.
pub(crate) fn report(app: &mut PhotocraftApp, result: Result<Value, String>) {
    if let Err(error) = result {
        report_error(app, error);
    }
}

/// The `PROMPTS` entry of [`alert_once`]: stores a ticked box. `false` when the answer is another
/// family's.
pub(crate) fn answer(app: &mut PhotocraftApp, _ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    if answer.take_tag::<ResetWarningDialogs>().is_some() {
        if answer.choice == PromptChoice::Proceed {
            let result = app.run(RESET_WARNING_DIALOGS, json!({})).and_then(|_| crate::prefs_ui::save_preferences(app));
            if let Err(error) = result {
                report_error(app, error);
            }
        }
        return true;
    }
    let Some(AlertOnce { pref }) = answer.take_tag::<AlertOnce>() else { return false };
    if answer.skip {
        remember_skip(app, pref);
    }
    true
}

/// Opens `prompt` unless a `StandardPrompt` is already open. `Err` carries the open prompt's id.
pub(crate) fn open_prompt(app: &mut PhotocraftApp, prompt: StandardPrompt) -> Result<DialogId, DialogId> {
    let host = &mut app.framework.dialogs;
    match host.get::<StandardPrompt>().map(StackDialog::id) {
        Some(open) => Err(open),
        None => Ok(host.open(prompt)),
    }
}

/// Takes the answer of a closed alert: it carries nothing, and the host keeps one plain result per dialog type.
pub(crate) fn take(app: &mut PhotocraftApp, _ctx: &egui::Context) {
    let _ = app.framework.dialogs.take::<HostedAlert>();
}

/// The ids of the alerts open now: the plain alert and the prompt of [`alert_once`]. For tests.
#[cfg(test)]
pub(crate) fn alerts(app: &PhotocraftApp) -> Vec<DialogId> {
    let host = &app.framework.dialogs;
    host.get::<HostedAlert>().map(StackDialog::id).into_iter().chain(prompt_tagged::<AlertOnce>(app)).collect()
}

/// The open `StandardPrompt` when its tag is a `T`.
pub(crate) fn prompt_tagged<T: std::any::Any>(app: &PhotocraftApp) -> Option<DialogId> {
    app.framework.dialogs.get::<StandardPrompt>().filter(|prompt| prompt.tag_as::<T>().is_some()).map(StackDialog::id)
}

/// The tag of the open `StandardPrompt` when it is a `T`.
pub(crate) fn prompt_tag<T: std::any::Any>(app: &PhotocraftApp) -> Option<&T> {
    app.framework.dialogs.get::<StandardPrompt>()?.tag_as::<T>()
}
