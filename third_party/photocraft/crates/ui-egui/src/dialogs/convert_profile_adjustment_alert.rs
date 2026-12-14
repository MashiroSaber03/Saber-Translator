//! The measured RGB8-to-Gray color-adjustment question (#14264, #19228), before dispatch.
//! The pending form retains its preview/action ownership; only a successful answer remembers it.

use craft::behavior::IconId;
use craft::ui::dialog::{DialogId, PromptAnswer, PromptChoice, StandardPrompt};
use craft::ui::patterns::form_dialogs::ParamResult;
use photocraft_doc::DocId;
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};

use super::{alerts, filter_dialog};
use crate::PhotocraftApp;

pub(crate) struct ConvertProfileAdjustments {
    doc: DocId,
    result: ParamResult,
    params: Value,
    captured: Value,
    token: Option<u64>,
    host_close: HostClose,
}

#[derive(Clone, Copy)]
struct ClosedPrompt {
    dialog: DialogId,
    token: Option<u64>,
    preview: Option<(DocId, DialogId, u64)>,
}

#[derive(Clone, Default)]
struct HostCloses(Arc<Mutex<Vec<ClosedPrompt>>>);

/// A host Cancel has no PromptAnswer. Its dropped tag files cleanup for the normal result drain.
struct HostClose {
    armed: Arc<AtomicBool>,
    queue: HostCloses,
    cleanup: ClosedPrompt,
}

impl Drop for HostClose {
    fn drop(&mut self) {
        if self.armed.swap(false, Ordering::AcqRel) {
            self.queue.0.lock().unwrap_or_else(PoisonError::into_inner).push(self.cleanup);
        }
    }
}

fn closes_id() -> egui::Id {
    egui::Id::unique("photocraft.convertProfile.hostCloses")
}

/// A cancelled host prompt ends its exact playback and only its original preview opening.
pub(crate) fn take_host_closes(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(queue) = ctx.data_mut(|data| data.get_temp::<HostCloses>(closes_id())) else {
        return;
    };
    let closed = std::mem::take(&mut *queue.0.lock().unwrap_or_else(PoisonError::into_inner));
    for closed in closed {
        cleanup(app, closed);
    }
}

/// Every exit releases only the preview opening and playback captured by this question.
fn cleanup(app: &mut PhotocraftApp, closed: ClosedPrompt) {
    if app.filter_preview.as_ref().is_some_and(|preview| closed.preview == Some((preview.key.doc, preview.key.dialog, preview.key.open))) {
        app.filter_preview = None;
    }
    if let Some(token) = closed.token
        && crate::actions::token_of(app, closed.dialog) == Some(token)
    {
        filter_dialog::abandon(app, Some(token));
    }
}

fn superseded(app: &PhotocraftApp, closed: ClosedPrompt) -> bool {
    app.filter_preview.as_ref().is_some_and(|preview| closed.preview != Some((preview.key.doc, preview.key.dialog, preview.key.open)))
        || crate::actions::token_of(app, closed.dialog) != closed.token
}

pub(super) fn open(app: &mut PhotocraftApp, result: ParamResult, params: Value, captured: Value, token: Option<u64>) -> Result<Value, String> {
    let doc = app.active_doc_id()?;
    let queue = app.ctx().data_mut(|data| data.get_temp_mut_or_default::<HostCloses>(closes_id()).clone());
    let armed = Arc::new(AtomicBool::new(false));
    let preview = app
        .filter_preview
        .as_ref()
        .filter(|preview| preview.key.doc == doc && preview.key.dialog == result.id)
        .map(|preview| (preview.key.doc, preview.key.dialog, preview.key.open));
    let host_close = HostClose { armed: armed.clone(), queue, cleanup: ClosedPrompt { dialog: result.id, token, preview } };
    let prompt = StandardPrompt::custom(tl!("Changing modes will discard an adjustment layer; change mode anyway?").to_owned())
        .title(tl!("PhotoCraft").to_owned())
        .icon(IconId::new("warning"))
        .button(PromptChoice::Proceed, tl!("OK").to_owned())
        .button(PromptChoice::Cancel, tl!("Cancel").to_owned())
        .button(PromptChoice::Alternate, tl!("Flatten").to_owned())
        .tag(ConvertProfileAdjustments { doc, result, params, captured, token, host_close });
    alerts::open_prompt(app, prompt).map_err(|_| "another question is already open".to_owned())?;
    // A refused open already has synchronous cleanup at its caller; it must not queue a second one.
    armed.store(true, Ordering::Release);
    Ok(json!({"pending": true}))
}

pub(crate) fn answer(app: &mut PhotocraftApp, ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    let Some(mut pending) = answer.take_tag::<ConvertProfileAdjustments>() else {
        return false;
    };
    pending.host_close.armed.store(false, Ordering::Release);
    if !matches!(answer.choice, PromptChoice::Proceed | PromptChoice::Alternate) {
        cleanup(app, pending.host_close.cleanup);
        return true;
    }
    // An answer stays with its requesting document; closing it cannot redirect the conversion.
    let outcome = (|| {
        // The shared finish path owns the current preview/action. A newer opening must not
        // be dispatched or cleared by an answer retained from an older question.
        if superseded(app, pending.host_close.cleanup) {
            return Err("the document or conversion has changed; open Convert to Profile again".into());
        }
        app.refocus(pending.doc)?;
        if !photocraft_engine::color_cmds::convert_profile_needs_adjustment_warning(&app.session, &pending.params).map_err(|error| error.to_string())? {
            return Err("the document or conversion has changed; open Convert to Profile again".into());
        }
        let object = pending.params.as_object_mut().ok_or("invalid Convert to Profile parameters")?;
        if answer.choice == PromptChoice::Alternate {
            // Flatten is explicit: use the existing source-profile flatten path. Other answers
            // never flatten implicitly, including the script default `adjustmentLayers:keep`.
            object.insert("flatten".into(), json!(true));
        } else {
            object.insert("adjustmentLayers".into(), json!("discard"));
        }
        filter_dialog::finish(app, ctx, "edit.convertToProfile", pending.params, &pending.captured, &pending.result, pending.token)
    })();
    if outcome.is_err() {
        cleanup(app, pending.host_close.cleanup);
    }
    alerts::report(app, outcome);
    true
}
