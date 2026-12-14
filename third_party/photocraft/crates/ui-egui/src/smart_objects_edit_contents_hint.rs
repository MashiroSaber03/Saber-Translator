//! #18465: the first Edit Contents of an embedded smart object tells the user, once, that saving the
//! contents document updates the parent document. The contents open at once; the hint is an alert with
//! OK and a "Don't show again" box that is ticked by default. A click in the app shows it. Automation,
//! scripts and recorded actions never do. Reset All Warning Dialogs brings it back.

use photocraft_doc::SmartSource;
use photocraft_engine::prefs::WARNING_DIALOG_RESTORED;
use serde_json::Value;

use crate::PhotocraftApp;
use crate::dialogs::alerts;

/// The command the hint follows.
pub(crate) const COMMAND: &str = "layer.smartObjects.editContents";
/// The dialog preference of the box.
pub(crate) const PREF: &str = "smartObject.editContents.hint";

/// What a run of [`COMMAND`] needs the hint to know before it runs: the open document count and whether a
/// person (not automation, a script or an action step) asked.
pub(crate) fn before(app: &PhotocraftApp, id: &str) -> Option<usize> {
    let by_hand = id == COMMAND && app.run_depth == 0 && !app.automation_input && !app.programmatic_playback && app.session.authorize.is_none();
    by_hand.then(|| app.session.documents().len())
}

/// Shows the hint after `reply` opened a new contents document of an embedded smart object.
pub(crate) fn after(app: &mut PhotocraftApp, documents_before: usize, reply: &Value) {
    if app.session.documents().len() <= documents_before {
        return;
    }
    let Some(index) = reply.get("document").and_then(Value::as_u64) else { return };
    let Some(child) = app.session.documents().get(index as usize).map(|d| d.doc.id) else { return };
    let Some(link) = app.session.smart_links.iter().find(|l| l.child == child).copied() else { return };
    let Some(parent) = app.session.documents().iter().find(|d| d.doc.id == link.parent) else { return };
    let embedded = parent
        .doc
        .layer(link.layer)
        .is_some_and(|layer| matches!(&layer.content, photocraft_doc::LayerContent::Smart(smart) if matches!(smart.source, SmartSource::Embedded { .. })));
    if !embedded {
        return;
    }
    let message = crate::i18n::fmt(tl!("Save this document to apply your changes to the smart object in \"{name}\"."), &[("name", &parent.doc.name)]);
    // The box starts ticked, the way Reset All Warning Dialogs restores one: the prompt reads this mark once.
    if !alerts::dismissed(app, PREF) && !app.session.prefs().dialogs.contains_key(PREF) {
        app.session.edit_prefs(|prefs| prefs.dialogs.insert(PREF.into(), serde_json::json!({ (WARNING_DIALOG_RESTORED): true })));
    }
    let _ = alerts::info_once(app, message, PREF);
}
