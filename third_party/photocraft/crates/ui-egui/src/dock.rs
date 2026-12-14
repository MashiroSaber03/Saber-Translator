//! The remembered workspace: what `prefs.panelLayout` and a saved workspace hold, the chrome flags (`panels`) and the
//! dock's workspace (`docking`), and loading one back.
//!
//! The layout is saved when it changes: `panel_docking::apply`, the one path of every change (the dock pass's
//! included), calls [`persist`] while Remember Workspace Changes is on. The arrangement itself is `app.ui.docking`
//! (`panel_docking`); a save from before the workspace migrates once when it loads.

use serde_json::Value;

use crate::PhotocraftApp;
use crate::state::Panels;

/// What a saved layout holds: the chrome flags and the workspace.
pub fn snapshot(app: &PhotocraftApp) -> Value {
    crate::panel_docking::snapshot(app)
}

/// Remembers the layout in the preferences while Remember Workspace Changes is on, when it differs from the one
/// remembered.
pub fn persist(app: &mut PhotocraftApp) {
    if !app.session.prefs().workspace.remember_workspace_changes {
        return;
    }
    let now = snapshot(app);
    if app.session.prefs().panel_layout != now {
        app.session.prefs.remember(|prefs| prefs.panel_layout = now);
    }
}

/// Remembers the contextual task bar's two states, hidden and its place (pinned or not), in the remembered layout
/// while Remember Workspace Changes is on, as [`persist`] does for the rest of the layout (#19762). Hiding, pinning
/// and resetting the bar change no dock layout, so nothing saved them; the app calls this when it quits. Only those
/// two fields change: the rest of the remembered layout stays as its own saves left it. With no layout remembered
/// yet, a bar that is shown at automatic placement needs nothing saved, and nothing is: remembering the whole layout
/// then would keep the default workspace as it is now. Otherwise the whole layout is remembered, since a launch reads
/// the chrome flags only as a whole.
pub fn persist_task_bar(app: &mut PhotocraftApp) {
    if !app.session.prefs().workspace.remember_workspace_changes {
        return;
    }
    let mut saved = app.session.prefs().panel_layout.clone();
    match saved.get_mut("panels").and_then(Value::as_object_mut) {
        Some(panels) => {
            panels.insert("context_task_bar".into(), Value::Bool(app.ui.panels.context_task_bar));
            match serde_json::to_value(app.ui.panels.task_bar) {
                Ok(place) => {
                    panels.insert("task_bar".into(), place);
                }
                Err(err) => log::warn!("Preferences: could not save the task bar's place: {err}"),
            }
        }
        None if app.ui.panels.context_task_bar && app.ui.panels.task_bar == crate::state::TaskBarPlace::default() => return,
        None => saved = snapshot(app),
    }
    if app.session.prefs().panel_layout != saved {
        app.session.prefs.remember(|prefs| prefs.panel_layout = saved);
    }
}

/// Restores the remembered layout at launch. Unreadable parts keep their defaults.
pub fn restore(app: &mut PhotocraftApp) {
    if !app.session.prefs().workspace.remember_workspace_changes {
        return;
    }
    if app.session.prefs().panel_layout.is_null() {
        return;
    }
    let saved = app.session.prefs().panel_layout.clone();
    // Brush Settings is a transient window: a remembered workspace does not open it on a fresh launch, especially
    // with no document. A workspace switch keeps it as the workspace saved it.
    crate::panel_docking::load_at_launch(app, &saved);
    apply_panels(app, &saved);
}

/// Applies a saved layout (a workspace or `panelLayout`): its workspace, and its chrome flags when they read.
pub fn apply(app: &mut PhotocraftApp, v: &Value) {
    crate::panel_docking::load(app, v);
    apply_panels(app, v);
}

/// Applies the chrome flags of a saved layout, when they read.
fn apply_panels(app: &mut PhotocraftApp, v: &Value) {
    if let Some(saved) = v.get("panels")
        && let Ok(mut panels) = serde_json::from_value::<Panels>(saved.clone())
    {
        // The embedding host owns this flag, including for layouts that serialize it.
        panels.menu_bar = app.ui.panels.menu_bar;
        app.ui.panels = panels;
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "task_bar_persist_restart_tests.rs"]
mod task_bar_persist_restart_tests;
