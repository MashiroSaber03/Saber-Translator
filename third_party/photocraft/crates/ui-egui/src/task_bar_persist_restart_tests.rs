//! #19762: hiding and pinning the contextual task bar survive a restart, as the rest of the remembered layout does,
//! and only while Remember Workspace Changes is on.

use photocraft_engine::prefs::SavedPrefsExt;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::TaskBarPlace;

/// An app with Remember Workspace Changes `remember`, which has remembered its layout once, as a launch that changed
/// a panel would have.
fn app(remember: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.prefs.edit(|p| p.workspace.remember_workspace_changes = remember);
    crate::dock::persist(&mut app);
    app
}

/// Quits `app` and launches a new one from the preferences it leaves.
fn restart(mut app: Box<PhotocraftApp>) -> Box<PhotocraftApp> {
    crate::tool_memory::save_on_exit(&mut app).unwrap();
    let remember = app.session.prefs().workspace.remember_workspace_changes;
    let mut session = photocraft_engine::Session::new();
    session.load_prefs_json(&app.session.prefs_to_json()).unwrap();
    session.prefs.edit(|p| p.workspace.remember_workspace_changes = remember);
    let mut next = PhotocraftApp::new(session, crate::Services::default());
    crate::dock::restore(&mut next);
    next
}

fn hide_bar(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, "window.panel.contextualTaskBar", json!({"on": false})).unwrap();
    assert!(!app.ui.panels.context_task_bar);
}

fn pinned_at(at: [f32; 2]) -> TaskBarPlace {
    let mut place = TaskBarPlace::default();
    place.pinned = true;
    place.at = Some(at);
    place
}

#[test]
fn a_hidden_bar_stays_hidden_after_a_restart() {
    let mut a = app(true);
    hide_bar(&mut a);
    let b = restart(a);
    assert!(!b.ui.panels.context_task_bar, "the bar is still hidden");
}

#[test]
fn a_pinned_bar_keeps_its_place_and_a_reset_one_is_automatic_after_a_restart() {
    let mut a = app(true);
    a.ui.panels.task_bar = pinned_at([60.0, 40.0]);
    let mut b = restart(a);
    assert_eq!(b.ui.panels.task_bar, pinned_at([60.0, 40.0]), "pinned at the same place");

    b.ui.panels.task_bar = TaskBarPlace::default();
    let c = restart(b);
    assert_eq!(c.ui.panels.task_bar, TaskBarPlace::default(), "a reset bar comes back to automatic placement");
}

#[test]
fn hidden_and_pinned_together_survive_and_showing_returns_to_the_pin() {
    let mut a = app(true);
    a.ui.panels.task_bar = pinned_at([60.0, 40.0]);
    hide_bar(&mut a);
    let mut b = restart(a);
    assert!(!b.ui.panels.context_task_bar);
    let ctx = b.ctx().clone();
    crate::menus::invoke(&mut b, &ctx, "window.panel.contextualTaskBar", json!({"on": true})).unwrap();
    assert!(b.ui.panels.context_task_bar);
    assert_eq!(b.ui.panels.task_bar, pinned_at([60.0, 40.0]), "shown again at the pinned place");
}

#[test]
fn with_remember_workspace_changes_off_the_bar_follows_the_layout_and_is_not_kept() {
    let mut a = app(false);
    a.ui.panels.task_bar = pinned_at([60.0, 40.0]);
    hide_bar(&mut a);
    let b = restart(a);
    assert!(b.ui.panels.context_task_bar, "the bar shows again, as the layout comes back as the default");
    assert_eq!(b.ui.panels.task_bar, TaskBarPlace::default());
}

#[test]
fn quitting_saves_only_the_bar_not_the_other_chrome() {
    // The options bar's flag is kept by its own saves; quitting does not start saving it.
    let mut a = app(true);
    let saved_options_bar = a.session.prefs().panel_layout["panels"]["options_bar"].clone();
    a.ui.panels.options_bar = !a.ui.panels.options_bar;
    hide_bar(&mut a);
    crate::tool_memory::save_on_exit(&mut a).unwrap();
    let panels = &a.session.prefs().panel_layout["panels"];
    assert_eq!(panels["context_task_bar"], json!(false), "the bar's state is saved");
    assert_eq!(panels["options_bar"], saved_options_bar, "the options bar's saved flag is unchanged");
}

#[test]
fn quitting_with_no_layout_remembered_and_an_untouched_bar_remembers_nothing() {
    // Remembering the whole layout here would keep today's default workspace on every later launch.
    let mut a = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    a.session.prefs.edit(|p| p.workspace.remember_workspace_changes = true);
    let before = a.session.prefs().panel_layout.clone();
    assert!(before.get("panels").is_none(), "no layout is remembered yet");
    crate::tool_memory::save_on_exit(&mut a).unwrap();
    assert_eq!(a.session.prefs().panel_layout, before, "nothing about the layout is remembered");

    // A hidden bar is remembered all the same.
    hide_bar(&mut a);
    let b = restart(a);
    assert!(!b.ui.panels.context_task_bar, "the hidden bar is remembered");
}
