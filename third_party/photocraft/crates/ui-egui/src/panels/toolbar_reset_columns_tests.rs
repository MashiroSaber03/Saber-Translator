//! #13045: Reset Workspace puts the toolbar back to one column; choosing a built-in workspace keeps the toolbar's
//! current column count, and a saved workspace keeps its own.

use craft::behavior::dock::Action;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::registry::TOOLBAR;

/// The steps of the toolbar's column: its width in tool columns.
fn toolbar_columns(app: &PhotocraftApp) -> Option<u16> {
    let layout = app.ui.docking.layout();
    layout.place(&TOOLBAR.to_owned()).and_then(|place| layout.column(&place)).and_then(|column| column.steps)
}

fn set_toolbar_columns(app: &mut PhotocraftApp, steps: u16) {
    crate::panel_docking::apply(app, vec![Action::set_column_steps(TOOLBAR.to_owned(), steps)]).expect("the toolbar's column takes the width");
    assert_eq!(toolbar_columns(app), Some(steps));
}

fn run(app: &mut PhotocraftApp, id: &str) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, json!({})).unwrap_or_else(|error| panic!("{id}: {error}"));
}

#[test]
fn reset_workspace_puts_the_toolbar_back_to_one_column() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    set_toolbar_columns(&mut app, 2);
    run(&mut app, "workspace.reset");
    assert_eq!(toolbar_columns(&app), Some(1), "Reset Essentials");

    run(&mut app, "window.workspace.photography");
    set_toolbar_columns(&mut app, 2);
    // The menu's old id runs the same reset.
    run(&mut app, "window.workspace.resetWorkspace");
    assert_eq!(toolbar_columns(&app), Some(1), "Reset Photography");
}

#[test]
fn choosing_a_workspace_keeps_the_toolbar_columns() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    set_toolbar_columns(&mut app, 2);
    run(&mut app, "window.workspace.photography");
    assert_eq!(toolbar_columns(&app), Some(2), "Essentials › Photography");
    run(&mut app, "window.workspace.essentials");
    run(&mut app, "window.workspace.essentials");
    assert_eq!(toolbar_columns(&app), Some(2), "Essentials, chosen again while active");

    // A saved workspace is not measured in the reference application: it keeps the layout it was left with.
    set_toolbar_columns(&mut app, 1);
    let saved = crate::workspace_ui::save(&mut app, "One column").expect("the workspace saves");
    run(&mut app, "window.workspace.essentials");
    set_toolbar_columns(&mut app, 2);
    crate::workspace_ui::select(&mut app, &saved).expect("the saved workspace is chosen");
    assert_eq!(toolbar_columns(&app), Some(1), "the saved workspace keeps its own toolbar");
}
