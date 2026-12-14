//! #11781: a Magic Wand click that leaves nothing selected warns "No pixels are selected." with OK and
//! "Don't show again"; clicks that select something don't, and `select.magicWand` still just reports the result.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::tools::selection::WAND_NO_PIXELS_PREF;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// Two separate red areas (red 1 at 20–60, red 2 at 120–160) on a white background, with the Magic Wand.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    for x in [20, 120] {
        app.run("select.rect", json!({"x": x, "y": 20, "width": 40, "height": 40})).unwrap();
        app.run("edit.fill", json!({"color": "#dd2222"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::MagicWand;
    app
}

fn click(app: &mut PhotocraftApp, x: f64, mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y: 40.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x, y: 40.0 }, mods);
}

/// The number of open alerts: the wand opens no other, so any alert is the "No pixels are selected." one.
fn alerts(app: &PhotocraftApp) -> usize {
    crate::dialogs::alerts::alerts(app).len()
}

fn selected(app: &PhotocraftApp) -> bool {
    app.session.active().unwrap().doc.selection.is_some()
}

#[test]
fn subtracting_everything_warns_and_leaves_nothing_selected() {
    let mut app = app();
    click(&mut app, 40.0, Modifiers::NONE);
    assert!(selected(&app) && alerts(&app) == 0, "red 1 selected, no warning");
    click(&mut app, 40.0, Modifiers::ALT);
    assert_eq!(alerts(&app), 1);
    assert!(!selected(&app));
}

#[test]
fn intersecting_with_no_overlap_warns_and_leaves_nothing_selected() {
    let mut app = app();
    click(&mut app, 40.0, Modifiers::NONE);
    click(&mut app, 140.0, Modifiers::SHIFT | Modifiers::ALT);
    assert_eq!(alerts(&app), 1);
    assert!(!selected(&app));
}

#[test]
fn clicks_that_select_something_dont_warn() {
    let mut app = app();
    click(&mut app, 40.0, Modifiers::NONE);
    click(&mut app, 140.0, Modifiers::SHIFT);
    assert!(selected(&app) && alerts(&app) == 0, "add");
    click(&mut app, 140.0, Modifiers::ALT);
    assert!(selected(&app) && alerts(&app) == 0, "subtract part");
    click(&mut app, 40.0, Modifiers::SHIFT | Modifiers::ALT);
    assert!(selected(&app) && alerts(&app) == 0, "intersect with an overlap");
}

#[test]
fn the_command_reports_the_empty_result_without_a_dialog() {
    let mut app = app();
    app.run("select.magicWand", json!({"x": 40, "y": 40})).unwrap();
    let r = app.run("select.magicWand", json!({"x": 40, "y": 40, "mode": "subtract"})).unwrap();
    assert_eq!(r["selected"], json!(false));
    assert_eq!(alerts(&app), 0);
}

#[test]
fn subtract_or_intersect_with_nothing_selected_selects_without_warning() {
    // (options-bar mode: 2 Subtract, 3 Intersect; held keys)
    for (bar, mods) in [(2, Modifiers::NONE), (3, Modifiers::NONE), (0, Modifiers::ALT), (0, Modifiers::SHIFT | Modifiers::ALT)] {
        let mut app = app();
        app.ui.set_selection_mode(bar);
        click(&mut app, 40.0, mods);
        assert!(selected(&app), "bar {bar}, {mods:?}: a new selection, as in the reference");
        assert_eq!(alerts(&app), 0, "bar {bar}, {mods:?}");
    }
}

#[test]
fn a_second_empty_result_while_the_warning_is_open_adds_no_second_one() {
    let mut app = app();
    click(&mut app, 40.0, Modifiers::NONE);
    click(&mut app, 40.0, Modifiers::ALT);
    app.run("select.magicWand", json!({"x": 40, "y": 40})).unwrap();
    click(&mut app, 40.0, Modifiers::ALT);
    assert_eq!(alerts(&app), 1);
}

#[test]
fn dont_show_again_silences_the_warning() {
    let mut app = app();
    crate::dialogs::alerts::remember_skip(&mut app, WAND_NO_PIXELS_PREF);
    click(&mut app, 40.0, Modifiers::NONE);
    click(&mut app, 40.0, Modifiers::ALT);
    assert_eq!(alerts(&app), 0);
    assert!(!selected(&app));
}
