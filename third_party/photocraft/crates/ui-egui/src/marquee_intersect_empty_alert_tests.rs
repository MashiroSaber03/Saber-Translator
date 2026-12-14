//! #18125: a Rectangular Marquee intersect drag that leaves nothing of the selection warns "No pixels are
//! selected." with "Don't show again"; the selection is removed as before, and `select.rect` reports the
//! empty result without opening a dialog.

use egui::Modifiers;
use serde_json::json;

use super::RECT_MARQUEE_NO_PIXELS_PREF as PREF;
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const INTERSECT: Modifiers = Modifiers { alt: true, shift: true, ..Modifiers::NONE };

fn app(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 64, "depth": depth})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::RectMarquee;
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [32.0, 32.0];
    app.ui.views[0].clear_pending();
    app
}

/// A selection in the top-left corner, away from the drags below.
fn select_corner(app: &mut PhotocraftApp) {
    app.run("select.rect", json!({"x": 2, "y": 2, "width": 10, "height": 10})).unwrap();
}

fn history(app: &PhotocraftApp) -> (usize, Option<String>) {
    let history = &app.session.active().unwrap().history;
    (history.past_len(), history.undo_label().map(str::to_owned))
}

fn no_selection(app: &PhotocraftApp) -> bool {
    app.session.active().unwrap().doc.selection.is_none()
}

fn alerts(app: &PhotocraftApp) -> usize {
    crate::dialogs::alerts::alerts(app).len()
}

/// A real pointer drag from `from` to `to` with `mods` held from the press; the committed `select.rect` mode.
fn drag(app: &mut PhotocraftApp, from: f64, to: f64, mods: Modifiers) -> String {
    crate::canvas::testing::shown(app);
    tool_event(app, ToolEvent::Down { x: from, y: from, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: (from + to) / 2.0, y: (from + to) / 2.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: to, y: to, pressure: 1.0 }, mods);
    assert_eq!(alerts(app), 0, "the warning waits for release");
    tool_event(app, ToolEvent::Up { x: to, y: to }, mods);
    assert!(!app.ui.status_error, "the gesture's command succeeded: {}", app.ui.status);
    let (command, params) = app.session.journal.last().unwrap();
    assert_eq!(command, "select.rect", "a committed marquee drag");
    params["mode"].as_str().unwrap_or_default().to_owned()
}

#[test]
fn an_intersect_drag_that_misses_the_selection_warns_once_and_removes_it() {
    for depth in [8, 16] {
        for feather in [0.0, 3.0] {
            let mut app = app(depth);
            app.ui.tool_options.feather = feather;
            select_corner(&mut app);
            let before = history(&app).0;
            assert_eq!(drag(&mut app, 30.1, 50.1, INTERSECT), "intersect", "Shift+Alt intersects");
            assert!(no_selection(&app), "the selection is removed (depth {depth}, feather {feather})");
            assert_eq!(alerts(&app), 1, "one warning after the empty commit (depth {depth}, feather {feather})");
            assert_eq!(history(&app), (before + 1, Some("Rectangular Marquee".into())), "one History state as before");
            crate::canvas::testing::frame(&mut app);
            assert_eq!(alerts(&app), 1, "another frame does not reopen it");
        }
    }
}

#[test]
fn dont_show_again_is_honoured_on_later_drags() {
    let mut app = app(8);
    app.session.edit_prefs(|prefs| prefs.dialogs.insert(PREF.into(), json!({"skip": true})));
    select_corner(&mut app);
    assert_eq!(drag(&mut app, 30.1, 50.1, INTERSECT), "intersect");
    assert!(no_selection(&app), "the selection is still removed");
    assert_eq!(alerts(&app), 0, "a dismissed warning stays closed");
}

#[test]
fn reset_warning_dialogs_restores_the_preference() {
    let mut app = app(8);
    app.session.edit_prefs(|prefs| prefs.dialogs.insert(PREF.into(), json!({"skip": true})));
    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    assert!(!crate::dialogs::alerts::dismissed(&app, PREF));
}

#[test]
fn an_overlapping_intersect_or_one_without_a_selection_stays_quiet() {
    let mut overlap = app(8);
    select_corner(&mut overlap);
    assert_eq!(drag(&mut overlap, 6.1, 30.1, INTERSECT), "intersect");
    assert!(!no_selection(&overlap), "the overlap stays selected");
    assert_eq!(alerts(&overlap), 0, "a nonempty result does not warn");

    // Not measured: with nothing to intersect the drag keeps today's behaviour and no warning.
    let mut none = app(8);
    let mode = drag(&mut none, 30.1, 50.1, INTERSECT);
    assert_eq!(alerts(&none), 0, "no selection to intersect ({mode}), no warning");
}

#[test]
fn scripted_intersect_reports_the_empty_result_without_a_dialog() {
    for (x, empty) in [(30, true), (6, false)] {
        let mut app = app(8);
        select_corner(&mut app);
        let reply = app.run("select.rect", json!({"x": x, "y": x, "width": 20, "height": 20, "mode": "intersect"})).unwrap();
        assert_eq!(no_selection(&app), empty);
        assert_eq!(alerts(&app), 0, "automation never opens the gesture warning");
        if empty {
            assert_eq!(reply["noPixels"], true, "the reply names the empty result");
        } else {
            assert!(reply.is_null(), "a nonempty intersect keeps its reply");
        }
    }
}
