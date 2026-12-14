//! #18106: only a successful Elliptical Marquee gesture whose final result is empty warns.
//! Most fixtures use positive-size ellipses clipped entirely off-canvas, so they hold whatever the
//! tiny-ellipse geometry does; `on_canvas_one_pixel_drags_warn` covers the measured 1-px drags (#18105).

use craft::behavior::geometry::SelectionOperation;
use craft::behavior::kurbo::{Point, Rect};
use craft::imaging::ui::select::SelectionShape;
use craft::ui::dialog::{StackDialog as _, StandardPrompt};
use egui::{Key, Modifiers};
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::shortcut_dispatch::tests::{app_harness, tap};
use crate::state::Tool;

const PREF: &str = "ellipseMarquee.noPixelsSelected";

fn app(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 64, "depth": depth})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::EllipseMarquee;
    // The image Contextual Task Bar hangs below the 64×64 document and would take the off-document presses.
    app.ui.panels.context_task_bar = false;
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [32.0, 32.0];
    app.ui.views[0].clear_pending();
    app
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

/// Cross the drag threshold before returning to the tiny final bounds: this is a genuine
/// pointer gesture, not a click, a direct commit call, or an automation selection.
fn drag_from(app: &mut PhotocraftApp, origin: f64, width: f64, height: f64, mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: origin, y: origin, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: origin + 15.0, y: origin + 15.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: origin + width, y: origin + height, pressure: 1.0 }, mods);
    assert_eq!(alerts(app), 0, "the warning waits for release");
    tool_event(app, ToolEvent::Up { x: origin + width, y: origin + height }, mods);
}

fn drag(app: &mut PhotocraftApp, width: f64, height: f64, mods: Modifiers) {
    drag_from(app, 20.1, width, height, mods);
}

/// At 100% zoom this point is inside the canvas body but outside the 64×64 document.
/// The actual select.rect command commits positive bounds and clips them to an empty mask
/// even before the independent one-pixel geometry correction.
fn empty_drag(app: &mut PhotocraftApp, width: f64, height: f64, mods: Modifiers) {
    crate::canvas::testing::shown(app);
    let view = crate::canvas::testing::view(app).unwrap();
    for at in [Point::new(100.1, 100.1), Point::new(115.1, 115.1), Point::new(100.1 + width, 100.1 + height)] {
        assert!(view.rect.contains(view.to_screen(at)), "off-document input remains inside the actual canvas body");
    }
    drag_from(app, 100.1, width, height, mods);
    assert!(!app.ui.status_error, "the gesture's command succeeded: {}", app.ui.status);
    let (command, params) = app.session.journal.last().unwrap();
    assert_eq!(command, "select.rect", "a genuine committed ellipse, not a Deselect click");
    assert_eq!(params["ellipse"], true);
    assert!(params["width"].as_i64().is_some_and(|v| v > 0) && params["height"].as_i64().is_some_and(|v| v > 0));
    assert!(params["x"].as_i64().is_some_and(|v| v >= 64) && params["y"].as_i64().is_some_and(|v| v >= 64));
}

#[test]
fn empty_ellipse_drags_warn_once_and_keep_one_history_state() {
    for depth in [8, 16] {
        for anti_alias in [false, true] {
            for feather in [0.0, 3.0] {
                for (width, height) in [(1.0, 1.0), (1.0, 4.0), (4.0, 1.0)] {
                    let mut app = app(depth);
                    app.ui.tool_options.anti_alias = anti_alias;
                    app.ui.tool_options.feather = feather;
                    let before = history(&app).0;
                    empty_drag(&mut app, width, height, Modifiers::NONE);
                    assert!(no_selection(&app), "clipped {width}x{height}, AA={anti_alias}, feather={feather}, depth={depth}");
                    assert_eq!(alerts(&app), 1, "one warning after the empty commit");
                    assert_eq!(history(&app), (before + 1, Some("Elliptical Marquee".into())));
                    crate::canvas::testing::frame(&mut app);
                    assert_eq!(alerts(&app), 1, "another frame does not reopen it");
                }
            }
        }
    }
}

#[test]
fn on_canvas_one_pixel_drags_warn() {
    for anti_alias in [false, true] {
        for (width, height) in [(0.8, 0.8), (0.8, 3.0), (3.0, 0.8)] {
            let mut app = app(8);
            app.ui.tool_options.anti_alias = anti_alias;
            let before = history(&app).0;
            drag(&mut app, width, height, Modifiers::NONE);
            let (command, params) = app.session.journal.last().unwrap();
            assert_eq!(command, "select.rect");
            assert!(params["x"].as_i64().is_some_and(|x| x < 64), "the ellipse lies on the canvas");
            assert!(params["width"] == 1 || params["height"] == 1, "a 1-px ellipse: {params}");
            assert!(no_selection(&app), "{width}x{height}, AA={anti_alias}");
            assert_eq!(alerts(&app), 1, "{width}x{height}, AA={anti_alias}");
            assert_eq!(history(&app), (before + 1, Some("Elliptical Marquee".into())));
        }
    }
}

#[test]
fn warning_text_and_checkbox_are_accessible_and_enter_keeps_the_committed_history() {
    let mut app = app(8);
    let before = history(&app).0;
    empty_drag(&mut app, 1.0, 4.0, Modifiers::NONE);
    let fields = app.framework.dialogs.get::<StandardPrompt>().and_then(|p| p.json_fields()).unwrap();
    assert_eq!(fields["skip"], json!(false), "Don't show again starts unchecked");
    let mut h = app_harness(app);
    assert!(h.query_by_label_contains("No pixels are selected.").is_some(), "message in accessibility tree");
    assert!(h.query_by_label("Don't show again").is_some(), "checkbox in accessibility tree");
    assert!(h.query_by_label("OK").is_some(), "default action in accessibility tree");
    tap(&mut h, Key::Enter, Modifiers::NONE);
    assert_eq!(alerts(h.state()), 0, "Enter answers OK");
    assert!(no_selection(h.state()));
    assert_eq!(history(h.state()), (before + 1, Some("Elliptical Marquee".into())), "OK adds no history");
}

#[test]
fn dismissal_is_independent_from_other_no_pixels_warnings() {
    for (key, warned) in [(PREF, false), (crate::tools::retouch_ui::CAM_NO_PIXELS_PREF, true)] {
        let mut app = app(8);
        app.session.edit_prefs(|prefs| prefs.dialogs.insert(key.into(), json!({"skip": true})));
        let before = history(&app).0;
        empty_drag(&mut app, 1.0, 4.0, Modifiers::NONE);
        assert_eq!(alerts(&app) != 0, warned, "dismissed {key}");
        assert!(no_selection(&app));
        assert_eq!(history(&app).0, before + 1);
    }
}

#[test]
fn reset_warning_dialogs_restores_the_independent_ellipse_preference() {
    let mut app = app(8);
    app.session.edit_prefs(|prefs| prefs.dialogs.insert(PREF.into(), json!({"skip": true})));
    app.run(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    assert!(!crate::dialogs::alerts::dismissed(&app, PREF));
    assert_eq!(app.session.prefs().dialogs[PREF][photocraft_engine::prefs::WARNING_DIALOG_RESTORED], true);
}

#[test]
fn clicks_nonempty_results_and_other_tools_keep_their_behavior() {
    let mut click = app(8);
    let before = history(&click);
    crate::canvas::testing::click(&mut click, [20.1, 20.1], Modifiers::NONE);
    assert_eq!(alerts(&click), 0);
    assert_eq!(history(&click), before, "a click is not a committed ellipse drag");

    for tool in [Tool::EllipseMarquee, Tool::RectMarquee, Tool::Lasso] {
        let mut app = app(8);
        app.ui.tool = tool;
        drag(&mut app, 12.0, 12.0, Modifiers::NONE);
        assert_eq!(alerts(&app), 0, "{tool:?}: nonempty/other tool");
    }

    let mut add = app(8);
    add.run("select.rect", json!({"x": 2, "y": 2, "width": 4, "height": 4})).unwrap();
    empty_drag(&mut add, 1.0, 4.0, Modifiers::SHIFT);
    assert!(!no_selection(&add), "adding an empty ellipse preserves the old selection");
    assert_eq!(alerts(&add), 0, "the actual combined result is nonempty");
}

#[test]
fn scripted_empty_ellipse_reports_the_result_without_opening_a_warning() {
    let mut app = app(8);
    let reply = app.run("select.rect", json!({"x": 100, "y": 100, "width": 1, "height": 4, "ellipse": true})).unwrap();
    assert!(no_selection(&app), "the positive ellipse is clipped off-canvas");
    assert_eq!(alerts(&app), 0, "automation never opens the gesture warning");
    assert_eq!(reply["noPixels"], true, "automation reports the empty result");
}

/// A feathered Add keeps the old selection's pixels past the canvas; with nothing left inside the
/// document the empty ellipse is still reported.
#[test]
fn a_feathered_empty_ellipse_over_an_off_canvas_selection_reports_no_pixels() {
    let mut app = app(8);
    app.session
        .edit("Off canvas", |doc, _| {
            let mut mask = photocraft_raster::Surface::new(photocraft_color::PixelFormat::GRAY8);
            mask.fill_rect(photocraft_geom::Rect::from_xywh(200, 200, 20, 20), &[1.0]);
            doc.selection = Some(mask);
            Ok(())
        })
        .unwrap();
    let reply = app.run("select.rect", json!({"x": 100, "y": 100, "width": 1, "height": 4, "ellipse": true, "mode": "add", "feather": 2})).unwrap();
    assert_eq!(reply["noPixels"], true, "nothing inside the canvas is selected");
}

#[test]
fn reply_metadata_is_limited_to_empty_ellipse_results() {
    for (ellipse, outside, empty_reply) in [(false, false, false), (false, true, false), (true, false, false), (true, true, true)] {
        let mut app = app(8);
        let x = if outside { 100 } else { 20 };
        let reply = app.run("select.rect", json!({"x": x, "y": 20, "width": 8, "height": 8, "ellipse": ellipse})).unwrap();
        assert_eq!(no_selection(&app), outside);
        if empty_reply {
            assert_eq!(reply["noPixels"], true);
        } else {
            assert!(reply.is_null(), "nonempty ellipses and rectangular selections keep their reply");
        }
        assert_eq!(alerts(&app), 0, "automation stays non-modal");
    }
}

#[test]
fn a_failed_commit_does_not_open_an_empty_selection_warning() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    super::run_commit(&mut app, Tool::EllipseMarquee, SelectionShape::Ellipse(Rect::new(20.0, 20.0, 21.0, 24.0)), SelectionOperation::New);
    assert!(app.ui.status_error, "the command failed without a document");
    assert_eq!(alerts(&app), 0, "an error is not a successful empty drag result");
}
