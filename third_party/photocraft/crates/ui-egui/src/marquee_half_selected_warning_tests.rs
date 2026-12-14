//! #18107: inspect the final nonempty selection, not the drag dimensions or feather option.

use std::sync::Arc;

use craft::behavior::geometry::SelectionOperation;
use craft::behavior::kurbo::Rect;
use craft::imaging::ui::select::SelectionShape;
use craft::ui::dialog::{HostedAlert, StandardPrompt};
use egui::{Key, Modifiers};
use egui_kittest::kittest::Queryable;
use photocraft_color::PixelFormat;
use photocraft_raster::Surface;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::shortcut_dispatch::tests::{app_harness, tap};
use crate::state::Tool;

const MESSAGE: &str = "No pixels are more than 50% selected. The selection edges will not be visible.";

fn app(depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 64, "depth": depth})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::EllipseMarquee;
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    app.ui.views[0].zoom = 1.0;
    app.ui.views[0].center = [32.0, 32.0];
    app.ui.views[0].clear_pending();
    app
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn warning(app: &PhotocraftApp) -> bool {
    app.framework.dialogs.get::<HostedAlert>().is_some()
}

fn mask(app: &PhotocraftApp) -> Vec<f32> {
    let doc = &app.session.active().unwrap().doc;
    doc.selection.as_ref().unwrap().read_region(doc.bounds())
}

fn max_level(app: &PhotocraftApp) -> u8 {
    mask(app).into_iter().map(|v| (v * 255.0).round() as u8).max().unwrap_or(0)
}

fn drag(app: &mut PhotocraftApp, size: f64) {
    let mods = Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: 8.0, y: 8.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: 24.0, y: 24.0, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Move { x: 8.0 + size, y: 8.0 + size, pressure: 1.0 }, mods);
    assert!(!warning(app), "wait for the completed gesture");
    tool_event(app, ToolEvent::Up { x: 8.0 + size, y: 8.0 + size }, mods);
}

#[test]
fn soft_nonempty_ellipse_drags_warn_and_keep_one_history_state() {
    for depth in [8, 16] {
        for anti_alias in [false, true] {
            for size in [2.0, 4.0] {
                let mut app = app(depth);
                app.ui.tool_options.anti_alias = anti_alias;
                app.ui.tool_options.feather = 2.0;
                let before = steps(&app);
                drag(&mut app, size);
                assert!((1..128).contains(&max_level(&app)), "actual soft mask, size={size}, depth={depth}, AA={anti_alias}");
                assert!(warning(&app));
                assert!(app.framework.dialogs.get::<StandardPrompt>().is_none(), "plain OK alert, no suppression checkbox");
                assert_eq!(steps(&app), before + 1);
                assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Elliptical Marquee"));
            }
        }
    }
}

#[test]
fn stronger_final_masks_do_not_warn() {
    for (size, feather) in [(8.0, 2.0), (2.0, 0.0)] {
        let mut app = app(8);
        app.ui.tool_options.feather = feather;
        drag(&mut app, size);
        assert!(max_level(&app) >= 128);
        assert!(!warning(&app));
    }
}

#[test]
fn the_actual_final_mask_uses_the_inclusive_128_threshold() {
    for level in [0u8, 1, 127, 128, 255] {
        let mut app = app(8);
        let mut selection = Surface::new(PixelFormat::GRAY8);
        selection.write_pixel(3, 3, &[f32::from(level) / 255.0]);
        Arc::make_mut(app.session.active_mut().unwrap().doc_mut()).selection = Some(selection);
        // Add an entirely clipped shape: only the existing final mask controls the result.
        // This also catches a query restricted to the newly drawn region.
        super::run_commit(&mut app, Tool::EllipseMarquee, SelectionShape::Ellipse(Rect::new(100.0, 100.0, 108.0, 108.0)), SelectionOperation::Add);
        assert_eq!(warning(&app), (1..128).contains(&level), "level={level}");
    }
}

#[test]
fn default_pixels_and_outside_canvas_high_samples_are_handled() {
    for (default, outside_high, warned) in [(0u8, true, true), (1, false, true), (127, false, true), (128, false, false)] {
        let mut app = app(8);
        let mut selection = Surface::with_default(PixelFormat::GRAY8, &[f32::from(default) / 255.0]);
        if outside_high {
            selection.write_pixel(3, 3, &[127.0 / 255.0]);
            selection.write_pixel(200, 200, &[1.0]);
        }
        Arc::make_mut(app.session.active_mut().unwrap().doc_mut()).selection = Some(selection);
        super::run_commit(&mut app, Tool::EllipseMarquee, SelectionShape::Ellipse(Rect::new(100.0, 100.0, 108.0, 108.0)), SelectionOperation::Add);
        assert_eq!(warning(&app), warned, "default={default}, outside={outside_high}");
    }
}

#[test]
fn ok_is_accessible_and_enter_preserves_the_exact_selection() {
    let mut app = app(8);
    app.ui.tool_options.feather = 2.0;
    let before = steps(&app);
    drag(&mut app, 2.0);
    let selected = mask(&app);
    let mut h = app_harness(app);
    assert!(h.query_by_label_contains(MESSAGE).is_some(), "message in accessibility tree");
    assert!(h.query_by_label("OK").is_some());
    assert!(h.query_by_label("Don't show again").is_none(), "no checkbox");
    tap(&mut h, Key::Enter, Modifiers::NONE);
    assert!(!warning(h.state()), "Enter answers OK");
    assert_eq!(mask(h.state()), selected, "the weak selection survives unchanged");
    assert_eq!(steps(h.state()), before + 1, "OK adds no History state");
}

#[test]
fn automation_reports_the_soft_result_without_a_dialog() {
    for (ellipse, size, feather, weak) in [(true, 2, 2, true), (true, 8, 2, false), (true, 2, 0, false), (false, 2, 2, false)] {
        let mut app = app(8);
        let reply = app.run("select.rect", json!({"x": 8, "y": 8, "width": size, "height": size, "ellipse": ellipse, "feather": feather})).unwrap();
        assert_eq!(reply.get("noPixelsAbove50Percent").and_then(serde_json::Value::as_bool).unwrap_or(false), weak);
        assert!(crate::dialogs::alerts::alerts(&app).is_empty(), "automation is non-modal");
    }
}

#[test]
fn other_tools_and_modify_feather_keep_their_warning_behavior() {
    let mut rect = app(8);
    rect.ui.tool = Tool::RectMarquee;
    rect.ui.tool_options.feather = 2.0;
    drag(&mut rect, 2.0);
    assert!(!warning(&rect), "Rectangular Marquee was not measured");

    let mut app = app(8);
    app.run("select.rect", json!({"x": 8, "y": 8, "width": 2, "height": 2, "ellipse": true})).unwrap();
    app.run("select.modify.feather", json!({"radius": 2})).unwrap();
    assert!((1..128).contains(&max_level(&app)));
    assert!(!warning(&app), "Modify Feather keeps its baseline behavior");
}
