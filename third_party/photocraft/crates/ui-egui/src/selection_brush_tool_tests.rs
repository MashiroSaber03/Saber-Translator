//! #20339: the Selection Brush Tool in the shell: the first tool of the lasso slot (letter L), a
//! drag that paints the selection through `select.brush`, Alt subtracting, Shift+click drawing a
//! straight stroke, no right-click menu, and the Bitmap refusal. Reference values measured in the
//! reference application on an 800 x 600 document.

use craft::behavior::CursorBadge;
use craft::keymap::Mods;
use craft::ui::canvas::ContextSource;
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::panels::toolbar::TOOL_SECTIONS;
use crate::shortcut_dispatch::tests::{app_harness, tap};
use crate::state::Tool;

/// An 800 x 600 document with the Selection Brush picked, its brush swapped in as a frame does.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    pick(&mut app);
    app
}

fn pick(app: &mut PhotocraftApp) {
    app.ui.tool = Tool::SelectionBrush;
    crate::paint_mouse::sync_tool_brush(app);
    crate::canvas::testing::open_fitted(app);
}

fn drag(app: &mut PhotocraftApp, from: (f64, f64), to: (f64, f64), mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: from.0, y: from.1, pressure: 1.0 }, mods);
    if from != to {
        tool_event(app, ToolEvent::Move { x: to.0, y: to.1, pressure: 1.0 }, mods);
    }
    tool_event(app, ToolEvent::Up { x: to.0, y: to.1 }, mods);
    app.sync_views();
}

fn at(app: &PhotocraftApp, x: i32, y: i32) -> i32 {
    app.session.active().unwrap().doc.selection.as_ref().map_or(0, |m| (m.sample_channel(x, y, 0) * 255.0).round() as i32)
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// The messages of the open framework alerts.
fn alerts(app: &PhotocraftApp) -> Vec<String> {
    app.framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_string)).collect()
}

#[test]
fn it_is_the_first_tool_of_the_lasso_slot() {
    let lasso = [Tool::SelectionBrush, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso];
    assert!(TOOL_SECTIONS.iter().flat_map(|s| s.iter()).any(|slot| *slot == lasso), "the lasso slot's flyout order");
    let default = photocraft_engine::prefs::DEFAULT_TOOLBAR;
    assert!(default.contains(&["SelectionBrush", "Lasso", "PolygonLasso", "MagneticLasso"].as_slice()), "the engine's default layout");
    assert_eq!(Tool::SelectionBrush.id(), "selectionBrush");
    assert_eq!(Tool::SelectionBrush.label(), "Selection Brush Tool");
    assert_eq!(Tool::SelectionBrush.key(), 'L');
    for name in ["selectionBrush", "SelectionBrush", "Selection Brush Tool"] {
        assert_eq!(Tool::from_name(name), Some(Tool::SelectionBrush), "{name}");
    }
    assert_eq!(crate::icons::tool_icon(Tool::SelectionBrush), craft::behavior::IconId::new("selection-brush"), "its own icon");
}

#[test]
fn l_picks_it_and_shift_l_cycles_the_four_tools() {
    let mut doc = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    doc.run("file.new", json!({"width": 20, "height": 10})).unwrap();
    let mut h: Harness<'static, Box<PhotocraftApp>> = app_harness(doc);
    h.state_mut().ui.tool = Tool::Hand;
    tap(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(h.state().ui.tool, Tool::SelectionBrush, "L on a fresh profile");
    let mut seen = Vec::new();
    for _ in 0..4 {
        tap(&mut h, Key::L, Modifiers::SHIFT);
        seen.push(h.state().ui.tool);
    }
    assert_eq!(seen, [Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso, Tool::SelectionBrush]);
}

#[test]
fn it_starts_with_its_own_200_px_hard_tip() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 100})).unwrap();
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.session.tools.brush.size = 13.0;
    app.session.tools.brush.hardness = 0.2;
    pick(&mut app);
    let b = &app.session.tools.brush;
    assert_eq!((b.size, b.hardness), (200.0, 1.0), "not the Brush tool's tip");
}

#[test]
fn a_drag_commits_one_selection_brush_step_on_release() {
    let mut app = app();
    app.session.tools.brush.size = 100.0;
    let before = steps(&app);
    drag(&mut app, (200.0, 300.0), (600.0, 300.0), Modifiers::NONE);
    assert_eq!(steps(&app), before + 1);
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Selection Brush"));
    assert_eq!(app.session.journal.last().map(|(id, _)| id.as_str()), Some("select.brush"));
    assert_eq!(at(&app, 400, 300), 255, "on the stroke");
    assert_eq!(at(&app, 400, 400), 0, "away from it");
    app.run("edit.undo", json!({})).unwrap();
    assert!(app.session.active().unwrap().doc.selection.is_none());
}

#[test]
fn alt_at_the_press_subtracts_and_the_ring_shows_it() {
    let mut app = app();
    app.run("select.all", json!({})).unwrap();
    app.session.tools.brush.size = 100.0;
    drag(&mut app, (200.0, 300.0), (600.0, 300.0), Modifiers::ALT);
    assert_eq!(at(&app, 400, 300), 0, "the stroke is removed");
    assert_eq!(at(&app, 400, 450), 255, "the rest stays selected");
    assert_eq!(app.session.journal.last().unwrap().1["mode"], "subtract");
    // An Alt-click without movement subtracts one dab.
    app.run("select.all", json!({})).unwrap();
    drag(&mut app, (100.0, 100.0), (100.0, 100.0), Modifiers::ALT);
    assert_eq!(at(&app, 100, 100), 0);
    assert_eq!(at(&app, 300, 100), 255);

    let ring = |app: &PhotocraftApp, mods: Mods| crate::canvas::cursor_policy::quick_selection_badge(app, mods);
    assert_eq!(ring(&app, Mods::NONE), Some(CursorBadge::Add), "a plus without Alt");
    assert_eq!(ring(&app, Mods::ALT), Some(CursorBadge::Subtract), "a minus with Alt");
    assert_eq!(ring(&app, Mods::SHIFT), Some(CursorBadge::Add), "Shift doesn't change it");
    app.run("select.deselect", json!({})).unwrap();
    assert_eq!(ring(&app, Mods::ALT), Some(CursorBadge::Subtract), "also without a selection");
}

#[test]
fn shift_click_strokes_a_line_from_the_previous_stroke() {
    let mut app = app();
    // At a zoom whose line ends on the click: at some zooms the last dab is missing (#21592).
    crate::canvas::testing::frame(&mut app);
    let view = &mut app.ui.views[0];
    (view.zoom, view.center) = (0.75, [400.0, 300.0]);
    view.clear_pending();
    crate::canvas::testing::frame(&mut app);
    app.session.tools.brush.size = 100.0;
    // The first Shift+click in a document is a single dab.
    drag(&mut app, (700.0, 100.0), (700.0, 100.0), Modifiers::SHIFT);
    assert_eq!(at(&app, 700, 100), 255);
    assert_eq!(at(&app, 600, 100), 0, "no line");
    app.run("select.deselect", json!({})).unwrap();

    drag(&mut app, (100.0, 550.0), (100.0, 550.0), Modifiers::NONE);
    assert_eq!(at(&app, 300, 550), 0);
    drag(&mut app, (500.0, 550.0), (500.0, 550.0), Modifiers::SHIFT);
    assert!((at(&app, 300, 550) - 255).abs() <= 2, "the line between the clicks");
    let r = app.session.active().unwrap().doc.selection.as_ref().unwrap().content_bounds();
    let want = [49, 498, 552, 600];
    assert!([r.x0, r.y0, r.x1, r.y1].iter().zip(want).all(|(g, w)| (g - w).abs() <= 1), "bounds {r:?}, measured {want:?}");
}

#[test]
fn right_click_opens_nothing() {
    let mut app = app();
    for doc in [[400.0, 300.0], [-20.0, -20.0]] {
        assert_eq!(crate::paint_mouse::context_popup(&mut app, Tool::SelectionBrush, Mods::NONE, doc, ContextSource::Pointer), None, "at {doc:?}");
    }
    app.run("select.all", json!({})).unwrap();
    assert_eq!(crate::paint_mouse::context_popup(&mut app, Tool::SelectionBrush, Mods::NONE, [400.0, 300.0], ContextSource::Pointer), None);
}

#[test]
fn bitmap_alerts_and_selects_nothing() {
    let mut app = app();
    app.run("image.mode.grayscale", json!({})).unwrap();
    app.run("image.mode.bitmap", json!({})).unwrap();
    pick(&mut app);
    let before = steps(&app);
    drag(&mut app, (200.0, 300.0), (400.0, 300.0), Modifiers::NONE);
    assert_eq!(alerts(&app), [photocraft_engine::selection_brush_cmds::BITMAP_REFUSAL]);
    assert!(app.session.active().unwrap().doc.selection.is_none());
    assert_eq!(steps(&app), before);
}

#[test]
fn without_a_document_a_stroke_does_nothing() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    pick(&mut app);
    // No document shows no canvas to press on; a stroke that still arrives changes nothing.
    assert!(crate::retouch_ui::finish_stroke(&mut app, Tool::SelectionBrush, &[[10.0, 10.0, 1.0], [40.0, 10.0, 1.0]], Mods::NONE, false));
    assert!(app.session.active().is_none());
    assert!(!app.session.journal.iter().any(|(id, _)| id == "select.brush"));
}

#[test]
fn a_scripted_drag_commits_the_same_selection_as_a_mouse_drag() {
    let mut mouse = app();
    mouse.session.tools.brush.size = 80.0;
    drag(&mut mouse, (150.0, 200.0), (450.0, 260.0), Modifiers::NONE);
    let area = photocraft_geom::Rect::new(0, 0, 800, 600);
    let want = mouse.session.active().unwrap().doc.selection.as_ref().unwrap().to_interleaved(area);

    let mut doc = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    doc.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    let mut h = app_harness(doc);
    let ctx = h.ctx.clone();
    let (set, _) = crate::control::ControlRequest::new("ui.set", json!({"tool": "selectionBrush"}));
    let _ = crate::control::handle(h.state_mut(), &ctx, &set);
    h.run_steps(2);
    assert_eq!(h.state().ui.tool, Tool::SelectionBrush);
    crate::paint_mouse::sync_tool_brush(h.state_mut());
    h.state_mut().session.tools.brush.size = 80.0;
    let events = json!([{"kind": "down", "x": 150, "y": 200}, {"kind": "move", "x": 450, "y": 260}, {"kind": "up", "x": 450, "y": 260}]);
    let (pointer, _) = crate::control::ControlRequest::new("ui.pointer", json!({"tool": "selectionBrush", "events": events}));
    let _ = crate::control::handle(h.state_mut(), &ctx, &pointer);
    h.run_steps(6);
    let got = h.state().session.active().unwrap().doc.selection.as_ref().expect("a selection").to_interleaved(area);
    // The mouse path maps screen to document pixels, a few millionths of a pixel off the script's
    // whole numbers: edge values may round one unit apart.
    let worst = got.iter().zip(&want).map(|(g, w)| g.abs_diff(*w)).max();
    assert!(got.len() == want.len() && worst <= Some(2), "the scripted drag selects what the mouse drag does (worst {worst:?})");
}
