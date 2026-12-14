//! Where the Tab reveal of Full Screen Mode puts the toolbar and the dock (#16847): the real app window, the real
//! `view.screenMode.fullScreen` command, the real Tab key and the real pointer at the window's edges. The revealed
//! toolbar and dock start below the revealed options bar instead of under it, and the canvas does not move. Every
//! check is relative: the rects the accessibility tree reports, against each other.

use egui::accesskit::Role;
use egui::{Event, Rect, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::theme::AppTheme;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const WINDOW: egui::Vec2 = egui::vec2(1440.0, 900.0);

/// The real app window with one document, every panel on.
fn app_window() -> AppHarness {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300, "name": "reveal layout.png"})).unwrap();
    let theme = AppTheme::pro();
    let mut h = Harness::builder().with_size(WINDOW).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, theme.clone());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default());
        app.save_theme(&theme).unwrap();
        app
    });
    h.run_steps(6);
    h
}

fn request(h: &mut AppHarness, method: &str, params: Value) -> Value {
    let ctx = h.ctx.clone();
    let (request, _reply) = ControlRequest::new(method, params);
    let Reply::Done(reply) = handle(h.state_mut(), &ctx, &request) else { panic!("{method}: expected an immediate reply") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

fn full_screen(h: &mut AppHarness) {
    request(h, "ui.menu.invoke", json!({"id": "view.screenMode.fullScreen"}));
    h.run_steps(4);
    assert_eq!(request(h, "ui.inspect", json!({}))["view"]["screen_mode"], json!("fullScreen"), "the command set Full Screen Mode");
}

fn canvas_rect(h: &mut AppHarness) -> Value {
    let rect = request(h, "ui.inspect", json!({}))["rects"]["canvas.0"].clone();
    assert!(rect.is_array(), "the primary canvas reports its rect");
    rect
}

/// The options bar region: the widest node named after it, the region around the bar rather than a control in it.
fn options_bar(h: &AppHarness) -> Option<Rect> {
    h.query_all_by_label_contains("Options").map(|n| n.rect()).max_by(|a, b| (a.width() * a.height()).total_cmp(&(b.width() * b.height())))
}

/// The toolbar's first slot: the Move Tool button nearest the window's start edge (the options bar names the Move
/// tool's presets button the same).
fn move_tool(h: &AppHarness) -> Option<Rect> {
    h.query_all_by_label_contains("Move Tool").map(|n| n.rect()).min_by(|a, b| a.min.x.total_cmp(&b.min.x))
}

/// The dock's tab rows: every panel tab (Full Screen Mode shows no document tabs).
fn dock_tabs(h: &AppHarness) -> Vec<Rect> {
    h.query_all_by_role(Role::Tab).map(|n| n.rect()).collect()
}

#[test]
fn tab_in_full_screen_puts_the_toolbar_and_the_dock_below_the_options_bar() {
    let mut h = app_window();
    full_screen(&mut h);
    assert!(move_tool(&h).is_none() && dock_tabs(&h).is_empty(), "Full Screen Mode shows no toolbar and no dock");
    let canvas = canvas_rect(&mut h);

    h.key_press(egui::Key::Tab);
    h.run_steps(6);
    let options = options_bar(&h).expect("Tab shows the options bar");
    let first_slot = move_tool(&h).expect("Tab shows the toolbar with its first slot");
    assert!(first_slot.min.y >= options.max.y - 0.5, "the toolbar's first slot {first_slot:?} starts below the options bar {options:?}");
    let tabs = dock_tabs(&h);
    assert!(!tabs.is_empty(), "Tab shows the dock with its tab rows");
    let top_row = tabs.iter().map(|tab| tab.min.y).fold(f32::INFINITY, f32::min);
    assert!(top_row >= options.max.y - 0.5, "the dock's first tab row (top {top_row}) starts below the options bar {options:?}");
    assert_eq!(canvas_rect(&mut h), canvas, "the canvas does not move when the bars show");

    h.key_press(egui::Key::Tab);
    h.run_steps(6);
    assert!(move_tool(&h).is_none(), "Tab again hides the toolbar");
    assert_eq!(canvas_rect(&mut h), canvas, "and the canvas is where it was");
}

#[test]
fn the_edge_reveals_in_full_screen_keep_the_toolbar_and_the_dock_clear_of_the_bars() {
    let mut h = app_window();
    full_screen(&mut h);
    // Today an open contextual task bar holds the edge reveal back (storytold/craft-libs#5777 lets only a modal do
    // that); this test is about where the revealed panels go, so the bar is off.
    request(&mut h, "ui.set", json!({"panels": {"context_task_bar": false}}));
    h.run_steps(2);
    let canvas = canvas_rect(&mut h);
    let middle = WINDOW.y / 2.0;

    // The pointer at the left edge reveals the toolbar.
    h.event(Event::PointerMoved(pos2(1.0, middle)));
    h.run_steps(8);
    let first_slot = move_tool(&h).expect("the left edge reveals the toolbar");
    if let Some(options) = options_bar(&h) {
        assert!(first_slot.min.y >= options.max.y - 0.5, "the toolbar's first slot starts below the revealed options bar");
    }
    assert!(first_slot.min.y >= 0.0, "the toolbar's first slot is inside the window");
    assert_eq!(canvas_rect(&mut h), canvas, "the canvas does not move for the left edge reveal");

    // The pointer at the right edge reveals the dock.
    h.event(Event::PointerMoved(pos2(WINDOW.x / 2.0, middle)));
    h.run_steps(8);
    h.event(Event::PointerMoved(pos2(WINDOW.x - 1.0, middle)));
    h.run_steps(8);
    let tabs = dock_tabs(&h);
    assert!(!tabs.is_empty(), "the right edge reveals the dock");
    let top_row = tabs.iter().map(|tab| tab.min.y).fold(f32::INFINITY, f32::min);
    if let Some(options) = options_bar(&h) {
        assert!(top_row >= options.max.y - 0.5, "the dock's first tab row starts below the revealed options bar");
    }
    assert!(top_row >= 0.0, "the dock's first tab row is inside the window");
    assert_eq!(canvas_rect(&mut h), canvas, "the canvas does not move for the right edge reveal");
}

#[test]
fn a_press_on_the_empty_body_of_a_revealed_dock_does_not_reach_the_canvas_beneath() {
    let mut h = app_window();
    full_screen(&mut h);
    // The picture fills the window, so the dock lies over it, and the Brush paints wherever the canvas takes a press.
    request(&mut h, "ui.set", json!({"zoom": 4.0, "tool": "brush"}));
    h.run_steps(4);
    h.key_press(egui::Key::Tab);
    h.run_steps(6);
    let tabs = dock_tabs(&h);
    let panels_left = tabs.iter().map(|tab| tab.min.x).fold(f32::INFINITY, f32::min);
    assert!(panels_left < WINDOW.x, "Tab shows the dock");
    let history = |h: &AppHarness| h.state().session.active().expect("the document").history.past_len();
    let before = history(&h);

    // The empty lower part of the dock's icon column, just left of its expanded panels: the dock's own body.
    let empty = pos2(panels_left - 20.0, WINDOW.y * 0.8);
    h.event(Event::PointerMoved(empty));
    h.run_steps(2);
    h.event(Event::PointerButton { pos: empty, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
    h.run_steps(2);
    h.event(Event::PointerButton { pos: empty, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE });
    h.run_steps(4);
    assert_eq!(history(&h), before, "the press stays with the dock: the Brush beneath paints nothing");
}
