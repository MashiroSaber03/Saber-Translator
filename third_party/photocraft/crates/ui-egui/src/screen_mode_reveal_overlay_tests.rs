//! A panel revealed at a window edge covers the canvas instead of pushing it aside (#19876): the real app window, the
//! real screen-mode commands, Tab and Shift+Tab keys and the real pointer. With the toolbar or the dock revealed, the
//! canvas rect and the view (zoom and centre, so the image's place on screen) stay as they were before the reveal, in
//! Standard Screen Mode after Tab and after Shift+Tab and in Full Screen Mode. Panels shown by Tab still take their
//! room. Every check is relative: rects before and after, no literal positions.

use egui::{Event, Key, Modifiers, Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::theme::AppTheme;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const SIZE: egui::Vec2 = egui::vec2(1440.0, 900.0);
/// One harness step, in seconds.
const STEP: f32 = 1.0 / 20.0;
/// Long enough for an edge reveal, with or without its show delay.
const REVEAL: f32 = 1.5;

/// The real app window with one document, every panel on.
fn app_window() -> AppHarness {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300, "name": "reveal check.png"})).unwrap();
    let theme = AppTheme::pro();
    let mut h = Harness::builder().with_size(SIZE).with_step_dt(STEP).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, theme.clone());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default());
        app.save_theme(&theme).unwrap();
        app
    });
    h.run_steps(6);
    h
}

/// Runs a request through the control protocol, as an agent does.
fn run(h: &mut AppHarness, method: &str, params: Value) -> Value {
    let ctx = h.ctx.clone();
    let (request, _reply) = ControlRequest::new(method, params);
    let Reply::Done(reply) = handle(h.state_mut(), &ctx, &request) else { panic!("{method}: expected an immediate reply") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

/// The primary canvas's rect and the views (zoom and centre) as `ui.inspect` reports them.
fn canvas_and_views(h: &mut AppHarness) -> (Value, Value) {
    let inspect = run(h, "ui.inspect", json!({}));
    let rect = inspect["rects"]["canvas.0"].clone();
    assert!(rect.is_array(), "the primary canvas reports its rect");
    (rect, inspect["views"].clone())
}

/// The dock shows: its footer button is in the tree.
fn dock_shown(h: &AppHarness) -> bool {
    h.query_all_by_label_contains("Create a new layer").next().is_some()
}

/// The tool strip shows.
fn tools_shown(h: &AppHarness) -> bool {
    h.query_all_by_label_contains("Move Tool").next().is_some()
}

/// Moves the pointer to `at` and lets `seconds` pass with it resting there.
fn rest(h: &mut AppHarness, at: Pos2, seconds: f32) {
    h.event(Event::PointerMoved(at));
    h.run_steps((seconds / STEP).ceil() as usize + 1);
}

fn right_edge() -> Pos2 {
    pos2(SIZE.x - 2.0, SIZE.y / 2.0)
}

fn left_edge() -> Pos2 {
    pos2(1.0, SIZE.y / 2.0)
}

fn on_canvas() -> Pos2 {
    pos2(SIZE.x / 2.0, SIZE.y / 2.0)
}

/// The window in `mode` with the panels hidden by `key` (Shift held for Shift+Tab); Full Screen Mode may hide them by
/// itself, so `key` is pressed only while the dock still shows.
fn hidden(mode: &str, shift: bool) -> AppHarness {
    let mut h = app_window();
    run(&mut h, "ui.menu.invoke", json!({"id": mode}));
    h.run_steps(3);
    rest(&mut h, on_canvas(), 0.2);
    if dock_shown(&h) {
        let modifiers = if shift { Modifiers::SHIFT } else { Modifiers::NONE };
        h.key_press_modifiers(modifiers, Key::Tab);
        h.run_steps(4);
    }
    rest(&mut h, on_canvas(), REVEAL);
    assert!(!dock_shown(&h), "{mode}: the dock is hidden");
    h
}

/// The pointer resting at `edge` reveals what `shown` reads, and the canvas and the image stay where they were; back
/// on the canvas the panel hides and nothing moved either.
fn reveal_keeps_the_canvas(h: &mut AppHarness, what: &str, edge: Pos2, shown: fn(&AppHarness) -> bool) {
    assert!(!shown(h), "{what} is hidden before the reveal");
    let before = canvas_and_views(h);
    rest(h, edge, REVEAL);
    assert!(shown(h), "{what} is revealed at the edge");
    assert_eq!(canvas_and_views(h), before, "{what}: the revealed panel covers the canvas; the canvas and the image stay");
    rest(h, on_canvas(), REVEAL);
    assert!(!shown(h), "{what} hides again");
    assert_eq!(canvas_and_views(h), before, "{what}: nothing jumps back when it hides");
}

#[test]
fn standard_after_tab_reveals_the_dock_and_the_toolbar_over_the_canvas() {
    let mut h = hidden("view.screenMode.standard", false);
    assert!(!tools_shown(&h), "Tab hides the tool strip too");
    reveal_keeps_the_canvas(&mut h, "the dock", right_edge(), dock_shown);
    reveal_keeps_the_canvas(&mut h, "the tool strip", left_edge(), tools_shown);
}

#[test]
fn standard_after_shift_tab_reveals_the_dock_over_the_canvas() {
    let mut h = hidden("view.screenMode.standard", true);
    assert!(tools_shown(&h), "Shift+Tab keeps the tool strip");
    reveal_keeps_the_canvas(&mut h, "the dock", right_edge(), dock_shown);
}

#[test]
fn full_screen_reveals_the_dock_and_the_toolbar_over_the_canvas() {
    let mut h = hidden("view.screenMode.fullScreen", false);
    reveal_keeps_the_canvas(&mut h, "the dock", right_edge(), dock_shown);
    reveal_keeps_the_canvas(&mut h, "the tool strip", left_edge(), tools_shown);
}

/// The revealed dock lies over the canvas as it is while revealed, below the menu bar.
#[test]
fn the_revealed_dock_is_drawn_over_the_canvas_below_the_menu_bar() {
    let mut h = hidden("view.screenMode.standard", false);
    let menu_bottom = h.query_by_label("File").expect("the menu bar stays").rect().bottom();
    rest(&mut h, right_edge(), REVEAL);
    let (canvas, _) = canvas_and_views(&mut h);
    let canvas = canvas.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>();
    let canvas = egui::Rect::from_min_max(pos2(canvas[0], canvas[1]), pos2(canvas[2], canvas[3]));
    let button = h.query_all_by_label_contains("Create a new layer").next().expect("the dock is revealed").rect();
    assert!(canvas.intersects(button), "the revealed dock lies over the canvas, not beside it");
    assert!(button.top() >= menu_bottom, "the revealed dock starts below the menu bar");
}

/// Panels that Tab shows again keep their room: the canvas is narrower with them than with them hidden.
#[test]
fn panels_shown_by_tab_still_take_their_room() {
    let mut h = app_window();
    run(&mut h, "ui.menu.invoke", json!({"id": "view.screenMode.standard"}));
    h.run_steps(3);
    rest(&mut h, on_canvas(), 0.2);
    let width = |rect: &Value| rect[2].as_f64().unwrap() - rect[0].as_f64().unwrap();
    let shown = canvas_and_views(&mut h).0;
    h.key_press(Key::Tab);
    rest(&mut h, on_canvas(), REVEAL);
    let hidden = canvas_and_views(&mut h).0;
    assert!(width(&shown) < width(&hidden), "the shown dock and tool strip take room beside the canvas");
    h.key_press(Key::Tab);
    rest(&mut h, on_canvas(), REVEAL);
    assert!(dock_shown(&h) && tools_shown(&h), "Tab shows the panels again");
    assert_eq!(canvas_and_views(&mut h).0, shown, "and they take the same room as before");
}
