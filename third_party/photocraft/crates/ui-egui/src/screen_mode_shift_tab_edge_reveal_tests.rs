//! The edge reveal of the panel dock after Shift+Tab (#16843) and its timing (#19874): the real app window, the real
//! Shift+Tab key and the real pointer. With the dock hidden, the pointer resting at the right window edge slides the
//! dock in after a short pause, and the dock hides a moment after the pointer is back on the canvas. Preferences >
//! Workspace > Auto-Show Hidden Panels off reveals nothing. Every check reads the accessibility tree. That the revealed
//! dock covers the canvas instead of moving it is #19876's.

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

/// The real app window with one document, every panel on.
fn app_window() -> AppHarness {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300, "name": "edge check.png"})).unwrap();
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

/// Runs a command through the control protocol, as an agent does.
fn run(h: &mut AppHarness, method: &str, params: Value) -> Value {
    let ctx = h.ctx.clone();
    let (request, _reply) = ControlRequest::new(method, params);
    let Reply::Done(reply) = handle(h.state_mut(), &ctx, &request) else { panic!("{method}: expected an immediate reply") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

fn screen_mode(h: &mut AppHarness, id: &str) {
    run(h, "ui.menu.invoke", json!({"id": id}));
    h.run_steps(3);
}

/// The dock shows: its footer button is in the tree.
fn dock_shown(h: &AppHarness) -> bool {
    h.query_all_by_label_contains("Create a new layer").next().is_some()
}

/// The tool strip shows.
fn tools_shown(h: &AppHarness) -> bool {
    h.query_all_by_label_contains("Move Tool").next().is_some()
}

fn shift_tab(h: &mut AppHarness) {
    h.key_press_modifiers(Modifiers::SHIFT, Key::Tab);
    h.run_steps(4);
}

/// Moves the pointer to `at` and lets `seconds` pass with it resting there.
fn rest(h: &mut AppHarness, at: Pos2, seconds: f32) {
    h.event(Event::PointerMoved(at));
    h.run_steps((seconds / STEP).ceil() as usize + 1);
}

/// Inside the strip along the right window edge, halfway down.
fn right_edge() -> Pos2 {
    pos2(SIZE.x - 2.0, SIZE.y / 2.0)
}

/// The middle of the window: the canvas once the dock is hidden.
fn on_canvas() -> Pos2 {
    pos2(SIZE.x / 2.0, SIZE.y / 2.0)
}

/// Standard Screen Mode with the dock hidden by Shift+Tab and the pointer on the canvas.
fn dock_hidden_by_shift_tab(mode: &str) -> AppHarness {
    let mut h = app_window();
    screen_mode(&mut h, mode);
    rest(&mut h, on_canvas(), 0.2);
    assert!(dock_shown(&h), "the dock shows before Shift+Tab");
    shift_tab(&mut h);
    assert!(!dock_shown(&h), "Shift+Tab hides the dock");
    assert!(tools_shown(&h), "and keeps the tool strip");
    h
}

/// The dock slides in at the right edge after the pause and hides a moment after the pointer leaves.
fn the_right_edge_reveals_the_dock(mode: &str) {
    let mut h = dock_hidden_by_shift_tab(mode);
    rest(&mut h, right_edge(), 0.3);
    assert!(!dock_shown(&h), "{mode}: the dock waits a moment before it shows");
    rest(&mut h, right_edge(), 0.6);
    assert!(dock_shown(&h), "{mode}: the pointer resting at the right edge slides the dock in");

    rest(&mut h, on_canvas(), 0.3);
    assert!(dock_shown(&h), "{mode}: the dock stays a moment after the pointer leaves");
    rest(&mut h, on_canvas(), 0.8);
    assert!(!dock_shown(&h), "{mode}: then it hides again");
    assert!(tools_shown(&h), "{mode}: the tool strip stays throughout");
}

#[test]
fn after_shift_tab_the_right_edge_reveals_the_dock_in_standard() {
    the_right_edge_reveals_the_dock("view.screenMode.standard");
}

#[test]
fn after_shift_tab_the_right_edge_reveals_the_dock_in_full_screen_with_menu_bar() {
    the_right_edge_reveals_the_dock("view.screenMode.fullScreenWithMenuBar");
}

#[test]
fn a_pointer_that_only_passes_the_edge_reveals_nothing() {
    let mut h = dock_hidden_by_shift_tab("view.screenMode.standard");
    rest(&mut h, right_edge(), 0.3);
    rest(&mut h, on_canvas(), 1.0);
    assert!(!dock_shown(&h), "leaving the edge before the pause ends reveals nothing");
}

#[test]
fn with_auto_show_hidden_panels_off_the_edge_reveals_nothing() {
    let mut h = dock_hidden_by_shift_tab("view.screenMode.standard");
    h.state_mut().run("prefs.set", json!({"path": "workspace.autoShowHiddenPanels", "value": false})).unwrap();
    rest(&mut h, right_edge(), 1.5);
    assert!(!dock_shown(&h), "the preference off keeps the dock hidden at the edge");
    h.state_mut().run("prefs.set", json!({"path": "workspace.autoShowHiddenPanels", "value": true})).unwrap();
    rest(&mut h, on_canvas(), 0.2);
    rest(&mut h, right_edge(), 1.5);
    assert!(dock_shown(&h), "turned on again, the edge reveals the dock");
}
