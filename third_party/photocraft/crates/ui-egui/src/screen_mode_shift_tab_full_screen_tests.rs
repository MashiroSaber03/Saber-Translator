//! Shift+Tab in Full Screen Mode (#16842): the real app window, the real `view.screenMode.*` commands and the real
//! Tab and Shift+Tab keys. In Full Screen Mode Shift+Tab shows the panel dock alone over the canvas and Shift+Tab again
//! hides it; Tab while only the dock shows shows everything, and Tab again hides everything. In Standard and Full
//! Screen Mode With Menu Bar, Shift+Tab keeps today's behaviour: it hides only the dock. Every check is relative: what
//! the accessibility tree holds, and the canvas rect before and after.

use egui::Modifiers;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::theme::AppTheme;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

/// The real app window with one document, every panel on.
fn app_window() -> AppHarness {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300, "name": "shift tab.png"})).unwrap();
    let theme = AppTheme::pro();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, theme.clone());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default());
        app.save_theme(&theme).unwrap();
        app
    });
    h.run_steps(6);
    h
}

/// Runs a request through the control protocol, as an agent does.
fn request(h: &mut AppHarness, method: &str, params: Value) -> Value {
    let ctx = h.ctx.clone();
    let (request, _reply) = ControlRequest::new(method, params);
    let Reply::Done(reply) = handle(h.state_mut(), &ctx, &request) else { panic!("{method}: expected an immediate reply") };
    assert_eq!(reply["ok"], true, "{method}: {reply}");
    reply["result"].clone()
}

fn screen_mode(h: &mut AppHarness, mode: &str) {
    request(h, "ui.menu.invoke", json!({"id": format!("view.screenMode.{mode}")}));
    h.run_steps(4);
    assert_eq!(request(h, "ui.inspect", json!({}))["view"]["screen_mode"], json!(mode), "the command set {mode}");
}

/// The primary canvas's rect from the last pass of the real layout, as `ui.inspect` reports it.
fn canvas_rect(h: &mut AppHarness) -> Value {
    let rect = request(h, "ui.inspect", json!({}))["rects"]["canvas.0"].clone();
    assert!(rect.is_array(), "the primary canvas reports its rect");
    rect
}

/// What shows: the menu bar, an options-bar field, the toolbar's Move tool slot and the dock's footer button. The Move
/// tool's options bar names its presets button "Move Tool" too, so the toolbar shows when there is one more such
/// button than the options bar brings.
fn shown(h: &AppHarness) -> (bool, bool, bool, bool) {
    let options = h.query_all_by_label_contains("Auto-Select").next().is_some();
    let move_buttons = h.query_all_by_label_contains("Move Tool").count();
    (h.query_by_label("File").is_some(), options, move_buttons > usize::from(options), h.query_all_by_label_contains("Create a new layer").next().is_some())
}

fn press_tab(h: &mut AppHarness) {
    h.key_press(egui::Key::Tab);
    h.run_steps(6);
}

fn press_shift_tab(h: &mut AppHarness) {
    h.key_press_modifiers(Modifiers::SHIFT, egui::Key::Tab);
    h.run_steps(6);
}

const NOTHING: (bool, bool, bool, bool) = (false, false, false, false);
const EVERYTHING: (bool, bool, bool, bool) = (true, true, true, true);
const DOCK_ONLY: (bool, bool, bool, bool) = (false, false, false, true);

#[test]
fn shift_tab_in_full_screen_shows_the_dock_alone_and_again_hides_it() {
    let mut h = app_window();
    screen_mode(&mut h, "fullScreen");
    assert_eq!(shown(&h), NOTHING, "Full Screen Mode shows the canvas alone");
    let canvas = canvas_rect(&mut h);

    press_shift_tab(&mut h);
    assert_eq!(shown(&h), DOCK_ONLY, "Shift+Tab shows the dock; the menu bar, options bar and toolbar stay hidden");
    assert_eq!(canvas_rect(&mut h), canvas, "the canvas does not move when the dock shows");

    press_shift_tab(&mut h);
    assert_eq!(shown(&h), NOTHING, "Shift+Tab again hides the dock");
    assert_eq!(canvas_rect(&mut h), canvas, "and the canvas stays where it was");
}

#[test]
fn tab_while_only_the_dock_shows_shows_everything_and_tab_again_hides_it() {
    let mut h = app_window();
    screen_mode(&mut h, "fullScreen");
    press_shift_tab(&mut h);
    assert_eq!(shown(&h), DOCK_ONLY, "Shift+Tab shows the dock alone");

    press_tab(&mut h);
    assert_eq!(shown(&h), EVERYTHING, "Tab while the parts disagree shows them all");
    press_tab(&mut h);
    assert_eq!(shown(&h), NOTHING, "Tab again hides them all");
    press_tab(&mut h);
    assert_eq!(shown(&h), EVERYTHING, "and Tab from there shows them all, as before Shift+Tab");
}

#[test]
fn shift_tab_after_tab_in_full_screen_hides_the_dock_alone() {
    let mut h = app_window();
    screen_mode(&mut h, "fullScreen");
    press_tab(&mut h);
    assert_eq!(shown(&h), EVERYTHING, "Tab shows every bar and the dock");

    press_shift_tab(&mut h);
    assert_eq!(shown(&h), (true, true, true, false), "Shift+Tab flips the dock alone: the bars and the toolbar stay");
    press_tab(&mut h);
    assert_eq!(shown(&h), EVERYTHING, "Tab while the parts disagree shows them all");
}

#[test]
fn shift_tab_in_standard_and_with_menu_bar_still_hides_only_the_dock() {
    let mut h = app_window();
    for mode in ["standard", "fullScreenWithMenuBar"] {
        screen_mode(&mut h, mode);
        assert_eq!(shown(&h), EVERYTHING, "{mode}: every bar and the dock show");
        press_shift_tab(&mut h);
        assert_eq!(shown(&h), (true, true, true, false), "{mode}: Shift+Tab hides only the dock");
        press_shift_tab(&mut h);
        assert_eq!(shown(&h), EVERYTHING, "{mode}: Shift+Tab again shows it");
    }
}

#[test]
fn leaving_full_screen_ends_the_dock_reveal() {
    let mut h = app_window();
    screen_mode(&mut h, "fullScreen");
    press_shift_tab(&mut h);
    assert_eq!(shown(&h), DOCK_ONLY, "Shift+Tab shows the dock alone");
    screen_mode(&mut h, "standard");
    screen_mode(&mut h, "fullScreen");
    assert_eq!(shown(&h), NOTHING, "back in Full Screen Mode the canvas shows alone again");
}
