//! #17615: Escape during Alt+right-drag / Ctrl+Alt+drag keeps the size and hardness reached so far;
//! a lost pointer still restores the start values. Nothing is painted and no History state is added.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::{Key, Modifiers};
use serde_json::json;

use super::*;
use crate::canvas::testing;

fn ctrl_alt() -> Modifiers {
    Modifiers { alt: true, ctrl: true, ..Default::default() }
}

fn mods_of(m: Modifiers) -> Mods {
    Mods { cmd: false, ctrl: m.ctrl, alt: m.alt, shift: m.shift }
}

/// A 200 x 100 white document with the Brush at 100 % zoom, hardness 0 %, size 13 px.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 13, "hardness": 0.0, "opacity": 1.0}})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    testing::on_a_mac(&app);
    app
}

fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the injected input was not taken");
}

/// Starts a Ctrl+Alt resize drag at document 100,50 and moves `down` screen points.
fn drag_down(app: &mut PhotocraftApp, down: f64) {
    testing::shown(app);
    let host = WindowHost::of(&testing::ctx(app));
    let start = testing::to_screen(app, [100.0, 50.0]);
    let at = |k: f32| start + egui::vec2(0.0, down as f32 * k / 4.0);
    host.inject_click(egui::ViewportId::ROOT, start, PointerButton::Primary, 1, mods_of(ctrl_alt()), true);
    settle(app, &host);
    for k in 1..=4 {
        host.inject_move(egui::ViewportId::ROOT, at(k as f32), mods_of(ctrl_alt()), 0.0);
        settle(app, &host);
    }
}

fn hardness(app: &PhotocraftApp) -> i32 {
    (app.session.tools.brush.hardness * 100.0).round() as i32
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn escape_keeps_the_hardness_the_drag_reached() {
    let mut a = app();
    let before = steps(&a);
    drag_down(&mut a, 100.0);
    assert_eq!(hardness(&a), 25, "100 points down from 0 %");
    assert!(a.brush_resize.active(), "the resize still runs");
    testing::key(&mut a, Key::Escape, Modifiers::NONE);
    assert!(!a.brush_resize.active(), "Escape ends the resize");
    assert_eq!(hardness(&a), 25, "Escape keeps the hardness");
    assert_eq!(steps(&a), before, "no History state");
    // Further movement before the button comes up changes nothing.
    let host = WindowHost::of(&testing::ctx(&a));
    let start = testing::to_screen(&a, [100.0, 50.0]);
    host.inject_move(egui::ViewportId::ROOT, start + egui::vec2(0.0, 200.0), mods_of(ctrl_alt()), 0.0);
    settle(&mut a, &host);
    assert_eq!(hardness(&a), 25, "movement after Escape is ignored");
    host.inject_release(egui::ViewportId::ROOT, Some(start + egui::vec2(0.0, 200.0)), Released::Button(PointerButton::Primary));
    settle(&mut a, &host);
    assert_eq!(hardness(&a), 25);
    assert_eq!(steps(&a), before);
}

#[test]
fn a_lost_pointer_still_restores_the_start_values() {
    use craft::behavior::CancelReason;
    let mut a = app();
    drag_down(&mut a, 100.0);
    assert_eq!(hardness(&a), 25);
    assert!(a.brush_resize.active());
    // A lost pointer is CancelReason::Blur (*not measured* keeps today's revert).
    let mut resize = std::mem::take(&mut a.brush_resize);
    resize.cancel(&mut a, CancelReason::Blur);
    a.brush_resize = resize;
    assert!(!a.brush_resize.active(), "a lost pointer ends the resize");
    assert_eq!(hardness(&a), 0, "a lost pointer restores the start hardness");
}

/// The window losing focus during the drag lets go of every key in the same pass the host cancels the press: the
/// cancel as a lost pointer wins, and the start values come back.
#[test]
fn losing_focus_during_the_drag_restores_the_start_values() {
    let mut a = app();
    drag_down(&mut a, 100.0);
    assert_eq!(hardness(&a), 25);
    testing::lose_focus(&mut a);
    assert!(!a.brush_resize.active(), "losing focus ends the resize");
    assert_eq!(hardness(&a), 0, "losing focus restores the start hardness");
}
