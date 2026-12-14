//! #17616: letting go of a modifier of the brush resize chord ends the resize and keeps the values
//! reached. Movement after it changes nothing, and the button's release paints nothing and adds no
//! History state: Alt with the secondary button, and Ctrl+Alt (Control+Option on macOS) with the
//! primary one.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

const NONE: Modifiers = Modifiers::NONE;
const ALT: Modifiers = Modifiers { alt: true, ctrl: false, shift: false, mac_cmd: false, command: false };
const CTRL_ALT: Modifiers = Modifiers { alt: true, ctrl: true, shift: false, mac_cmd: false, command: false };
const CTRL: Modifiers = Modifiers { alt: false, ctrl: true, shift: false, mac_cmd: false, command: false };

fn mods_of(m: Modifiers) -> Mods {
    Mods { cmd: false, ctrl: m.ctrl, alt: m.alt, shift: m.shift }
}

/// A white 400 × 400 document with an empty layer, the Brush at 13 px and hardness 0 %.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 400, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": 13, "hardness": 0.0}})).unwrap();
    app.sync_views();
    // The Ctrl+Alt chord is a Mac gesture: off macOS the window host reports Ctrl as the command key.
    testing::on_a_mac(&app);
    let v = &mut app.ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 200.0];
    v.clear_pending();
    app
}

fn hardness(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.hardness
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn painted_since(app: &PhotocraftApp, journal: usize) -> bool {
    app.session.journal[journal..].iter().any(|(id, _)| id == "paint.stroke")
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

/// A press of `button` at (200, 100) with `held`, a drag 100 px down in four steps, then the rest of the path with
/// `then` held (another 100 px down in four steps), and the release.
fn drive(app: &mut PhotocraftApp, button: PointerButton, held: Modifiers, then: Modifiers, second_leg: bool) {
    testing::shown(app);
    let host = WindowHost::of(&testing::ctx(app));
    let at = |y: f64| testing::to_screen(app, [200.0, y]);
    let points: Vec<_> = (0..=8).map(|k| at(100.0 + 25.0 * f64::from(k))).collect();
    host.inject_click(egui::ViewportId::ROOT, points[0], button, 1, mods_of(held), true);
    settle(app, &host);
    for p in &points[1..=4] {
        host.inject_move(egui::ViewportId::ROOT, *p, mods_of(held), 0.0);
        settle(app, &host);
    }
    let last = if second_leg { 8 } else { 4 };
    for p in &points[5..=last] {
        host.inject_move(egui::ViewportId::ROOT, *p, mods_of(then), 0.0);
        settle(app, &host);
    }
    host.inject_release(egui::ViewportId::ROOT, Some(points[last]), Released::Button(button));
    settle(app, &host);
}

/// The hardness a plain 100 px resize drag reaches with `held` and `button`.
fn first_leg(button: PointerButton, held: Modifiers) -> f32 {
    let mut a = app();
    drive(&mut a, button, held, held, false);
    hardness(&a)
}

#[test]
fn releasing_alt_ends_the_alt_right_drag_and_keeps_its_values() {
    let reached = first_leg(PointerButton::Secondary, ALT);
    assert!(reached > 0.1, "the first 100 px raise the hardness: {reached}");
    let mut a = app();
    let (steps, journal) = (history(&a), a.session.journal.len());
    drive(&mut a, PointerButton::Secondary, ALT, NONE, true);
    assert!((hardness(&a) - reached).abs() < 1e-6, "the second 100 px change nothing: {} vs {reached}", hardness(&a));
    assert_eq!(history(&a), steps, "no History state");
    assert!(!painted_since(&a, journal), "no stroke");
    assert!(!a.brush_resize.active(), "the resize ended");
    assert!(a.ui.brush_picker.is_none(), "the release opens no brush picker");
}

#[test]
fn holding_alt_keeps_resizing_as_before() {
    let reached = first_leg(PointerButton::Secondary, ALT);
    let mut a = app();
    drive(&mut a, PointerButton::Secondary, ALT, ALT, true);
    assert!(hardness(&a) > reached + 0.1, "the second 100 px still count while Alt is held: {}", hardness(&a));
}

#[test]
fn releasing_either_key_of_the_ctrl_alt_chord_ends_it() {
    let reached = first_leg(PointerButton::Primary, CTRL_ALT);
    assert!(reached > 0.1, "the Ctrl+Alt chord resizes: {reached}");
    for (then, name) in [(CTRL, "Alt released"), (ALT, "Ctrl released"), (NONE, "both released")] {
        let mut a = app();
        let (steps, journal) = (history(&a), a.session.journal.len());
        drive(&mut a, PointerButton::Primary, CTRL_ALT, then, true);
        assert!((hardness(&a) - reached).abs() < 1e-6, "{name}: {} vs {reached}", hardness(&a));
        assert_eq!(history(&a), steps, "{name}: no History state");
        assert!(!painted_since(&a, journal), "{name}: no stroke");
    }
}

/// Letting go of Alt and pressing it again with the pointer still ends the resize. A modifier change is an input of its
/// own (`Event::ModifiersChanged`): the canvas host hands the tool a drag with the new modifiers on it, so the resize
/// ends on the pass Alt comes up, before any movement.
#[test]
fn letting_go_of_alt_without_moving_ends_the_resize() {
    let reached = first_leg(PointerButton::Secondary, ALT);
    let mut a = app();
    let (steps, journal) = (history(&a), a.session.journal.len());
    testing::shown(&mut a);
    let host = WindowHost::of(&testing::ctx(&a));
    let points: Vec<_> = (0..=8).map(|k| testing::to_screen(&a, [200.0, 100.0 + 25.0 * f64::from(k)])).collect();
    host.inject_click(egui::ViewportId::ROOT, points[0], PointerButton::Secondary, 1, mods_of(ALT), true);
    settle(&mut a, &host);
    for p in &points[1..=4] {
        host.inject_move(egui::ViewportId::ROOT, *p, mods_of(ALT), 0.0);
        settle(&mut a, &host);
    }
    // Alt up and down again, with the pointer resting where it is.
    host.inject_move(egui::ViewportId::ROOT, points[4], mods_of(NONE), 0.0);
    settle(&mut a, &host);
    assert!(!a.brush_resize.active(), "the resize ends as Alt comes up");
    host.inject_move(egui::ViewportId::ROOT, points[4], mods_of(ALT), 0.0);
    settle(&mut a, &host);
    for p in &points[5..=8] {
        host.inject_move(egui::ViewportId::ROOT, *p, mods_of(ALT), 0.0);
        settle(&mut a, &host);
    }
    host.inject_release(egui::ViewportId::ROOT, Some(points[8]), Released::Button(PointerButton::Secondary));
    settle(&mut a, &host);
    assert!((hardness(&a) - reached).abs() < 1e-6, "the moves after Alt came back change nothing: {} vs {reached}", hardness(&a));
    assert_eq!(history(&a), steps, "no History state");
    assert!(!painted_since(&a, journal), "no stroke");
    assert!(!a.brush_resize.active(), "the resize ended");
}

/// Letting go of Alt before the pointer has moved at all ends the resize too: the change of the modifiers is the only
/// input (a key, no pointer event), and pressing Alt again and dragging then changes nothing.
#[test]
fn letting_go_of_alt_before_any_move_ends_the_resize() {
    let mut a = app();
    let start = hardness(&a);
    let (steps, journal) = (history(&a), a.session.journal.len());
    testing::shown(&mut a);
    let host = WindowHost::of(&testing::ctx(&a));
    let points: Vec<_> = (0..=4).map(|k| testing::to_screen(&a, [200.0, 100.0 + 25.0 * f64::from(k)])).collect();
    host.inject_click(egui::ViewportId::ROOT, points[0], PointerButton::Secondary, 1, mods_of(ALT), true);
    settle(&mut a, &host);
    assert!(a.brush_resize.active(), "the press starts the resize");
    // Alt comes up and goes down again with no pointer event: an unbound key carries the modifier change.
    host.inject_key(egui::ViewportId::ROOT, craft::keymap::Key::F19, mods_of(NONE), false);
    settle(&mut a, &host);
    assert!(!a.brush_resize.active(), "the resize ends as Alt comes up");
    host.inject_key(egui::ViewportId::ROOT, craft::keymap::Key::F19, mods_of(ALT), true);
    settle(&mut a, &host);
    for p in &points[1..=4] {
        host.inject_move(egui::ViewportId::ROOT, *p, mods_of(ALT), 0.0);
        settle(&mut a, &host);
    }
    host.inject_release(egui::ViewportId::ROOT, Some(points[4]), Released::Button(PointerButton::Secondary));
    settle(&mut a, &host);
    assert!((hardness(&a) - start).abs() < 1e-6, "the drag after Alt came back changes nothing: {} vs {start}", hardness(&a));
    assert_eq!(history(&a), steps, "no History state");
    assert!(!painted_since(&a, journal), "no stroke");
}
