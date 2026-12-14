//! #17617: with a sampled (image) tip, the Brush's vertical Alt+right-drag (Ctrl+Alt+drag) changes the opacity, not
//! the hardness, whatever "Vary Round Brush Hardness on HUD" says, at the same 0.25 % per screen point, and the readout
//! shows Diameter and Opacity. Computed round tips, elliptical ones included, keep the hardness.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use serde_json::json;

use super::*;

use crate::canvas::{ToolEvent, testing};

/// A small cross-shaped image tip.
fn sampled() -> serde_json::Value {
    json!({"tip": {"sampled": {"width": 3, "height": 3, "data": [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]}}})
}

/// A 200 x 100 white document with the Brush active: a 25 px brush of `tip`, hardness 0 %, opacity `opacity`, and
/// "Vary Round Brush Hardness on HUD" `vary`.
fn brush(tip: serde_json::Value, opacity: f32, vary: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 25, "hardness": 0.0, "opacity": opacity}})).unwrap();
    app.run("tools.setBrush", json!({"brush": tip})).unwrap();
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": vary})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    // The Ctrl+Alt chord is a Mac gesture: off macOS the window host reports Ctrl as the command key.
    testing::on_a_mac(&app);
    app
}

fn chord() -> Mods {
    Mods { cmd: false, ctrl: true, alt: true, shift: false }
}

/// Runs frames until the window host has delivered the queued input.
fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the injected input was not taken");
}

/// A vertical resize drag from the document point 100,50: `down` screen points in four movements, then released.
fn drag(app: &mut PhotocraftApp, down: f32) {
    drag_by(app, 0.0, down);
}

/// A resize drag from the document point 100,50 by `right`, `down` screen points in four movements, then released.
fn drag_by(app: &mut PhotocraftApp, right: f32, down: f32) {
    testing::shown(app);
    let host = WindowHost::of(&testing::ctx(app));
    let mut at = testing::to_screen(app, [100.0, 50.0]);
    host.inject_click(egui::ViewportId::ROOT, at, PointerButton::Primary, 1, chord(), true);
    settle(app, &host);
    for _ in 0..4 {
        at += egui::vec2(right / 4.0, down / 4.0);
        host.inject_move(egui::ViewportId::ROOT, at, chord(), 0.0);
        settle(app, &host);
    }
    host.inject_release(egui::ViewportId::ROOT, Some(at), Released::Button(PointerButton::Primary));
    settle(app, &host);
}

fn percent(v: f32) -> i32 {
    (v * 100.0).round() as i32
}

/// (opacity, hardness) as whole percents.
fn levels(app: &PhotocraftApp) -> (i32, i32) {
    let brush = &app.session.tools.brush;
    (percent(brush.opacity), percent(brush.hardness))
}

/// The readout's labels on a press.
fn readout_labels(app: &mut PhotocraftApp) -> Vec<String> {
    let mods = egui::Modifiers { alt: true, ctrl: true, ..Default::default() };
    let rows = crate::canvas::tool_event_response(app, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 }, mods)
        .readout
        .map(|r| r.rows.into_iter().map(|(label, _)| label.as_str().to_owned()).collect())
        .unwrap_or_default();
    testing::release(app, [100.0, 50.0], mods);
    rows
}

/// Done when 1: up 100 points takes a sampled tip's opacity from 100 % to 75 % and down 100 brings it back, with the
/// setting on or off; the hardness is left alone and the readout shows Diameter and Opacity.
#[test]
fn a_sampled_tip_drags_the_opacity_with_the_setting_on_or_off() {
    for vary in [true, false] {
        let mut a = brush(sampled(), 1.0, vary);
        assert_eq!(readout_labels(&mut a), ["Diameter:", "Opacity:"], "vary {vary}: the rows");
        drag(&mut a, -100.0);
        assert_eq!(levels(&a), (75, 0), "vary {vary}: up 100 points");
        drag(&mut a, 100.0);
        assert_eq!(levels(&a), (100, 0), "vary {vary}: down 100 points");
    }
}

/// Done when 2: a computed round tip, elliptical included, keeps the hardness with the setting on.
#[test]
fn round_tips_keep_the_hardness() {
    for (what, tip) in [("round", json!({"roundness": 1.0})), ("elliptical", json!({"roundness": 0.5}))] {
        let mut a = brush(tip, 1.0, true);
        assert_eq!(readout_labels(&mut a), ["Diameter:", "Hardness:", "Opacity:"], "{what}: the rows");
        drag(&mut a, 100.0);
        assert_eq!(levels(&a), (100, 25), "{what}: down 100 points");
    }
}

/// Done when 3: with "Disable brush opacity" on, a sampled tip's vertical drag changes nothing.
#[test]
fn with_brush_opacity_disabled_a_sampled_tip_changes_nothing() {
    for vary in [true, false] {
        let mut a = brush(sampled(), 0.6, vary);
        a.run("prefs.set", json!({"path": "tools.disableBrushOpacityOnHud", "value": true})).unwrap();
        drag(&mut a, -100.0);
        assert_eq!(levels(&a), (60, 0), "vary {vary}: up 100 points");
    }
}

/// A drag that only changes the diameter keeps the exact level: the drag starts from the whole percent the readout
/// shows, and a diameter-only step must not write that rounded value back (CodeRabbit on #21559). The sampled tip's
/// opacity, and a round tip's hardness as the neighbour.
#[test]
fn a_diameter_only_drag_keeps_the_exact_level() {
    let mut a = brush(sampled(), 0.473, true);
    drag_by(&mut a, 40.0, 0.0);
    assert!(a.session.tools.brush.size > 25.0, "the drag grew the sampled tip");
    assert_eq!(a.session.tools.brush.opacity, 0.473, "the exact opacity stayed");

    let mut a = brush(json!({"roundness": 1.0}), 1.0, true);
    a.run("tools.setBrush", json!({"brush": {"hardness": 0.426}})).unwrap();
    drag_by(&mut a, 40.0, 0.0);
    assert!(a.session.tools.brush.size > 25.0, "the drag grew the round tip");
    assert_eq!(a.session.tools.brush.hardness, 0.426, "the exact hardness stayed");
}
