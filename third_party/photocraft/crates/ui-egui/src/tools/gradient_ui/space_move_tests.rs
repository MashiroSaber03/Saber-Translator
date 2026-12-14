//! Space translates a live Gradient line without panning or altering Classic mode.

use craft::keymap::{Key, Mods};
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::{Modifiers, ViewportId};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{frame, key, move_to, press, release, view};
use crate::state::Tool;

fn app(classic: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = classic;
    app.ui.extras.snap = false;
    app
}

fn space(app: &mut PhotocraftApp, held: bool) {
    let host = WindowHost::of(app.ctx());
    if held {
        host.inject_key(ViewportId::ROOT, Key::Space, Mods::default(), true);
    } else {
        host.inject_release(ViewportId::ROOT, None, Released::Key(Key::Space));
    }
    frame(app);
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn assert_geometry(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    let fill = app.session.execute("gradient.fill.get", json!({})).unwrap();
    for (key, expected) in [("from", from), ("to", to)] {
        for (axis, expected) in expected.into_iter().enumerate() {
            let value = fill[key][axis].as_f64().unwrap();
            assert!((value - expected).abs() < 1.0, "{key} axis {axis}: {value}, expected {expected}");
        }
    }
}

#[test]
fn live_gradient_resizes_from_the_moved_start_after_space_is_released() {
    let mut app = app(false);
    let before = steps(&app);
    let mods = Modifiers::NONE;
    press(&mut app, [50.0, 130.0], mods);
    move_to(&mut app, [170.0, 130.0], mods);
    let center = view(&app).unwrap().center;
    space(&mut app, true);
    move_to(&mut app, [170.0, 190.0], mods);
    assert_eq!(app.canvas_tools.gradient.from, Some([50.0, 190.0]));
    assert_eq!(app.canvas_tools.gradient.to, [170.0, 190.0]);
    space(&mut app, false);
    move_to(&mut app, [320.0, 190.0], mods);
    release(&mut app, [320.0, 190.0], mods);
    assert_geometry(&mut app, [50.0, 190.0], [320.0, 190.0]);
    assert_eq!(steps(&app), before + 1);
    assert_eq!(view(&app).unwrap().center, center);
    assert_eq!(app.ui.tool, Tool::Gradient);
}

#[test]
fn space_held_before_the_first_move_translates_only_after_that_move() {
    let mut app = app(false);
    let view = &mut app.ui.views[0];
    view.zoom = 1.0;
    view.center = [100.0, 150.0];
    view.clear_pending();
    let mods = Modifiers::NONE;
    press(&mut app, [60.0, 100.0], mods);
    space(&mut app, true);
    move_to(&mut app, [63.0, 100.0], mods);
    assert!(!app.canvas_tools.gradient.started);
    assert_eq!(app.canvas_tools.gradient.to, [60.0, 100.0]);
    move_to(&mut app, [70.0, 100.0], mods);
    assert!(app.canvas_tools.gradient.started);
    assert_eq!(app.canvas_tools.gradient.from, Some([60.0, 100.0]));
    move_to(&mut app, [120.0, 150.0], mods);
    release(&mut app, [140.0, 170.0], mods);
    space(&mut app, false);
    assert_geometry(&mut app, [130.0, 170.0], [140.0, 170.0]);
    assert_eq!(app.ui.tool, Tool::Gradient);
}

#[test]
fn live_redraw_translates_and_commits_the_same_layer_with_space_down() {
    let mut app = app(false);
    let created = app.run("gradient.fill.create", json!({"from": [25, 25], "to": [120, 25]})).unwrap();
    let layer = photocraft_doc::LayerId(created["layer"].as_u64().unwrap());
    app.sync_views();
    let before = steps(&app);
    let mods = Modifiers::NONE;
    press(&mut app, [150.0, 110.0], mods);
    move_to(&mut app, [270.0, 110.0], mods);
    space(&mut app, true);
    move_to(&mut app, [270.0, 150.0], mods);
    release(&mut app, [270.0, 170.0], mods);
    space(&mut app, false);
    assert_eq!(app.session.active().unwrap().active_layer, Some(layer));
    assert_geometry(&mut app, [150.0, 170.0], [270.0, 170.0]);
    assert_eq!(steps(&app), before + 1);
}

#[test]
fn escape_after_space_translation_keeps_the_first_new_fill_geometry() {
    let mut app = app(false);
    let before = steps(&app);
    let mods = Modifiers::NONE;
    press(&mut app, [50.0, 130.0], mods);
    move_to(&mut app, [170.0, 130.0], mods);
    space(&mut app, true);
    move_to(&mut app, [290.0, 130.0], mods);
    assert_eq!(app.canvas_tools.gradient.from, Some([170.0, 130.0]));
    assert_eq!(app.canvas_tools.gradient.to, [290.0, 130.0]);
    space(&mut app, false);
    key(&mut app, egui::Key::Escape, mods);
    assert_geometry(&mut app, [50.0, 130.0], [170.0, 130.0]);
    move_to(&mut app, [320.0, 170.0], mods);
    release(&mut app, [320.0, 170.0], mods);
    assert_geometry(&mut app, [50.0, 130.0], [170.0, 130.0]);
    assert_eq!(steps(&app), before + 1);
}

#[test]
fn classic_keeps_its_original_start_while_space_is_held() {
    let mut app = app(true);
    let before = steps(&app);
    let mods = Modifiers::NONE;
    press(&mut app, [50.0, 130.0], mods);
    move_to(&mut app, [170.0, 130.0], mods);
    space(&mut app, true);
    move_to(&mut app, [170.0, 190.0], mods);
    assert_eq!(app.canvas_tools.gradient.from, Some([50.0, 130.0]));
    assert_eq!(app.canvas_tools.gradient.to, [170.0, 190.0]);
    release(&mut app, [220.0, 190.0], mods);
    space(&mut app, false);
    assert_eq!(steps(&app), before + 1);
    assert_eq!(app.ui.tool, Tool::Gradient);
}
