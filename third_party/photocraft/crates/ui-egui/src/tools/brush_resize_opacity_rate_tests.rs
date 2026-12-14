//! #19003: the Brush resize HUD changes opacity by 0.25 % per screen point at every zoom.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::Pos2;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

fn app(zoom: f32, vary_hardness: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 1.0, "opacity": 1.0}})).unwrap();
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": vary_hardness})).unwrap();
    app.sync_views();
    // Let the first Fit on Screen centre the view before setting the test zoom.
    testing::shown(&mut app);
    app.ui.views.first_mut().unwrap().zoom = zoom;
    app
}

fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the injected resize input was not taken");
}

/// Begin the measured Alt+right-drag at the canvas centre, keeping subsequent offsets in screen points.
fn begin(app: &mut PhotocraftApp, zoom: f32) -> (WindowHost, Pos2) {
    testing::shown(app);
    let shown = testing::view(app).expect("the canvas shows a view");
    let shown_zoom = shown.zoom * f64::from(app.canvas_ppp());
    assert!((shown_zoom - f64::from(zoom)).abs() < 1e-6, "the drag must run at {zoom}x zoom, but the canvas shows {shown_zoom}x");
    let host = WindowHost::of(&testing::ctx(app));
    let start = testing::to_screen(app, [100.0, 50.0]);
    host.inject_click(egui::ViewportId::ROOT, start, PointerButton::Secondary, 1, Mods::ALT, true);
    settle(app, &host);
    (host, start)
}

fn move_to(app: &mut PhotocraftApp, host: &WindowHost, at: Pos2) {
    host.inject_move(egui::ViewportId::ROOT, at, Mods::ALT, 0.0);
    settle(app, host);
}

fn release(app: &mut PhotocraftApp, host: &WindowHost, at: Pos2) {
    host.inject_release(egui::ViewportId::ROOT, Some(at), Released::Button(PointerButton::Secondary));
    settle(app, host);
}

fn opacity(app: &PhotocraftApp) -> i32 {
    (app.session.tools.brush.opacity * 100.0).round() as i32
}

#[test]
fn sixty_points_up_then_forty_down_change_opacity_by_fifteen_then_ten_percent() {
    for zoom in [1.0, 3.0] {
        let mut app = app(zoom, false);
        let history = app.session.active().unwrap().history.past_len();
        let (host, start) = begin(&mut app, zoom);
        move_to(&mut app, &host, start + egui::vec2(0.0, -60.0));
        assert_eq!(opacity(&app), 85, "60 points up at {zoom}x zoom");
        let end = start + egui::vec2(0.0, -20.0);
        move_to(&mut app, &host, end);
        assert_eq!(opacity(&app), 95, "40 points back down at {zoom}x zoom");
        release(&mut app, &host, end);
        assert_eq!(opacity(&app), 95, "release keeps opacity");
        assert_eq!(app.session.tools.brush.hardness, 1.0);
        assert_eq!(app.session.tools.brush.size, 40.0);
        assert_eq!(app.session.active().unwrap().history.past_len(), history, "resizing paints nothing");
    }
}

#[test]
fn one_hundred_points_up_from_full_opacity_give_seventy_five_percent() {
    for zoom in [1.0, 3.0] {
        let mut app = app(zoom, false);
        let (host, start) = begin(&mut app, zoom);
        let end = start + egui::vec2(0.0, -100.0);
        move_to(&mut app, &host, end);
        release(&mut app, &host, end);
        assert_eq!(opacity(&app), 75, "100 screen points at {zoom}x zoom");
    }
}

#[test]
fn hardness_preference_and_horizontal_size_keep_their_rates() {
    let mut app = app(1.0, true);
    let (host, start) = begin(&mut app, 1.0);
    let end = start + egui::vec2(0.0, -100.0);
    move_to(&mut app, &host, end);
    release(&mut app, &host, end);
    assert_eq!((app.session.tools.brush.hardness * 100.0).round(), 75.0);
    assert_eq!(opacity(&app), 100);

    let (host, start) = begin(&mut app, 1.0);
    let end = start + egui::vec2(30.0, 0.0);
    move_to(&mut app, &host, end);
    release(&mut app, &host, end);
    assert_eq!(app.session.tools.brush.size, 100.0, "30 points right add 60 pixels");
    assert_eq!((app.session.tools.brush.hardness * 100.0).round(), 75.0);
    assert_eq!(opacity(&app), 100);
}
