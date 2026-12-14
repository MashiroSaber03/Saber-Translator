//! #11755: the Eyedropper samples the pasteboard too. A click on the area around the image sets the foreground to
//! the pasteboard's colour as drawn, whatever the Sample mode, and a drag that leaves the image takes the colour at
//! the point it reached. On the image nothing changes. Clicks and drags go through the canvas tool host, as the mouse
//! does.

use craft::color_ui::ui::SampleSource;
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A 400 × 300 document filled red, blue foreground, the Eyedropper.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#0000ff", "background": "#ffffff"})).unwrap();
    app.ui.tool = Tool::Eyedropper;
    app.sync_views();
    app
}

/// The pasteboard in a custom colour of its own (Preferences › Interface › Canvas color).
fn custom_pasteboard(app: &mut PhotocraftApp) {
    app.run("prefs.set", json!({"values": {"interface.canvasColor": "custom", "interface.canvasCustomColor": "#7a4f21"}})).unwrap();
}

fn click(app: &mut PhotocraftApp, x: f64, y: f64, mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x, y }, mods);
}

fn rgb(c: [f32; 4]) -> [u8; 3] {
    [c[0], c[1], c[2]].map(|v| (v * 255.0).round() as u8)
}

fn foreground(app: &PhotocraftApp) -> [u8; 3] {
    rgb(app.session.tools.foreground)
}

const CUSTOM: [u8; 3] = [0x7a, 0x4f, 0x21];
const BLUE: [u8; 3] = [0, 0, 255];
const RED: [u8; 3] = [255, 0, 0];

#[test]
fn a_click_on_the_pasteboard_takes_its_colour_in_every_sample_mode() {
    for source in SampleSource::ALL {
        let mut app = app();
        custom_pasteboard(&mut app);
        app.ui.tool_options.eyedropper.source = source;
        click(&mut app, -40.0, 150.0, Modifiers::NONE);
        assert_eq!(foreground(&app), CUSTOM, "{source:?}: the pasteboard as drawn");
    }
}

#[test]
fn the_themes_pasteboard_is_taken_as_drawn_too() {
    let mut app = app();
    click(&mut app, 200.0, -30.0, Modifiers::NONE);
    let canvas = app.ui.theme.tokens().canvas;
    assert_eq!(foreground(&app), [canvas.r(), canvas.g(), canvas.b()], "the theme's canvas surface");
    assert_ne!(foreground(&app), BLUE, "the click changed the foreground");
}

#[test]
fn a_drag_from_the_image_onto_the_pasteboard_ends_with_the_pasteboard_colour() {
    let mut app = app();
    custom_pasteboard(&mut app);
    tool_event(&mut app, ToolEvent::Down { x: 200.0, y: 150.0, pressure: 1.0 }, Modifiers::NONE);
    assert_eq!(foreground(&app), RED, "the press samples the image");
    tool_event(&mut app, ToolEvent::Move { x: 300.0, y: 150.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Move { x: 440.0, y: 150.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 440.0, y: 150.0 }, Modifiers::NONE);
    assert_eq!(foreground(&app), CUSTOM, "the point the drag reached wins");
}

#[test]
fn on_the_image_the_eyedropper_still_samples_the_pixels() {
    let mut app = app();
    custom_pasteboard(&mut app);
    click(&mut app, 200.0, 150.0, Modifiers::NONE);
    assert_eq!(foreground(&app), RED);
}

/// Alt (the background) outside the image is not measured: it keeps picking nothing there.
#[test]
fn an_alt_click_on_the_pasteboard_keeps_the_background() {
    let mut app = app();
    custom_pasteboard(&mut app);
    click(&mut app, -40.0, 150.0, Modifiers::ALT);
    assert_eq!(rgb(app.session.tools.background), [255, 255, 255]);
    assert_eq!(foreground(&app), BLUE);
}

/// The window's frame as the Eyedropper last grabbed it, one colour all over: the app grabs it from the window during
/// the drag; a headless run has no renderer, so the test hands it in after the press.
fn window_frame(app: &mut PhotocraftApp, color: egui::Color32) {
    app.canvas_tools.eyedropper.frame = Some(std::sync::Arc::new(egui::ColorImage::filled([4096, 4096], color)));
}

/// The document point under the window point `pos`, through the view the canvas last showed.
fn doc_at(app: &PhotocraftApp, pos: egui::Pos2) -> [f64; 2] {
    let p = crate::canvas::testing::view(app).expect("the canvas shows the document").to_doc(pos);
    [p.x, p.y]
}

fn move_screen(app: &mut PhotocraftApp, pos: egui::Pos2, mods: Modifiers) {
    let at = doc_at(app, pos);
    crate::canvas::testing::move_to(app, at, mods);
}

fn release_screen(app: &mut PhotocraftApp, pos: egui::Pos2, mods: Modifiers) {
    let at = doc_at(app, pos);
    crate::canvas::testing::release(app, at, mods);
}

/// A drag from the image to the vertical scroll bar, outside the image area and off the image: the pointer's window
/// point there.
fn drag_to_the_scroll_bar(app: &mut PhotocraftApp, mods: Modifiers) -> egui::Pos2 {
    tool_event(app, ToolEvent::Down { x: 200.0, y: 150.0, pressure: 1.0 }, mods);
    let view = crate::canvas::testing::view(app).expect("the canvas shows the document");
    view.rect.right_center() - egui::vec2(3.0, 0.0)
}

#[test]
fn a_drag_released_outside_the_image_area_takes_the_colour_the_window_shows_there() {
    let mut app = app();
    let bar = drag_to_the_scroll_bar(&mut app, Modifiers::NONE);
    assert_eq!(foreground(&app), RED, "the press samples the image");
    window_frame(&mut app, egui::Color32::from_rgb(123, 83, 83));
    move_screen(&mut app, bar, Modifiers::NONE);
    assert_eq!(foreground(&app), [123, 83, 83], "the drag follows the window's colour under the pointer");
    window_frame(&mut app, egui::Color32::from_rgb(10, 200, 30));
    release_screen(&mut app, bar, Modifiers::NONE);
    assert_eq!(foreground(&app), [10, 200, 30], "the release point wins");
}

/// Alt outside the document is not measured: an Alt drag outside the image area keeps today's behaviour.
#[test]
fn an_alt_drag_outside_the_image_area_reads_no_window_colour() {
    let mut app = app();
    let alt = Modifiers::ALT;
    let bar = drag_to_the_scroll_bar(&mut app, alt);
    window_frame(&mut app, egui::Color32::from_rgb(123, 83, 83));
    move_screen(&mut app, bar, alt);
    release_screen(&mut app, bar, alt);
    assert_eq!(rgb(app.session.tools.background), RED, "the press took the image for the background, and nothing after it");
    assert_eq!(foreground(&app), BLUE);
}

/// A drag that leaves the image area with the image still under the pointer scrolls a step first, which takes the
/// pointer off the image: that point decides, so the foreground takes the window's colour there.
#[test]
fn a_drag_the_scroll_takes_off_the_image_takes_the_window_colour() {
    let mut app = app();
    // Overscroll lets the view pan the image's edge past the image area, under the scroll bar.
    app.session.prefs.edit(|prefs| prefs.tools.overscroll = true);
    crate::canvas::testing::shown(&mut app);
    let view = crate::canvas::testing::view(&app).expect("the canvas shows the document");
    let bar = view.rect.right_center() - egui::vec2(3.0, 0.0);
    // Pan so the image's last column lies under the scroll bar, at the point the pointer will reach (a whole number of
    // pixels, as the view shows its centre on the pixel grid).
    let shift = 399.0 - doc_at(&app, bar)[0];
    if let Some(i) = app.session.active_index() {
        let v = &mut app.ui.views[i];
        v.center[0] += shift as f32;
        v.clear_pending();
    }
    crate::canvas::testing::shown(&mut app);
    let before = doc_at(&app, bar);
    assert!(before[0] < 400.0, "the image is under the pointer before the drag scrolls: {before:?}");
    let press = doc_at(&app, bar - egui::vec2(60.0, 0.0));
    crate::canvas::testing::press(&mut app, press, Modifiers::NONE);
    assert_eq!(foreground(&app), RED, "the press samples the image");
    window_frame(&mut app, egui::Color32::from_rgb(123, 83, 83));
    move_screen(&mut app, bar, Modifiers::NONE);
    // The move's own pass takes the colour; a later pass would sample the scrolled view anew.
    let taken = foreground(&app);
    crate::canvas::testing::shown(&mut app);
    assert!(doc_at(&app, bar)[0] >= 400.0, "the drag scrolled the image out from under the pointer");
    assert_eq!(taken, [123, 83, 83], "the move takes the window's colour at the point after the scroll");
}
