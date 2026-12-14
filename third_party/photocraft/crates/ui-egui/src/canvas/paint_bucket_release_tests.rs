//! #17744: the Paint Bucket fills when the button comes up, at the point where it went down. Holding
//! the button changes nothing; a press on the image released anywhere fills at the press point; a
//! press on the pasteboard never fills; a double-click gives two fills. The Magic Eraser, which
//! shares `click_tool`, still erases on the press. Driven through real pointer input on the canvas.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{click, move_to, press, release};
use crate::state::Tool;

const NONE: Modifiers = Modifiers::NONE;

/// A 100 × 100 document with an empty layer above a white Background, and `tool` active.
fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 100, "height": 100, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    app
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// The active layer's alpha at (x, y).
fn alpha(app: &PhotocraftApp, x: i32, y: i32) -> f32 {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().map_or(0.0, |s| s.rgba(x, y)[3])
}

fn last_step_name(app: &PhotocraftApp) -> String {
    app.session.active().unwrap().history.undo_label().unwrap_or_default().to_string()
}

#[test]
fn the_fill_waits_for_the_release_at_the_press_point() {
    let mut app = app(Tool::PaintBucket);
    let before = steps(&app);
    press(&mut app, [50.0, 50.0], NONE);
    assert_eq!((steps(&app), alpha(&app, 50, 50)), (before, 0.0), "nothing while the button is held");
    move_to(&mut app, [70.0, 70.0], NONE);
    assert_eq!((steps(&app), alpha(&app, 50, 50)), (before, 0.0), "nothing while dragging");
    release(&mut app, [70.0, 70.0], NONE);
    assert_eq!(steps(&app), before + 1, "one step on the release");
    assert_eq!(last_step_name(&app), "Paint Bucket");
    assert_eq!(alpha(&app, 50, 50), 1.0, "filled");
}

#[test]
fn a_press_on_the_image_released_on_the_pasteboard_fills_at_the_press_point() {
    let mut app = app(Tool::PaintBucket);
    let before = steps(&app);
    press(&mut app, [50.0, 50.0], NONE);
    move_to(&mut app, [-30.0, 50.0], NONE);
    release(&mut app, [-30.0, 50.0], NONE);
    assert_eq!(steps(&app), before + 1);
    assert_eq!(alpha(&app, 50, 50), 1.0);
}

#[test]
fn a_press_on_the_pasteboard_never_fills() {
    let mut app = app(Tool::PaintBucket);
    let before = steps(&app);
    press(&mut app, [-30.0, 50.0], NONE);
    move_to(&mut app, [50.0, 50.0], NONE);
    release(&mut app, [50.0, 50.0], NONE);
    assert_eq!((steps(&app), alpha(&app, 50, 50)), (before, 0.0));
}

#[test]
fn two_clicks_give_two_fills() {
    let mut app = app(Tool::PaintBucket);
    let before = steps(&app);
    click(&mut app, [50.0, 50.0], NONE);
    click(&mut app, [50.0, 50.0], NONE);
    assert_eq!(steps(&app), before + 2);
}

#[test]
fn the_magic_eraser_still_erases_on_the_press() {
    let mut app = app(Tool::MagicEraser);
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    let before = steps(&app);
    press(&mut app, [50.0, 50.0], NONE);
    assert_eq!(steps(&app), before + 1, "erased on the press");
    assert_eq!(alpha(&app, 50, 50), 0.0);
    release(&mut app, [50.0, 50.0], NONE);
    assert_eq!(steps(&app), before + 1, "nothing more on the release");
}
