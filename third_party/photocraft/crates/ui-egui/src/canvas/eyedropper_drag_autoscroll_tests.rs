//! #17713: an Eyedropper drag past the edge of the image area scrolls the view one step per pointer move, as the
//! reference application does: no timer, so a pointer held still does not scroll; a release outside scrolls once more;
//! the scroll bars lie outside the image area. The drags go through the canvas tool host, as the mouse does.

use craft::behavior::CanvasView;
use egui::{Modifiers, Pos2, Vec2, vec2};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{self, shown};
use crate::state::Tool;

/// A 4000 × 3000 document at 100 %, larger than the window, with `tool` selected.
fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 4000, "height": 3000})).unwrap();
    app.run("view.actualPixels", json!({})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    shown(&mut app);
    app
}

fn view(app: &PhotocraftApp) -> CanvasView {
    testing::view(app).expect("the canvas shows the document")
}

/// The view's right edge: past it, and over the vertical scroll bar inside it, the pointer is outside the image area.
fn image_right(app: &PhotocraftApp) -> f32 {
    view(app).rect.right()
}

/// The document point under the window point `pos`, through the view the canvas last showed.
fn doc_at(app: &PhotocraftApp, pos: Pos2) -> [f64; 2] {
    let p = view(app).to_doc(pos);
    [p.x, p.y]
}

fn press_at(app: &mut PhotocraftApp, pos: Pos2) {
    let at = doc_at(app, pos);
    testing::press(app, at, Modifiers::NONE);
    shown(app);
}

fn move_at(app: &mut PhotocraftApp, pos: Pos2) {
    let at = doc_at(app, pos);
    testing::move_to(app, at, Modifiers::NONE);
    shown(app);
}

fn release_at(app: &mut PhotocraftApp, pos: Pos2) {
    let at = doc_at(app, pos);
    testing::release(app, at, Modifiers::NONE);
    shown(app);
}

/// How far the view moved since `from`, in screen points.
fn scrolled(app: &PhotocraftApp, from: CanvasView) -> Vec2 {
    let now = view(app);
    vec2(((now.center.x - from.center.x) * now.zoom) as f32, ((now.center.y - from.center.y) * now.zoom) as f32)
}

/// Two moves 1 point apart at `x` on the view's middle line; returns the scroll per move.
fn two_moves(app: &mut PhotocraftApp, x: f32) -> Vec2 {
    let before = view(app);
    let y = before.rect.center().y;
    move_at(app, Pos2::new(x, y));
    move_at(app, Pos2::new(x + 1.0, y));
    scrolled(app, before) / 2.0
}

#[test]
fn each_move_past_the_edge_scrolls_a_step_that_grows_with_the_distance() {
    let mut app = app(Tool::Eyedropper);
    let start = view(&app);
    press_at(&mut app, start.rect.center());
    let edge = image_right(&app);
    assert_eq!(two_moves(&mut app, edge - 60.0), Vec2::ZERO, "inside the image area nothing scrolls");
    let bar = two_moves(&mut app, edge - 3.0);
    assert!(bar.x > 0.0, "the scroll bar lies outside the image area: {bar:?}");
    let near = two_moves(&mut app, edge + 10.0);
    let far = two_moves(&mut app, edge + 40.0);
    assert!(near.x > 0.0 && far.x > near.x, "further past the edge scrolls further: {near:?} then {far:?}");
    assert_eq!(near.y, 0.0, "only the axis past its edge scrolls");
}

#[test]
fn a_pointer_held_still_past_the_edge_does_not_scroll_and_a_release_there_scrolls_once_more() {
    let mut app = app(Tool::Eyedropper);
    let start = view(&app);
    press_at(&mut app, start.rect.center());
    let outside = Pos2::new(image_right(&app) + 40.0, start.rect.center().y);
    move_at(&mut app, outside);
    let held = view(&app);
    for _ in 0..5 {
        shown(&mut app);
    }
    assert_eq!(scrolled(&app, held), Vec2::ZERO, "no timer: a pointer held still does not scroll");
    release_at(&mut app, outside);
    assert!(scrolled(&app, held).x > 0.0, "the release outside scrolls one more step");
    let up = view(&app);
    move_at(&mut app, outside + vec2(1.0, 0.0));
    assert_eq!(scrolled(&app, up), Vec2::ZERO, "with the button up nothing scrolls");
}

#[test]
fn the_foreground_follows_the_document_pixel_under_the_pointer_while_it_scrolls() {
    let mut app = app(Tool::Eyedropper);
    // The document's right half is green, its left half white; the view starts on the left half.
    app.run("select.rect", json!({"x": 2000, "y": 0, "width": 2000, "height": 3000})).unwrap();
    app.run("edit.fill", json!({"color": "#00ff00"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    let left = view(&app);
    let i = app.session.active_index().unwrap();
    app.ui.views[i].center = [1200.0, 1500.0];
    app.ui.views[i].clear_pending();
    shown(&mut app);
    let start = view(&app);
    assert!(start.to_doc(Pos2::new(image_right(&app) + 40.0, start.rect.center().y)).x < 2000.0, "the pointer starts over white: {left:?}");
    press_at(&mut app, start.rect.center());
    let outside = Pos2::new(image_right(&app) + 60.0, start.rect.center().y);
    for k in 0..200 {
        move_at(&mut app, outside + vec2(0.0, (k % 2) as f32));
        if view(&app).to_doc(outside).x > 2100.0 {
            break;
        }
    }
    let [r, g, b, _] = app.session.tools.foreground;
    assert_eq!([r, g, b], [0.0, 1.0, 0.0], "the view scrolled the green half under the pointer and the foreground followed it");
}
