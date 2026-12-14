//! After an Alt segment the Magnetic Lasso keeps a straight line to the pointer until the next plain click, also once
//! Alt is released (#19896).

use craft::behavior::kurbo::Point;
use egui::Modifiers;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A black square from (50, 40) to (130, 110) on a white 200 x 150 document, the Magnetic Lasso, 100 % zoom.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 150})).unwrap();
    app.sync_views();
    app.session
        .edit("paint", |doc, _| {
            let bg = doc.layers[0].surface_mut().unwrap();
            bg.fill_rect(Rect::new(0, 0, 200, 150), &[1.0, 1.0, 1.0, 1.0]);
            bg.fill_rect(Rect::new(50, 40, 130, 110), &[0.0, 0.0, 0.0, 1.0]);
            Ok(())
        })
        .unwrap();
    app.ui.tool = Tool::MagneticLasso;
    app
}

fn down(app: &mut PhotocraftApp, (x, y): (f64, f64), m: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
}

fn to(app: &mut PhotocraftApp, (x, y): (f64, f64), m: Modifiers) {
    tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, m);
}

fn up(app: &mut PhotocraftApp, (x, y): (f64, f64), m: Modifiers) {
    tool_event(app, ToolEvent::Up { x, y }, m);
}

fn click(app: &mut PhotocraftApp, at: (f64, f64), m: Modifiers) {
    down(app, at, m);
    up(app, at, m);
}

/// The live segment and the outline's last point.
fn live_and_last(app: &PhotocraftApp) -> (Vec<Point>, Point) {
    let o = app.canvas_tools.selection.magnetic.outline().expect("an outline is open");
    (o.live.to_vec(), *o.path.last().expect("a first point"))
}

fn near(a: Point, (x, y): (f64, f64)) -> bool {
    a.distance(Point::new(x, y)) < 0.01
}

/// An outline begun just above the square's top edge, traced along it to (90, 37).
fn along_the_top() -> Box<PhotocraftApp> {
    let mut app = app();
    click(&mut app, (52.0, 37.0), Modifiers::NONE);
    for x in [60.0, 70.0, 80.0, 90.0] {
        to(&mut app, (x, 37.0), Modifiers::NONE);
    }
    app
}

/// 3 px right of the square's right edge: edge tracing ends on the edge (x = 130), a straight line at the pointer.
const RIGHT: (f64, f64) = (133.0, 80.0);

/// The live segment is the straight line from `from` to `pointer`.
fn assert_straight(app: &PhotocraftApp, from: (f64, f64), pointer: (f64, f64), case: &str) {
    let (live, _) = live_and_last(app);
    assert!(live.len() == 2 && near(live[0], from) && near(live[1], pointer), "{case}: a straight line from {from:?} to {pointer:?}, got {live:?}");
}

#[test]
fn an_alt_click_keeps_a_straight_line_after_alt_is_released() {
    let mut app = along_the_top();
    click(&mut app, (90.0, 37.0), Modifiers::ALT);
    for (k, at) in [(95.0, 60.0), RIGHT].into_iter().enumerate() {
        to(&mut app, at, Modifiers::NONE);
        assert_straight(&app, (90.0, 37.0), at, &format!("move {k} after the Alt+click, Alt released"));
    }
    // The next plain click fastens the end of the straight line, and edge tracing resumes from there.
    click(&mut app, RIGHT, Modifiers::NONE);
    let (_, last) = live_and_last(&app);
    assert!(near(last, RIGHT), "the click fastens the line's end: {last:?}");
    to(&mut app, (133.0, 100.0), Modifiers::NONE);
    let (live, _) = live_and_last(&app);
    let end = live.last().copied().expect("a live segment");
    assert!((end.x - 130.0).abs() < 1.0, "edge tracing again, on the right edge: {live:?}");
}

#[test]
fn an_alt_drag_released_with_alt_held_keeps_a_straight_line() {
    let mut app = along_the_top();
    down(&mut app, (90.0, 37.0), Modifiers::ALT);
    for at in [(100.0, 30.0), (110.0, 30.0)] {
        to(&mut app, at, Modifiers::ALT);
    }
    up(&mut app, (110.0, 30.0), Modifiers::ALT);
    to(&mut app, RIGHT, Modifiers::NONE);
    assert_straight(&app, (110.0, 30.0), RIGHT, "after an Alt+drag released with Alt held");
}

#[test]
fn alt_pressed_during_a_drag_still_draws_freehand_and_goes_back_to_the_edges() {
    let mut app = along_the_top();
    down(&mut app, (90.0, 37.0), Modifiers::NONE);
    to(&mut app, (100.0, 37.0), Modifiers::NONE);
    for at in [(110.0, 25.0), (120.0, 25.0)] {
        to(&mut app, at, Modifiers::ALT);
    }
    let (_, last) = live_and_last(&app);
    assert!(near(last, (120.0, 25.0)), "freehand follows the pointer: {last:?}");
    // Alt released before the button: the edges again.
    to(&mut app, (125.0, 25.0), Modifiers::NONE);
    up(&mut app, (125.0, 25.0), Modifiers::NONE);
    to(&mut app, RIGHT, Modifiers::NONE);
    let (live, _) = live_and_last(&app);
    let end = live.last().copied().expect("a live segment");
    assert!((end.x - 130.0).abs() < 1.0, "edge tracing after the freehand segment: {live:?}");
}

#[test]
fn alt_pressed_during_a_drag_and_held_at_release_goes_back_to_the_edges() {
    let mut app = along_the_top();
    down(&mut app, (90.0, 37.0), Modifiers::NONE);
    to(&mut app, (100.0, 37.0), Modifiers::NONE);
    for at in [(110.0, 25.0), (120.0, 25.0)] {
        to(&mut app, at, Modifiers::ALT);
    }
    // The button comes up with Alt still held: only a gesture pressed with Alt goes straight.
    up(&mut app, (120.0, 25.0), Modifiers::ALT);
    to(&mut app, RIGHT, Modifiers::NONE);
    let (live, _) = live_and_last(&app);
    let end = live.last().copied().expect("a live segment");
    assert!((end.x - 130.0).abs() < 1.0, "edge tracing after a plain drag released with Alt held: {live:?}");
}
