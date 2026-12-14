//! #18143: a Rectangular Marquee Fixed Size box placed near the canvas edge is moved inside the
//! canvas at full size instead of being cut off; one larger than the canvas covers it on that axis.

use egui::Modifiers;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// An 800 x 600 document, the Rectangular Marquee in Fixed Size `w` x `h`, snapping off so the
/// clicks land where they are sent.
fn app(w: f32, h: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::RectMarquee;
    let o = &mut app.ui.tool_options;
    (o.marquee_style, o.marquee_width, o.marquee_height) = ("fixedSize".into(), w, h);
    app
}

fn click(app: &mut PhotocraftApp, p: [f64; 2], m: Modifiers) {
    tool_event(app, ToolEvent::Down { x: p[0], y: p[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: p[0], y: p[1] }, m);
}

fn bounds(app: &PhotocraftApp) -> Rect {
    app.session.active().unwrap().doc.selection.as_ref().map_or(Rect::EMPTY, |s| s.content_bounds())
}

fn step(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.undo_label().map(str::to_string)
}

#[test]
fn a_box_clicked_near_the_edge_moves_inside_at_full_size() {
    let mut app = app(100.0, 50.0);
    click(&mut app, [780.0, 580.0], Modifiers::NONE);
    assert_eq!(bounds(&app), Rect::new(700, 550, 800, 600), "pushed inside, not cut to 20 x 20");
    assert_eq!(step(&app).as_deref(), Some("Rectangular Marquee"));

    // The same past the left and top edges (an Alt-click centred on a point near the corner).
    let mut app = self::app(100.0, 50.0);
    click(&mut app, [10.0, 10.0], Modifiers::ALT);
    let got = bounds(&app);
    assert_eq!((got.width(), got.height()), (100, 50), "full size: {got:?}");
    assert!(got.x0 >= 0 && got.y0 >= 0, "inside the canvas: {got:?}");
}

#[test]
fn a_box_larger_than_the_canvas_covers_it() {
    let mut app = app(1000.0, 1000.0);
    click(&mut app, [100.0, 100.0], Modifiers::NONE);
    assert_eq!(bounds(&app), Rect::new(0, 0, 800, 600));

    // Larger on one axis only: that axis covers the canvas, the other keeps the click.
    let mut app = self::app(1000.0, 50.0);
    click(&mut app, [100.0, 100.0], Modifiers::NONE);
    assert_eq!(bounds(&app), Rect::new(0, 100, 800, 150));
}

#[test]
fn alt_clicks_are_centred_and_moved_inside() {
    let mut app = app(100.0, 50.0);
    click(&mut app, [400.0, 300.0], Modifiers::ALT);
    assert_eq!(bounds(&app), Rect::new(350, 275, 450, 325), "fully inside: centred on the click, unchanged");

    let mut app = self::app(100.0, 50.0);
    click(&mut app, [780.0, 580.0], Modifiers::ALT);
    assert_eq!(bounds(&app), Rect::new(700, 550, 800, 600));
}

#[test]
fn a_box_released_near_the_edge_after_a_drag_moves_inside() {
    let mut app = app(100.0, 50.0);
    let m = Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 200.0, y: 200.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 300.0, y: 300.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 760.0, y: 590.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x: 760.0, y: 590.0 }, m);
    assert_eq!(bounds(&app), Rect::new(700, 550, 800, 600));
}

#[test]
fn boxes_fully_inside_are_unchanged() {
    let mut app = app(100.0, 50.0);
    click(&mut app, [200.0, 200.0], Modifiers::NONE);
    assert_eq!(bounds(&app), Rect::new(200, 200, 300, 250));

    let mut app = self::app(100.0, 50.0);
    let m = Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 200.0, y: 200.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 250.0, y: 250.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 300.0, y: 300.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x: 300.0, y: 300.0 }, m);
    assert_eq!(bounds(&app), Rect::new(300, 300, 400, 350), "top-left at the release point");
}

/// A box with a fractional origin and size near the right edge stays inside the canvas at the full
/// width it has in the middle: fitting before rounding sent x 790, width 11 (right edge 801), and
/// the engine cut the pixel past the canvas.
#[test]
fn a_fractional_box_near_the_edge_stays_inside_at_full_width() {
    use super::{SelectionOperation, SelectionShape, run_commit};
    use craft::behavior::kurbo::Rect as BoxRect;
    let commit = |x0: f64| {
        let mut app = app(10.5, 10.0);
        run_commit(&mut app, Tool::RectMarquee, SelectionShape::Rectangle(BoxRect::new(x0, 100.0, x0 + 10.5, 110.0)), SelectionOperation::New);
        bounds(&app)
    };
    let middle = commit(200.5);
    let edge = commit(789.5);
    assert!(edge.x1 <= 800, "inside the canvas: {edge:?}");
    assert_eq!(edge.width(), middle.width(), "full width at the edge: {edge:?} vs {middle:?}");
}
