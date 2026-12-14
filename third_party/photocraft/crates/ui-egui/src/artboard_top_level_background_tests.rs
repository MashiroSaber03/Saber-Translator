//! Canvas surround for an artboard document with a converted Background (#17309).

use craft::behavior::CanvasView;
use craft::behavior::kurbo::{Point, Rect as DocRect};
use craft::ui::canvas::{PageFrame, Pasteboard};
use egui::{Rect, pos2};
use photocraft_doc::Document;
use photocraft_engine::Session;
use photocraft_geom::Rect as PixelRect;
use serde_json::json;

use super::{doc_rect, uncovered};

fn in_pasteboard(doc: &Document, point: Point) -> bool {
    let screen = Rect::from_min_max(pos2(-40.0, -40.0), pos2(340.0, 240.0));
    let view = CanvasView::new(screen, Point::new(150.0, 100.0), 1.0);
    let pages: Vec<_> = doc.artboards().into_iter().map(|(_, _, board)| PageFrame::new(doc_rect(board.rect))).collect();
    let point = view.to_screen(point);
    Pasteboard::quads(&view, &pages, &uncovered(doc)).iter().any(|quad| Rect::from_points(quad).contains(point))
}

#[test]
fn a_converted_background_shows_around_the_board_but_stops_at_the_canvas() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 300, "height": 200, "background": "transparent"})).unwrap();
    let layer = session.active().unwrap().active_layer.unwrap();
    session.execute("select.rect", json!({"x": 20, "y": 20, "width": 40, "height": 40})).unwrap();
    session.execute("edit.fill", json!({"color": "#c81e1e"})).unwrap();
    session.execute("select.deselect", json!({})).unwrap();
    let board = session.execute("layer.new.artboardFromLayers", json!({})).unwrap()["layer"].as_u64().unwrap();
    session.execute("layer.artboard.set", json!({"layer": board, "background": "white"})).unwrap();
    let around = Point::new(200.0, 150.0);
    let on_board = Point::new(30.0, 30.0);
    let outside = Point::new(320.0, 220.0);
    let doc = &session.active().unwrap().doc;
    assert!(doc.background().is_none());
    assert_eq!(doc.artboards()[0].2.rect, PixelRect::new(20, 20, 60, 60));
    assert!(in_pasteboard(doc, around));
    assert!(!in_pasteboard(doc, on_board));

    session.tools.background = [0.0, 200.0 / 255.0, 0.0, 1.0];
    session.execute("layer.new.backgroundFromLayer", json!({"layer": layer.0})).unwrap();
    let doc = &session.active().unwrap().doc;
    assert_eq!(doc.bounds(), PixelRect::new(0, 0, 300, 200));
    assert!(doc.is_background(layer));
    assert_eq!(uncovered(doc), [DocRect::new(0.0, 0.0, 300.0, 200.0)]);
    assert!(!in_pasteboard(doc, around), "the actual pasteboard quads leave the Background open");
    assert!(!in_pasteboard(doc, on_board));
    assert!(in_pasteboard(doc, outside), "the real pasteboard beyond the canvas is still covered");

    let green = photocraft_compose::render(doc, PixelRect::new(200, 150, 201, 151)).px[0];
    assert!(green[0] < 0.01 && green[1] > 0.5 && green[2] < 0.01 && green[3] > 0.99, "{green:?}");
    let white = photocraft_compose::render(doc, PixelRect::new(30, 30, 31, 31)).px[0];
    assert!(white.iter().all(|channel| *channel > 0.99), "the board remains white above it: {white:?}");

    session.execute("layer.setProps", json!({"layer": layer.0, "visible": false})).unwrap();
    assert!(in_pasteboard(&session.active().unwrap().doc, around), "a hidden Background leaves the usual pasteboard");
}
