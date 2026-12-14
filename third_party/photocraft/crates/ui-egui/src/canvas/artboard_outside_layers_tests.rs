use craft::behavior::CanvasView;
use craft::behavior::kurbo::Point;
use craft::ui::canvas::Pasteboard;
use egui::{Rect, pos2};
use photocraft_color::Color;
use photocraft_doc::Fill;
use photocraft_engine::Session;
use photocraft_geom::Rect as PixelRect;

use super::*;

fn in_pasteboard(doc: &Document, point: Point) -> bool {
    let screen = Rect::from_min_max(pos2(-40.0, -40.0), pos2(440.0, 340.0));
    let view = CanvasView::new(screen, Point::new(200.0, 150.0), 1.0);
    let pages: Vec<_> = doc.artboards().into_iter().map(|(_, _, board)| PageFrame::new(doc_rect(board.rect))).collect();
    let point = view.to_screen(point);
    Pasteboard::quads(&view, &pages, &uncovered(doc)).iter().any(|quad| Rect::from_points(quad).contains(point))
}

fn fill_square(session: &mut Session, x: i32, y: i32, color: &str) {
    session.execute("select.rect", json!({"x": x, "y": y, "width": 100, "height": 100})).unwrap();
    session.execute("edit.fill", json!({"color": color})).unwrap();
    session.execute("select.deselect", json!({})).unwrap();
}

#[test]
fn layer_from_background_stays_visible_around_the_artboard() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let background = session.active().unwrap().doc.background().unwrap().id;
    fill_square(&mut session, 50, 50, "#ff0000");
    session.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    fill_square(&mut session, 200, 100, "#0000ff");
    session.execute("layer.new.artboardFromLayers", json!({})).unwrap();
    let around = Point::new(100.0, 100.0);
    let on_board = Point::new(250.0, 150.0);
    let outside = Point::new(420.0, 320.0);
    assert!(!in_pasteboard(&session.active().unwrap().doc, around), "the original Background is visible");

    session.execute("layer.new.layerFromBackground", json!({})).unwrap();
    let doc = &session.active().unwrap().doc;
    assert_eq!(doc.layers[0].id, background);
    assert_eq!(doc.layers[0].name, "Layer 0");
    assert!(doc.background().is_none());
    assert!(!in_pasteboard(doc, around), "the converted pixel layer remains visible around the board");
    assert!(!in_pasteboard(doc, on_board));
    assert!(in_pasteboard(doc, outside));
    assert_eq!(photocraft_compose::render(doc, PixelRect::new(100, 100, 101, 101)).px[0], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(photocraft_compose::render(doc, PixelRect::new(250, 150, 251, 151)).px[0], [0.0, 0.0, 1.0, 1.0]);

    session.execute("layer.setProps", json!({"layer": background.0, "visible": false})).unwrap();
    assert!(in_pasteboard(&session.active().unwrap().doc, around), "hiding the layer restores the pasteboard");
}

#[test]
fn a_canvas_wide_fill_keeps_the_pasteboard_over_canvas_wide_pixels() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 400, "height": 300, "background": "transparent"})).unwrap();
    session.execute("layer.new.artboard", json!({"rect": [200, 100, 300, 200]})).unwrap();
    let mut doc = (*session.active().unwrap().doc).clone();
    let mut pixels = Layer::raster("Pixels", doc.pixel_format());
    pixels.surface_mut().unwrap().fill_rect(doc.bounds(), &[1.0, 0.0, 0.0, 1.0]);
    doc.layers.push(pixels);
    let around = Point::new(100.0, 100.0);
    assert!(!in_pasteboard(&doc, around), "bounded pixels alone open the canvas");

    let fill = Layer::new("Fill", LayerContent::Fill(Fill::Solid(Color::rgb(0.0, 1.0, 0.0))));
    doc.layers.push(fill);
    assert!(in_pasteboard(&doc, around), "the canvas-wide fill keeps the pasteboard");
    assert!(!in_pasteboard(&doc, Point::new(250.0, 150.0)), "the board remains visible");

    doc.layers.last_mut().unwrap().visible = false;
    assert!(!in_pasteboard(&doc, around), "a hidden fill leaves the raster visible");
}

#[test]
fn an_adjustment_layer_leaves_the_view_as_it_is() {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    session.execute("layer.new.artboard", json!({"rect": [200, 100, 300, 200]})).unwrap();
    let mut doc = (*session.active().unwrap().doc).clone();
    doc.layers.push(Layer::new("Invert", LayerContent::Adjustment(photocraft_doc::Adjustment::Invert)));
    let around = Point::new(100.0, 100.0);
    assert!(!in_pasteboard(&doc, around), "the Background stays open under the adjustment");

    doc.background_mut().unwrap().visible = false;
    assert!(in_pasteboard(&doc, around), "the adjustment alone does not open the canvas");
}
