//! A Content-Aware Fill crop whose added area holds another layer's content past the canvas is a
//! plain crop, measured against the reference application (#17689).
//!
//! The measured scene at a fifth of its size: a 400 x 300 document with a pixel layer active, one
//! 200 x 200 layer moved past the canvas, the frame grown 100 px to the right. Where that layer
//! reaches into the new strip the step is "Crop" with nothing synthesised; elsewhere it stays
//! "Content-aware Crop".

use photocraft_doc::{Color, Fill, Layer, LayerContent, LayerId, ShapeLayer, SmartObject, SmartSource, TextLayer};
use photocraft_geom::{Affine, Rect};
use photocraft_raster::Surface;
use serde_json::json;

use crate::Session;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// The overhanging layer's kind.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Smart,
    Pixel,
    Shape,
    Type,
}

/// A `kind` layer covering `r` (document px), blue.
fn layer(kind: Kind, fmt: photocraft_color::PixelFormat, r: Rect) -> Layer {
    let surface = || {
        let mut s = Surface::new(fmt);
        s.fill_rect(r, &photocraft_raster::from_rgba(&fmt, BLUE));
        s
    };
    match kind {
        Kind::Pixel => Layer::new("Pixels", LayerContent::Raster(surface())),
        Kind::Smart => {
            Layer::new("Photo", LayerContent::Smart(SmartObject::new(SmartSource::Linked { path: "photo.psd".into() }, Affine::IDENTITY, Some(surface()))))
        }
        Kind::Type => Layer::new("Type", LayerContent::Text(TextLayer { text: "Type".into(), cache: Some(surface()), ..Default::default() })),
        Kind::Shape => {
            let path = photocraft_vector::shapes::rect(f64::from(r.x0), f64::from(r.y0), f64::from(r.width()), f64::from(r.height()));
            Layer::new("Rectangle 1", LayerContent::Shape(ShapeLayer { path, fill: Some(Fill::Solid(Color::rgb(0.0, 0.0, 1.0))), ..Default::default() }))
        }
    }
}

/// A white Background, a red pixel layer over the whole canvas (active), and a `kind` layer at
/// `r`; magenta is the background colour. Returns the active layer.
fn scene(kind: Kind, r: Rect, width: i32, height: i32) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": width, "height": height, "background": "white"})).unwrap();
    s.execute("tools.setColors", json!({"background": "#ff00ff"})).unwrap();
    let active = s
        .edit("Fixture", |doc, _| {
            let fmt = doc.pixel_format();
            let mut red = Layer::raster("Active", fmt);
            red.surface_mut().unwrap().fill_rect(Rect::new(0, 0, width, height), &photocraft_raster::from_rgba(&fmt, RED));
            let id = red.id;
            doc.layers.push(layer(kind, fmt, r));
            doc.layers.push(red);
            Ok(id)
        })
        .unwrap();
    s.execute("layer.select", json!({"layer": active.0})).unwrap();
    (s, active)
}

/// Grows the frame by a quarter of its width to the right with Content-Aware Fill.
fn grow_right(s: &mut Session) -> String {
    let size = s.active().unwrap().doc.size;
    s.execute("image.crop", json!({"x": 0, "y": 0, "width": size.width + size.width / 4, "height": size.height, "contentAware": true})).unwrap();
    s.active().unwrap().history.entries().last().unwrap().clone()
}

fn pixel(s: &Session, id: LayerId, x: i32, y: i32) -> [f32; 4] {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().rgba(x, y)
}

#[test]
fn content_hidden_in_the_added_area_makes_a_plain_crop() {
    // 300,200..500,400 at a fifth: past the right and bottom edges, into the new strip.
    for kind in [Kind::Smart, Kind::Pixel, Kind::Shape, Kind::Type] {
        let (mut s, active) = scene(kind, Rect::new(60, 40, 100, 80), 80, 60);
        let background = s.active().unwrap().doc.background().unwrap().id;
        assert_eq!(grow_right(&mut s), "Crop", "{kind:?}");
        assert_eq!(s.active().unwrap().doc.size.width, 100, "{kind:?}: the canvas still grows");
        for y in [2, 30, 58] {
            assert_eq!(pixel(&s, background, 90, y), MAGENTA, "{kind:?}: the Background's new area takes the background colour at y {y}");
            assert_eq!(pixel(&s, active, 90, y)[3], 0.0, "{kind:?}: nothing is synthesised on the active layer at y {y}");
        }
    }
}

#[test]
fn overhangs_outside_the_added_area_keep_the_fill() {
    // The controls keep the same overhangs at half size and still run the real fill.
    let rows = [
        (Kind::Smart, Rect::new(10, 20, 30, 40), "bottom only"),
        (Kind::Smart, Rect::new(-10, 5, 10, 25), "left only"),
        (Kind::Smart, Rect::new(10, 5, 30, 25), "inside"),
        (Kind::Pixel, Rect::new(10, 20, 30, 40), "bottom only"),
    ];
    for (kind, r, case) in rows {
        let (mut s, active) = scene(kind, r, 40, 30);
        assert_eq!(grow_right(&mut s), "Content-aware Crop", "{kind:?} {case}");
        let filled = pixel(&s, active, 45, 15);
        assert!(
            filled[3] > 0.99 && filled[0] > 0.9 && filled[1] < 0.1 && filled[2] < 0.1,
            "{kind:?} {case}: the active layer's strip is synthesised from its red: {filled:?}"
        );
    }
}
