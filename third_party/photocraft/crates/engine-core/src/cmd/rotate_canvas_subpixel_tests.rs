//! #14471: Image > Image Rotation > Arbitrary puts the turned image at the top-left of its
//! unrounded bounding box, so the pixel that rounding the canvas size up adds lands on the right
//! and the bottom, as the reference application does. Canvas sizes are not part of this.
//!
//! Test document of the epic: 400 x 300, background colour magenta (#ff00ff), a white Background
//! with a red square at 0,0 and, on a layer "Top", a green 50 x 50 square at 175,125 (the middle).
//!
//! The edge resampling (the value one pixel in from the edge at 30 degrees and the top bounds at
//! 1, 10 and 45 degrees) is not reachable by placement; those values are pinned as they come out
//! (see #16568, which starts from them).

use super::*;
use photocraft_color::ColorMode;

const ARBITRARY: &str = "image.rotation.arbitrary";

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    s.execute("tools.setColors", json!({"background": "#ff00ff"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.edit("Fixture", |doc, active| {
        let background = doc.background_mut().unwrap().surface_mut().unwrap();
        let red = photocraft_raster::from_rgba(&background.format(), [1.0, 0.0, 0.0, 1.0]);
        background.fill_rect(Rect::new(0, 0, 40, 40), &red);
        let top = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let green = photocraft_raster::from_rgba(&top.format(), [0.0, 1.0, 0.0, 1.0]);
        top.fill_rect(Rect::new(175, 125, 225, 175), &green);
        Ok(())
    })
    .unwrap();
    s
}

fn turned(angle: f64, interpolation: &str) -> Session {
    let mut s = session();
    s.execute(ARBITRARY, json!({"angle": angle, "interpolation": interpolation})).unwrap();
    s
}

/// The flattened pixel at `(x, y)` as 8-bit values.
fn pixel(s: &Session, x: i32, y: i32) -> [i32; 3] {
    let doc = &s.active().unwrap().doc;
    let flat = photocraft_compose::flatten(doc);
    let i = (y - flat.rect.y0) as usize * flat.rect.width() as usize + (x - flat.rect.x0) as usize;
    let p = flat.px[i];
    [0, 1, 2].map(|c| (p[c] * 255.0).round() as i32)
}

fn top_bounds(s: &Session) -> Rect {
    let doc = &s.active().unwrap().doc;
    doc.walk().into_iter().find(|(_, _, l)| l.name == "Top").and_then(|(_, _, l)| l.surface().map(|c| c.content_bounds())).unwrap()
}

fn near(got: i32, want: i32, tol: i32) -> bool {
    (got - want).abs() <= tol
}

/// Done when: 359.99 degrees leaves pixel (0,0) almost all of the red square (reference 255,0,14);
/// on main it is mostly background (255,0,193).
#[test]
fn a_tiny_turn_keeps_the_corner_pixel_red() {
    let s = turned(359.99, "bilinear");
    let p = pixel(&s, 0, 0);
    assert!(near(p[0], 255, 10) && near(p[1], 0, 10) && near(p[2], 14, 10), "corner pixel {p:?}");
}

/// Done when: at 30 degrees Bilinear the green square's edge on row y 230 reads 204 in red and
/// blue at x 218, and the canvas is the size it was.
#[test]
fn thirty_degrees_places_the_square_edge_where_the_reference_does() {
    let s = turned(30.0, "bilinear");
    assert_eq!((s.active().unwrap().doc.size.width, s.active().unwrap().doc.size.height), (497, 460));
    let p = pixel(&s, 218, 230);
    assert!(near(p[0], 204, 10) && near(p[2], 204, 10) && p[1] == 255, "x218 {p:?}");
    // The next pixel is greener still, as in the reference; its exact value belongs to the edge
    // resampling (#16568) and is pinned only to the band the placement gives.
    let q = pixel(&s, 219, 230);
    assert!(q[0] < p[0] && q[2] < p[2], "x219 {q:?} is not greener than x218 {p:?}");
    assert!(near(q[0], 46, 8), "x219 {q:?}");
}

/// The top bounds of the turned square at 1, 10 and 45 degrees, pinned as they come out with the
/// placement (the reference reads 178,128,229,179 / 194,153,252,211 / 212,212,283,283; the
/// footprint that closes the gap is #16568).
#[test]
fn the_top_bounds_are_pinned_as_they_come_out() {
    for (angle, want) in [(1.0, [177, 128, 229, 179]), (10.0, [194, 153, 252, 212]), (45.0, [211, 211, 284, 284])] {
        let b = top_bounds(&turned(angle, "bilinear"));
        assert_eq!([b.x0, b.y0, b.x1, b.y1], want, "{angle} degrees");
    }
}

/// The Color Sampler points use the placement the pixels use: a point on the corner pixel of the
/// 359.99 degree turn stays on it (main drifted it to about 0.97, 1.03).
#[test]
fn color_sampler_points_turn_with_the_pixels() {
    let mut s = session();
    s.active_mut().unwrap().color_samplers = vec![[0.5, 0.5], [200.5, 150.5]];
    s.execute(ARBITRARY, json!({"angle": 359.99})).unwrap();
    let points = &s.active().unwrap().color_samplers;
    assert_eq!(points.len(), 2);
    for (got, want) in points.iter().zip([[0.5, 0.5], [200.5, 150.5]]) {
        assert!((got[0] - want[0]).abs() < 0.2 && (got[1] - want[1]).abs() < 0.2, "{got:?} moved from {want:?}");
    }
}

/// Not measured, so unchanged: Indexed documents, artboard documents and the turned Crop and
/// Straighten keep the turn about the middle of the rounded canvas, which leaves the corner pixel
/// of a 359.99 degree turn mostly background.
#[test]
fn unmeasured_cases_keep_the_centred_placement() {
    let mut straighten = session();
    rotate_arbitrary_with(&mut straighten, &json!({"angle": 359.99, "interpolation": "bilinear"}), false, false).unwrap();
    assert!(pixel(&straighten, 0, 0)[2] > 100, "Straighten moved: {:?}", pixel(&straighten, 0, 0));

    let mut artboards = session();
    artboards.execute("layer.new.artboard", json!({"rect": [0, 0, 100, 80]})).unwrap();
    artboards.execute(ARBITRARY, json!({"angle": 359.99, "interpolation": "bilinear"})).unwrap();
    assert!(pixel(&artboards, 0, 0)[2] > 100, "an artboard document moved: {:?}", pixel(&artboards, 0, 0));

    // An Indexed document keeps the centred placement too (the turn itself is the same code).
    let mut indexed = session();
    indexed.execute("layer.flattenImage", json!({})).unwrap();
    indexed.execute("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none", "transparency": false})).unwrap();
    assert_eq!(indexed.active().unwrap().doc.mode, ColorMode::Indexed);
    assert!(!turn_sits_flush(&indexed.active().unwrap().doc));
    assert!(!turn_sits_flush(&artboards.active().unwrap().doc));
    assert!(turn_sits_flush(&session().active().unwrap().doc));
}
