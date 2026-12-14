//! #17325: Convert to Frame with a new width or height resizes the frame around the layer's centre, as the reference
//! application does; without either the frame keeps the layer's bounds.

use super::*;

/// A 400 × 200 document with a shape layer "Rect" covering 200..280 × 60..120.
fn rect_layer() -> (Session, u64) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 200})).unwrap();
    let r = s.execute("shape.create", json!({"kind": "rect", "rect": [200, 60, 80, 60], "fill": "#e07020"})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    s.execute("layer.setProps", json!({"layer": id, "name": "Rect"})).unwrap();
    (s, id)
}

/// The frame's rect as (x0, x1, y0, y1).
fn frame_rect(s: &Session, id: u64) -> (f64, f64, f64, f64) {
    let l = s.active().unwrap().doc.layer(LayerId(id)).unwrap();
    let [w, _, _, h, x, y] = l.frame.as_ref().expect("a frame").transform.m;
    (x, x + w, y, y + h)
}

#[test]
fn the_layer_has_the_measured_bounds() {
    let (mut s, id) = rect_layer();
    s.execute("layer.frame.convert", json!({"layer": id})).unwrap();
    assert_eq!(frame_rect(&s, id), (200.0, 280.0, 60.0, 120.0), "without width or height the frame keeps the layer bounds");
}

#[test]
fn a_new_width_grows_around_the_centre() {
    let (mut s, id) = rect_layer();
    let r = s.execute("layer.frame.convert", json!({"layer": id, "name": "MyFrame", "width": 160})).unwrap();
    assert_eq!(r["name"], "MyFrame");
    assert_eq!(frame_rect(&s, id), (160.0, 320.0, 60.0, 120.0));
}

#[test]
fn a_new_height_grows_around_the_centre() {
    let (mut s, id) = rect_layer();
    s.execute("layer.frame.convert", json!({"layer": id, "height": 100})).unwrap();
    assert_eq!(frame_rect(&s, id), (200.0, 280.0, 40.0, 140.0));
}

#[test]
fn both_shrink_around_the_centre_and_the_mask_follows() {
    let (mut s, id) = rect_layer();
    s.execute("layer.frame.convert", json!({"layer": id, "width": 40, "height": 20})).unwrap();
    assert_eq!(frame_rect(&s, id), (220.0, 260.0, 80.0, 100.0));
    let l = s.active().unwrap().doc.layer(LayerId(id)).unwrap();
    let path = &l.vector_mask.as_ref().unwrap().path;
    let coverage = |x: i32, y: i32| photocraft_vector::path_coverage(path, photocraft_geom::Rect::new(x, y, x + 1, y + 1))[0];
    assert_eq!(coverage(240, 90), 1.0, "the centre is inside");
    assert_eq!(coverage(210, 90), 0.0, "the old left edge is outside");
}
