//! #18282: Layer › Align › Vertical Centers and Horizontal Centers put a layer at the reference's centre minus half the
//! layer's size, and a half pixel rounds towards the right and down, as measured in the reference application. It
//! rounded towards the left and up, which left the layer one pixel off. A selection that is not a plain rectangle
//! was not measured as the reference and keeps the rounding it had.

use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

/// The two layers of the measurement: A is 40 x 40, B is 61 x 31.
const A: Rect = Rect::new(20, 30, 60, 70);
const B: Rect = Rect::new(150, 100, 211, 131);

fn session(width: u32, height: u32, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": width, "height": height, "depth": depth})).unwrap();
    s
}

/// A new pixel layer with an opaque rectangle.
fn rect_layer(s: &mut Session, r: Rect) -> LayerId {
    let id = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(r, &[1.0, 0.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    id
}

fn select(s: &mut Session, ids: &[LayerId]) {
    s.execute("layer.select", json!({"layer": ids[0].0})).unwrap();
    for id in &ids[1..] {
        s.execute("layer.select", json!({"layer": id.0, "mode": "toggle"})).unwrap();
    }
}

/// A document with the layers A and B, both selected.
fn a_and_b(width: u32, height: u32, depth: u32) -> (Session, LayerId, LayerId) {
    let mut s = session(width, height, depth);
    let (a, b) = (rect_layer(&mut s, A), rect_layer(&mut s, B));
    select(&mut s, &[a, b]);
    (s, a, b)
}

fn bounds(s: &Session, id: LayerId) -> Rect {
    s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().content_bounds()
}

fn selection_bounds(s: &Session) -> Rect {
    s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds()
}

#[test]
fn centres_round_a_half_pixel_towards_the_right_and_down() {
    for depth in [8, 16, 32] {
        // The union is y 30..131, centre 80.5: A, 40 tall, belongs at 60.5 and B, 31 tall, at 65.
        let (mut s, a, b) = a_and_b(400, 300, depth);
        s.execute("layer.align.verticalCenters", json!({})).unwrap();
        assert_eq!([bounds(&s, a), bounds(&s, b)], [Rect::new(20, 61, 60, 101), Rect::new(150, 65, 211, 96)], "{depth}-bit");
        // The union is x 20..211, centre 115.5: A, 40 wide, belongs at 95.5 and B, 61 wide, at 85.
        let (mut s, a, b) = a_and_b(400, 300, depth);
        s.execute("layer.align.horizontalCenters", json!({})).unwrap();
        assert_eq!([bounds(&s, a), bounds(&s, b)], [Rect::new(96, 30, 136, 70), Rect::new(85, 100, 146, 131)], "{depth}-bit");
    }
}

/// The half pixel rounds down the canvas whether the layer comes from above or from below.
#[test]
fn a_layer_lands_on_the_same_row_from_above_and_from_below() {
    // The union is y 30..70, centre 50: a layer 31 tall belongs at 34.5.
    for top in [32, 38] {
        let mut s = session(400, 300, 8);
        let layers = [rect_layer(&mut s, A), rect_layer(&mut s, Rect::new(150, top, 211, top + 31))];
        select(&mut s, &layers);
        s.execute("layer.align.verticalCenters", json!({})).unwrap();
        assert_eq!([bounds(&s, layers[0]), bounds(&s, layers[1])], [A, Rect::new(150, 35, 211, 66)], "from top {top}");
    }
}

#[test]
fn centres_round_the_same_way_against_a_rectangular_selection() {
    // (100,50)-(301,251): centre y 150.5, so A belongs at 130.5 and B at 135.
    for depth in [8, 16, 32] {
        let (mut s, a, b) = a_and_b(400, 300, depth);
        s.execute("select.rect", json!({"x": 100, "y": 50, "width": 201, "height": 201})).unwrap();
        s.execute("layer.align.verticalCenters", json!({})).unwrap();
        assert_eq!([bounds(&s, a), bounds(&s, b)], [Rect::new(20, 131, 60, 171), Rect::new(150, 135, 211, 166)], "{depth}-bit");
    }
}

#[test]
fn the_rounding_is_the_same_for_each_named_reference() {
    // `layers`: the selection is there, but the layers align to each other.
    let (mut s, a, _) = a_and_b(400, 300, 8);
    s.execute("select.rect", json!({"x": 100, "y": 50, "width": 201, "height": 201})).unwrap();
    s.execute("layer.align.verticalCenters", json!({"to": "layers"})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(20, 61, 60, 101));
    // `selection`.
    let (mut s, a, _) = a_and_b(400, 300, 8);
    s.execute("select.rect", json!({"x": 100, "y": 50, "width": 201, "height": 201})).unwrap();
    s.execute("layer.align.verticalCenters", json!({"to": "selection"})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(20, 131, 60, 171));
    // `canvas`: 401 x 301 has its centre at (200.5, 150.5), so A belongs at (180.5, 130.5).
    let (mut s, a, _) = a_and_b(401, 301, 8);
    s.execute("layer.align.verticalCenters", json!({"to": "canvas"})).unwrap();
    s.execute("layer.align.horizontalCenters", json!({"to": "canvas"})).unwrap();
    assert_eq!(bounds(&s, a), Rect::new(181, 131, 221, 171));
}

/// Not measured as the reference, so these keep the rounding they had: A's top is 130, where the rectangle with the
/// same bounds gives 131.
#[test]
fn a_selection_that_is_not_a_plain_rectangle_keeps_rounding_towards_the_top() {
    let two_rectangles = [json!({"x": 100, "y": 50, "width": 50, "height": 50}), json!({"x": 251, "y": 201, "width": 50, "height": 50, "mode": "add"})];
    let ellipse = [json!({"x": 100, "y": 50, "width": 201, "height": 201, "ellipse": true})];
    for (name, steps) in [("two rectangles", &two_rectangles[..]), ("an ellipse", &ellipse[..])] {
        for params in [json!({}), json!({"to": "selection"})] {
            let (mut s, a, b) = a_and_b(400, 300, 8);
            for step in steps {
                s.execute("select.rect", step.clone()).unwrap();
            }
            assert_eq!(selection_bounds(&s), Rect::new(100, 50, 301, 251), "{name}");
            s.execute("layer.align.verticalCenters", params.clone()).unwrap();
            assert_eq!([bounds(&s, a), bounds(&s, b)], [Rect::new(20, 130, 60, 170), Rect::new(150, 135, 211, 166)], "{name}, {params}");
        }
    }
}
