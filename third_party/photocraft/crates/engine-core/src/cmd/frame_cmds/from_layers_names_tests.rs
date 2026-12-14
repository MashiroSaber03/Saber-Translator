//! #17329: Frame from Layers names the frame "Frame N", its smart object keeps the name of the
//! upper layer it holds, and the step is "Add Frame to Layers", as the reference application
//! does. An explicit `name` still names the frame.

use super::*;
use photocraft_doc::Layer;
use photocraft_geom::Rect;

/// The issue's document, cut down to what the names need: 600 x 400 px with the pixel layers Red
/// (100 x 80 at 50,50) and, above it, Blue.
fn session() -> (Session, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400})).unwrap();
    let (red, blue) = s
        .edit("setup", |doc, _| {
            let fmt = doc.pixel_format();
            let mut red = Layer::raster("Red", fmt);
            red.surface_mut().unwrap().fill_rect(Rect::new(50, 50, 150, 130), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
            let mut blue = Layer::raster("Blue", fmt);
            blue.surface_mut().unwrap().fill_rect(Rect::new(300, 200, 420, 260), &photocraft_raster::from_rgba(&fmt, [0.0, 0.0, 1.0, 1.0]));
            let (r, b) = (red.id, blue.id);
            doc.layers.push(red);
            doc.layers.push(blue);
            Ok((r, b))
        })
        .unwrap();
    (s, red, blue)
}

/// Selects `layers` in that order, runs Frame from Layers and returns the frame's name and the
/// names of what it holds.
fn frame_from(s: &mut Session, layers: &[LayerId]) -> (String, Vec<String>) {
    for (i, id) in layers.iter().enumerate() {
        s.execute("layer.select", json!({"layer": id.0, "mode": if i == 0 { "replace" } else { "add" }})).unwrap();
    }
    let r = s.execute("layer.new.frameFromLayers", json!({})).unwrap();
    let g = s.active().unwrap().doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap();
    (g.name.clone(), g.children().unwrap().iter().map(|l| l.name.clone()).collect())
}

fn named(frame: &str, content: &str) -> (String, Vec<String>) {
    (frame.to_string(), vec![content.to_string()])
}

#[test]
fn frames_are_numbered_and_the_content_keeps_the_layers_name() {
    let (mut s, red, blue) = session();
    assert_eq!(frame_from(&mut s, &[red]), named("Frame 1", "Red"));
    assert_eq!(frame_from(&mut s, &[blue]), named("Frame 2", "Blue"));
}

#[test]
fn several_layers_give_one_content_named_after_the_upper_layer() {
    let (mut s, red, blue) = session();
    // Selected top first: the name follows the stack, not the order of selection.
    assert_eq!(frame_from(&mut s, &[blue, red]), named("Frame 1", "Blue"));
}

#[test]
fn convert_to_frame_does_not_take_a_frame_number() {
    let (mut s, red, _) = session();
    let rect = s.execute("shape.create", json!({"kind": "rect", "rect": [200, 60, 80, 60], "fill": "#e07020"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.frame.convert", json!({"layer": rect})).unwrap();
    assert_eq!(frame_from(&mut s, &[red]), named("Frame 1", "Red"));
}

#[test]
fn a_blank_name_takes_the_frame_number_as_no_name_does() {
    for blank in [json!(""), json!("  "), Value::Null] {
        let (mut s, red, _) = session();
        let r = s.execute("layer.new.frameFromLayers", json!({"layer": red.0, "name": blank})).unwrap();
        let g = s.active().unwrap().doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap();
        assert_eq!(g.name, "Frame 1", "name {blank:?}");
    }
    // A name that is not text is still refused, not replaced.
    let (mut s, red, _) = session();
    assert!(s.execute("layer.new.frameFromLayers", json!({"layer": red.0, "name": 7})).is_err());
}

#[test]
fn the_step_is_add_frame_to_layers_and_a_given_name_wins() {
    let (mut s, red, _) = session();
    let before = s.active().unwrap().history.entries().len();
    let r = s.execute("layer.new.frameFromLayers", json!({"layer": red.0, "name": "Hero"})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.history.entries()[before..], ["Add Frame to Layers"]);
    let g = st.doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap();
    assert_eq!((g.name.as_str(), g.children().unwrap()[0].name.as_str()), ("Hero", "Red"));
}
