//! Frame from Layers on a hidden or locked layer (#17330): the frame is made from the layer's
//! pixels, so its content comes out as a visible, unlocked smart object.

use super::*;
use photocraft_doc::{Layer, LayerContent};
use photocraft_geom::Rect;

/// A 300 x 220 document with one red pixel layer covering 50,50..150,130.
fn session_with_layer(name: &str, visible: bool, locked: bool) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 300, "height": 220})).unwrap();
    let id = s
        .edit("setup", |doc, _| {
            let fmt = doc.pixel_format();
            let mut l = Layer::raster(name, fmt);
            l.surface_mut().unwrap().fill_rect(Rect::new(50, 50, 150, 130), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
            l.visible = visible;
            l.locks.all = locked;
            let id = l.id;
            doc.layers.push(l);
            Ok(id)
        })
        .unwrap();
    (s, id)
}

/// The framed group's one child, which must be the layer's pixels as a smart object.
fn framed_child(s: &Session, r: &Value) -> Layer {
    let gid = LayerId(r["layer"].as_u64().unwrap());
    let g = s.active().unwrap().doc.layer(gid).expect("the frame's group");
    assert!(g.frame.is_some(), "the group is a frame");
    let children = g.children().expect("the frame holds the content");
    assert_eq!(children.len(), 1, "the framed content replaces the layer");
    children[0].clone()
}

#[test]
fn a_hidden_layer_frames_as_a_visible_smart_object() {
    let (mut s, id) = session_with_layer("Red", false, false);
    let r = s.execute("layer.new.frameFromLayers", json!({"layer": id})).expect("a hidden layer can be framed");
    assert_eq!(r["frame"], json!([50, 50, 100, 80]), "the frame fits the layer's pixels");
    let child = framed_child(&s, &r);
    assert!(matches!(child.content, LayerContent::Smart(_)), "the content is a smart object");
    assert!(child.visible, "the reference makes the framed content visible");
    let LayerContent::Smart(smart) = &child.content else { panic!("the content is a smart object") };
    let cache = smart.cache.as_ref().expect("the smart object holds the rendered pixels");
    assert_eq!((cache.content_bounds().width(), cache.content_bounds().height()), (100, 80), "the layer's pixels came through");
}

/// A visible blue layer at 20,20..60,60 and a hidden red layer at 50,50..150,130.
fn session_with_visible_and_hidden() -> (Session, LayerId, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 300, "height": 220})).unwrap();
    let (hidden, shown) = s
        .edit("setup", |doc, _| {
            let fmt = doc.pixel_format();
            let mut hidden = Layer::raster("Red", fmt);
            hidden.surface_mut().unwrap().fill_rect(Rect::new(50, 50, 150, 130), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
            hidden.visible = false;
            let mut shown = Layer::raster("Blue", fmt);
            shown.surface_mut().unwrap().fill_rect(Rect::new(20, 20, 60, 60), &photocraft_raster::from_rgba(&fmt, [0.0, 0.0, 1.0, 1.0]));
            let ids = (hidden.id, shown.id);
            doc.layers.push(hidden);
            doc.layers.push(shown);
            Ok(ids)
        })
        .unwrap();
    (s, hidden, shown)
}

/// A selection that also holds a visible layer keeps its hidden layers hidden, as Convert to
/// Smart Object does; only the all-hidden case above shows them.
#[test]
fn a_hidden_layer_beside_a_visible_one_stays_out_of_the_content() {
    let (mut s, hidden, shown) = session_with_visible_and_hidden();
    s.execute("layer.select", json!({"layer": hidden.0, "mode": "replace"})).unwrap();
    s.execute("layer.select", json!({"layer": shown.0, "mode": "add"})).unwrap();
    let r = s.execute("layer.new.frameFromLayers", json!({})).expect("the visible layer gives the frame content");
    assert_eq!(r["frame"], json!([20, 20, 130, 110]), "the frame still fits both layers");
    let child = framed_child(&s, &r);
    let LayerContent::Smart(smart) = &child.content else { panic!("the content is a smart object") };
    let cache = smart.cache.as_ref().expect("the smart object holds the rendered pixels");
    assert_eq!((cache.content_bounds().width(), cache.content_bounds().height()), (40, 40), "the hidden layer's pixels stay out of the content");
}

/// The measured rule is that a frame shows what it frames, not that exactly one hidden layer may
/// be framed: two hidden layers frame into one visible smart object holding both, where they
/// used to be refused as empty.
#[test]
fn two_hidden_layers_frame_into_one_visible_smart_object() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 300, "height": 220})).unwrap();
    let (red, blue) = s
        .edit("setup", |doc, _| {
            let fmt = doc.pixel_format();
            let mut red = Layer::raster("Red", fmt);
            red.surface_mut().unwrap().fill_rect(Rect::new(50, 50, 150, 130), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
            red.visible = false;
            let mut blue = Layer::raster("Blue", fmt);
            blue.surface_mut().unwrap().fill_rect(Rect::new(180, 100, 260, 180), &photocraft_raster::from_rgba(&fmt, [0.0, 0.0, 1.0, 1.0]));
            blue.visible = false;
            let ids = (red.id, blue.id);
            doc.layers.push(red);
            doc.layers.push(blue);
            Ok(ids)
        })
        .unwrap();
    s.execute("layer.select", json!({"layer": red.0, "mode": "replace"})).unwrap();
    s.execute("layer.select", json!({"layer": blue.0, "mode": "add"})).unwrap();
    let r = s.execute("layer.new.frameFromLayers", json!({})).expect("two hidden layers can be framed");
    assert_eq!(r["frame"], json!([50, 50, 210, 130]), "the frame covers both layers");
    let child = framed_child(&s, &r);
    assert!(child.visible, "the framed content is visible");
    let LayerContent::Smart(smart) = &child.content else { panic!("the content is a smart object") };
    let cache = smart.cache.as_ref().expect("the smart object holds the rendered pixels");
    assert_eq!((cache.content_bounds().width(), cache.content_bounds().height()), (210, 130), "both layers' pixels came through");
}

#[test]
fn a_locked_layer_keeps_framing_and_comes_out_unlocked() {
    let (mut s, id) = session_with_layer("Red", true, true);
    let r = s.execute("layer.new.frameFromLayers", json!({"layer": id})).expect("a locked layer can still be framed");
    let child = framed_child(&s, &r);
    assert!(child.visible, "the framed content is visible");
    assert!(!child.locks.all, "the content smart object comes out unlocked");
}
