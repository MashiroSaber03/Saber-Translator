//! #17327: Frame from Layers and Convert to Frame are enabled by the kind of the targeted layer,
//! as measured in the reference: type and shape layers take Convert to Frame, pixel-like layers
//! Frame from Layers, groups and frames neither.

use super::*;
use photocraft_doc::{Layer, LayerContent, TextLayer};
use photocraft_geom::Rect;

const FROM_LAYERS: &str = "layer.new.frameFromLayers";
const CONVERT: &str = "layer.frame.convert";

struct Doc {
    s: Session,
    background: LayerId,
    red: LayerId,
    empty: LayerId,
    locked: LayerId,
    hidden: LayerId,
    text: LayerId,
    rect: LayerId,
    group: LayerId,
    green: LayerId,
    smart: LayerId,
    frame: LayerId,
}

/// The measured document: a white Background, pixel layers, a type layer, a shape layer, a group
/// holding a pixel layer, a smart object and a frame.
fn doc() -> Doc {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 400})).unwrap();
    let background = s.active().unwrap().doc.layers[0].id;
    let ids = s
        .edit("setup", |doc, _| {
            let fmt = doc.pixel_format();
            let pixels = |name: &str, r: Rect| {
                let mut l = Layer::raster(name, fmt);
                l.surface_mut().unwrap().fill_rect(r, &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
                l
            };
            let red = pixels("Red", Rect::new(50, 50, 150, 130));
            let empty = Layer::raster("Empty", fmt);
            let mut locked = pixels("Locked", Rect::new(300, 200, 420, 260));
            locked.locks.all = true;
            let mut hidden = pixels("Hidden", Rect::new(300, 200, 420, 260));
            hidden.visible = false;
            let cache = red.surface().cloned();
            let text = Layer::new("Text", LayerContent::Text(TextLayer { cache, ..Default::default() }));
            let green = pixels("Green", Rect::new(450, 50, 530, 130));
            let group = Layer::group("Group 1", vec![green.clone()]);
            let smart = pixels("SO", Rect::new(200, 250, 260, 310));
            let ids = [red.id, empty.id, locked.id, hidden.id, text.id, group.id, green.id, smart.id];
            doc.layers.extend([red, empty, locked, hidden, text, group, smart]);
            Ok(ids)
        })
        .unwrap();
    let [red, empty, locked, hidden, text, group, green, smart] = ids;
    s.execute("layer.select", json!({"layer": smart.0})).unwrap();
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    let smart = s.active().unwrap().active_layer.unwrap();
    let rect = LayerId(s.execute("shape.create", json!({"kind": "rect", "rect": [200, 60, 80, 60], "fill": "#e07020"})).unwrap()["layer"].as_u64().unwrap());
    let frame = LayerId(s.execute("layer.new.frame", json!({"x": 10, "y": 300, "width": 60, "height": 60})).unwrap()["layer"].as_u64().unwrap());
    Doc { s, background, red, empty, locked, hidden, text, rect, group, green, smart, frame }
}

/// (Frame from Layers, Convert to Frame) enabled with `id` the one selected layer.
fn menu(s: &mut Session, id: LayerId) -> (bool, bool) {
    s.execute("layer.select", json!({"layer": id.0})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, Some(id));
    (s.is_enabled(FROM_LAYERS), s.is_enabled(CONVERT))
}

#[test]
fn the_menu_follows_the_measured_table() {
    let Doc { mut s, background, red, empty, locked, hidden, text, rect, group, green, smart, frame } = doc();
    assert!(matches!(s.active().unwrap().doc.layer(smart).unwrap().content, LayerContent::Smart(_)));
    assert!(matches!(s.active().unwrap().doc.layer(rect).unwrap().content, LayerContent::Shape(_)));
    assert!(s.active().unwrap().doc.layer(frame).unwrap().frame.is_some());
    for (name, id) in
        [("pixel", red), ("empty", empty), ("in a group", green), ("locked", locked), ("hidden", hidden), ("Background", background), ("smart object", smart)]
    {
        assert_eq!(menu(&mut s, id), (true, false), "{name}: Frame from Layers enabled, Convert to Frame greyed");
    }
    for (name, id) in [("type", text), ("shape", rect)] {
        assert_eq!(menu(&mut s, id), (false, true), "{name}: Convert to Frame enabled, Frame from Layers greyed");
    }
    for (name, id) in [("group", group), ("frame", frame)] {
        assert_eq!(menu(&mut s, id), (false, false), "{name}: both greyed");
    }
}

#[test]
fn two_selected_pixel_layers_keep_frame_from_layers() {
    let Doc { mut s, red, empty, .. } = doc();
    s.execute("layer.select", json!({"layer": red.0, "mode": "replace"})).unwrap();
    s.execute("layer.select", json!({"layer": empty.0, "mode": "add"})).unwrap();
    assert!(s.is_enabled(FROM_LAYERS));
}

#[test]
fn a_named_layer_is_checked_by_its_kind() {
    let Doc { mut s, red, text, rect, group, .. } = doc();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    for id in [text, rect, group] {
        let before = s.active().unwrap().doc.clone();
        assert!(s.execute(FROM_LAYERS, json!({"layer": id.0})).is_err(), "Frame from Layers refuses {id:?}");
        assert_eq!(*s.active().unwrap().doc, *before, "and changes nothing");
    }
    let err = s.execute(CONVERT, json!({"layer": red.0})).unwrap_err().to_string();
    assert!(err.contains("select a shape or type layer"), "{err}");
    s.execute(CONVERT, json!({"layer": rect.0})).unwrap();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute(FROM_LAYERS, json!({})).unwrap();
}

#[test]
fn no_layer_or_no_document_greys_both() {
    let mut s = crate::session();
    assert!(!s.is_enabled(FROM_LAYERS) && !s.is_enabled(CONVERT));
    assert!(s.execute(CONVERT, json!({})).is_err());
}
