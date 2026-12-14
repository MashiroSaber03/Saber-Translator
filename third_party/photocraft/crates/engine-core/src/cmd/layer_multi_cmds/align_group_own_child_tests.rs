use photocraft_doc::{ColorMode, Document, Layer, LayerId, PixelFormat, SampleType, Size};
use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

fn paint(name: &str, bounds: Rect) -> Layer {
    let mut layer = Layer::raster(name, PixelFormat::RGBA8);
    layer.surface_mut().unwrap().fill_rect(bounds, &[1.0, 0.0, 0.0, 1.0]);
    layer
}

fn fixture() -> (Session, LayerId, LayerId, LayerId, LayerId) {
    let outside = paint("Outside", Rect::new(4, 4, 10, 12));
    let child = paint("Child", Rect::new(20, 16, 27, 23));
    let (outside_id, child_id) = (outside.id, child.id);
    let inner = Layer::group("Inner", vec![child]);
    let inner_id = inner.id;
    let outer = Layer::group("Outer", vec![inner]);
    let outer_id = outer.id;
    let mut doc = Document::new("Alignment", Size::new(48, 32), ColorMode::Rgb, SampleType::U8);
    doc.layers.push(outside);
    doc.layers.push(outer);
    let mut session = crate::session();
    session.add_document(doc, None);
    (session, outside_id, child_id, inner_id, outer_id)
}

fn select(session: &mut Session, first: LayerId, second: LayerId) {
    session.execute("layer.select", json!({"layer": first.0})).unwrap();
    session.execute("layer.select", json!({"layer": second.0, "mode": "toggle"})).unwrap();
    let selected = session.active().unwrap().selected_layers();
    assert_eq!(selected.len(), 2);
    assert!(selected.contains(&first) && selected.contains(&second));
}

#[test]
fn alignment_refuses_direct_and_nested_descendants_without_an_edit() {
    let (mut session, _, child, inner, outer) = fixture();
    for group in [inner, outer] {
        select(&mut session, group, child);
        let st = session.active().unwrap();
        let (before, history) = (st.doc.clone(), st.history.past_len());
        for edge in ["topEdges", "verticalCenters", "bottomEdges", "leftEdges", "horizontalCenters", "rightEdges"] {
            let command = format!("layer.align.{edge}");
            assert!(session.is_enabled(&command), "{command} menu eligibility stays the same");
            let error = session.execute(&command, json!({})).unwrap_err();
            assert!(error.to_string().contains("a group cannot be aligned together with one of its own descendants"), "{error}");
            let st = session.active().unwrap();
            assert_eq!(st.doc, before);
            assert_eq!(st.history.past_len(), history);
        }
    }
}

#[test]
fn alignment_moves_a_child_with_an_outside_layer_without_reparenting() {
    let (mut session, outside, child, inner, _) = fixture();
    select(&mut session, outside, child);
    let history = session.active().unwrap().history.past_len();
    let result = session.execute("layer.align.leftEdges", json!({})).unwrap();
    assert_eq!(result["moved"], 1);
    let st = session.active().unwrap();
    assert_eq!(st.doc.layers.index().parent(child), Some(inner));
    assert_eq!(st.doc.layer(child).unwrap().surface().unwrap().content_bounds(), Rect::new(4, 16, 11, 23));
    assert_eq!(st.doc.layer(outside).unwrap().surface().unwrap().content_bounds(), Rect::new(4, 4, 10, 12));
    assert_eq!(st.history.past_len(), history + 1);
}
