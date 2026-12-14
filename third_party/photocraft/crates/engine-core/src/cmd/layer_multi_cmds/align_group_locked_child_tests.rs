use photocraft_doc::{ColorMode, Document, Layer, LayerId, Locks, PixelFormat, SampleType, Size};
use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

fn paint(name: &str, bounds: Rect) -> Layer {
    let mut layer = Layer::raster(name, PixelFormat::RGBA8);
    layer.surface_mut().unwrap().fill_rect(bounds, &[1.0, 0.0, 0.0, 1.0]);
    layer
}

fn fixture(locks: Locks, nested: bool) -> (Session, LayerId) {
    let outside = paint("Outside", Rect::new(20, 30, 60, 70));
    let outside_id = outside.id;
    let mut child = paint("Child", Rect::new(40, 200, 60, 220));
    let child_id = child.id;
    child.locks = locks;
    let child = if nested { Layer::group("Nested", vec![child]) } else { child };
    let group = Layer::group("Group", vec![child, paint("Sibling", Rect::new(100, 240, 130, 270))]);
    let group_id = group.id;
    let mut doc = Document::new("Alignment", Size::new(400, 300), ColorMode::Rgb, SampleType::U8);
    doc.layers.push(outside);
    doc.layers.push(group);
    let mut session = crate::session();
    session.add_document(doc, None);
    session.execute("layer.select", json!({"layers": [outside_id.0, group_id.0]})).unwrap();
    assert_eq!(session.active().unwrap().selected_layers(), &[outside_id, group_id]);
    (session, child_id)
}

#[test]
fn horizontal_edges_leave_every_layer_in_place_with_a_locked_group_child() {
    for (locks, nested) in [(Locks { position: true, ..Locks::default() }, false), (Locks { all: true, ..Locks::default() }, true)] {
        let (mut session, _) = fixture(locks, nested);
        for (edge, label) in [("leftEdges", "Align Left Edges"), ("rightEdges", "Align Right Edges")] {
            let st = session.active().unwrap();
            let (before, history) = (st.doc.clone(), st.history.past_len());
            let result = session.execute(&format!("layer.align.{edge}"), json!({})).unwrap();
            assert_eq!(result["moved"], 0);
            let st = session.active().unwrap();
            assert_eq!(st.doc, before);
            assert_eq!(st.history.past_len(), history + 1);
            assert_eq!(st.history.undo_label(), Some(label));
        }
    }
}

#[test]
fn unlocked_groups_align_and_vertical_alignment_keeps_its_behavior() {
    let (mut session, child) = fixture(Locks::default(), false);
    let result = session.execute("layer.align.leftEdges", json!({})).unwrap();
    assert_eq!(result["moved"], 1);
    let st = session.active().unwrap();
    assert_eq!(st.doc.layer(child).unwrap().surface().unwrap().content_bounds(), Rect::new(20, 200, 40, 220));

    let (mut session, child) = fixture(Locks { position: true, ..Locks::default() }, false);
    let result = session.execute("layer.align.topEdges", json!({})).unwrap();
    assert_eq!(result["moved"], 1);
    let st = session.active().unwrap();
    assert_eq!(st.doc.layer(child).unwrap().surface().unwrap().content_bounds(), Rect::new(40, 30, 60, 50));
}
