//! #18340: Convert to Point Text replaces a space at a soft wrap with the hard return.

use photocraft_doc::{LayerContent, LayerId, TextLayer, text::TextShape};
use serde_json::json;

use crate::Session;

fn text_layer(s: &Session, id: LayerId) -> &TextLayer {
    let LayerContent::Text(t) = &s.active().unwrap().doc.layer(id).unwrap().content else {
        panic!("expected text");
    };
    t
}

#[test]
fn wrap_at_a_space_replaces_the_space_and_keeps_the_length() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 640, "height": 480, "resolution": 72})).unwrap();
    // Measured case: 300×150 box, 24 pt, wrap after "wraps".
    let source = "Paragraph text that wraps over several lines in a box.";
    let r = s.execute("type.create", json!({"box": [100, 280, 300, 150], "text": source, "font": "Arial", "size": 24})).unwrap();
    let id = LayerId(r["layer"].as_u64().unwrap());
    let before = text_layer(&s, id);
    assert!(matches!(before.shape, TextShape::Box { .. }));
    let soft = super::layout_at(72.0, before).lines.len();
    assert!(soft >= 2, "the fixture must wrap: {soft} lines");
    let before_len = before.text.len();

    let r = s.execute("type.convertToPointText", json!({})).unwrap();
    assert_eq!(r["inserted"], soft - 1);
    let after = text_layer(&s, id);
    assert!(matches!(after.shape, TextShape::Point));
    assert_eq!(after.text.len(), before_len, "space wraps replace the space");
    assert_eq!(after.text.matches('\n').count(), soft - 1);
    assert_eq!(after.text.replace('\n', " "), source);
    assert!(after.text.contains("wraps\nover") || after.text.contains('\n'), "a wrap became a hard return: {:?}", after.text);
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Convert to Point Text"));
    assert!(s.undo());
    assert!(matches!(text_layer(&s, id).shape, TextShape::Box { .. }));
    assert_eq!(text_layer(&s, id).text, source);
}

#[test]
fn wrap_without_a_space_still_inserts_a_return() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 640, "height": 480, "resolution": 72})).unwrap();
    // A long unbroken word forces a mid-word wrap in a narrow box.
    let source = "Supercalifragilisticexpialidocious";
    let r = s.execute("type.create", json!({"box": [10, 10, 80, 200], "text": source, "size": 24})).unwrap();
    let id = LayerId(r["layer"].as_u64().unwrap());
    let before = text_layer(&s, id);
    let soft = super::layout_at(72.0, before).lines.len();
    assert!(soft >= 2, "the fixture must wrap: {soft} lines");
    let before_len = before.text.len();
    let r = s.execute("type.convertToPointText", json!({})).unwrap();
    assert_eq!(r["inserted"], soft - 1);
    let after = text_layer(&s, id);
    assert_eq!(after.text.matches('\n').count(), soft - 1);
    assert_eq!(after.text.len(), before_len + (soft - 1), "mid-word wraps insert without removing a character");
    assert_eq!(after.text.replace('\n', ""), source);
}
