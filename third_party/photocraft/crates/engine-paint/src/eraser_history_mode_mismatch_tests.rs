//! Erase to History may convert bit depth, but its source must match the document colour mode.

use serde_json::json;

#[test]
fn erasing_from_before_or_after_a_mode_conversion() {
    for change in ["image.mode.cmyk", "image.mode.indexedColor"] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 24, "background": "#0000ff"})).unwrap();
        let snap = s.execute("history.newSnapshot", json!({})).unwrap()["snapshot"].clone();
        s.execute(change, json!({})).unwrap();
        let converted = s.active().unwrap().history.past_len();
        let source_pixel = s.active().unwrap().doc.layers[0].surface().unwrap().pixel(12, 12);
        s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
        let before = s.active().unwrap().doc.clone();
        let steps = s.active().unwrap().history.past_len();
        let mut p = json!({"eraseToHistory": true, "points": [[12,12]], "size": 9, "hardness": 100, "snapshot": snap});
        let error = s.execute("paint.historyBrush", p.clone()).expect_err(change);
        assert!(error.to_string().contains("current color mode"), "{error}");
        assert!(s.active().unwrap().doc == before);
        assert_eq!(s.active().unwrap().history.past_len(), steps);

        p.as_object_mut().unwrap().remove("snapshot");
        p["state"] = json!(converted);
        s.execute("paint.historyBrush", p).unwrap();
        let st = s.active().unwrap();
        assert_ne!(before.layers[0].surface().unwrap().pixel(12, 12), source_pixel);
        assert_eq!(st.doc.layers[0].surface().unwrap().pixel(12, 12), source_pixel);
        assert_eq!(st.history.past_len(), steps + 1);
        assert_eq!(st.history.entries().last().map(String::as_str), Some("History Eraser"));
        assert!(s.undo());
        assert!(s.active().unwrap().doc == before);
    }
}
