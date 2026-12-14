use serde_json::json;

use super::LOREM_IPSUM;

#[test]
fn paste_lorem_adds_one_full_paragraph_without_growing_the_type_box() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 240, "height": 120})).unwrap();

    for params in [json!({"x": 10, "y": 20, "text": "Existing"}), json!({"box": [10, 10, 20, 18], "text": "Existing"})] {
        let layer = session.execute("type.create", params).unwrap()["layer"].as_u64().unwrap();
        let before = session.execute("type.info", json!({"layer": layer})).unwrap();
        let reply = session.execute("type.pasteLoremIpsum", json!({"layer": layer, "at": 0})).unwrap();
        let after = session.execute("type.info", json!({"layer": layer})).unwrap();
        let filler = after["text"].as_str().unwrap().strip_suffix("Existing").unwrap();
        let len = filler.chars().count();
        assert_eq!(filler, LOREM_IPSUM);
        assert!((950..=1100).contains(&len), "expected about one thousand characters, got {len}");
        assert!(filler.starts_with("Lorem ipsum dolor sit amet"));
        assert!(!filler.contains(['\r', '\n']));
        assert_eq!(reply["caret"], json!(len));
        assert!(!before["shape"].is_null());
        assert_eq!(after["shape"], before["shape"], "the full text is kept in the original point or paragraph geometry");
    }
}
