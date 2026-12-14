use serde_json::json;

use crate::EngineError;

#[test]
fn bitmap_disables_new_channel_without_adding_a_channel_or_history() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 16, "height": 16, "mode": "bitmap", "depth": 1})).unwrap();
    let before = session.execute("channel.list", json!({})).unwrap();
    let history = session.active().unwrap().history.past_len();

    let enabled = session.is_enabled("channel.new");
    let result = session.execute("channel.new", json!({"name": "A"}));

    assert!(matches!(&result, Err(EngineError::Disabled(id, _)) if id == "channel.new"), "{result:?}");
    assert!(!enabled);
    assert_eq!(session.execute("channel.list", json!({})).unwrap(), before);
    assert_eq!(session.active().unwrap().history.past_len(), history);
}

#[test]
fn new_channel_is_available_in_other_document_modes() {
    for mode in ["rgb", "grayscale", "cmyk", "lab"] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": 8})).unwrap();
        let before = session.execute("channel.list", json!({})).unwrap();

        assert!(session.is_enabled("channel.new"), "{mode}");
        session.execute("channel.new", json!({"name": "A"})).unwrap();

        let channels = session.execute("channel.list", json!({})).unwrap();
        let before = before["alpha"].as_array().unwrap();
        let after = channels["alpha"].as_array().unwrap();
        assert_eq!(after.len(), before.len() + 1, "{mode}");
        assert_eq!(after.last().unwrap()["name"], "A", "{mode}");
    }
}
