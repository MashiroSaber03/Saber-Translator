//! #18466: saving a smart object's contents, Convert to Layers, Update Modified Content and Embed All Linked add
//! History states with the names measured in the reference application. The menu labels keep their own wording.

use photocraft_geom::Rect;
use serde_json::json;

use crate::Session;

/// A document whose active layer is a smart object made from one painted layer.
fn smart_object() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 24})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    paint(&mut s, [1.0, 0.0, 0.0, 1.0]);
    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
    s
}

/// The same, with the smart object linked to a file in a directory of its own. Returns the directory too.
fn linked_smart_object(name: &str) -> (Session, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("pc-so-history-names-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = smart_object();
    s.execute("layer.smartObjects.convertToLinked", json!({"path": dir.join("linked.pcraft").to_str().unwrap()})).unwrap();
    (s, dir)
}

/// Fills a corner of the active document's top layer.
fn paint(s: &mut Session, colour: [f32; 4]) {
    s.edit("setup", |doc, _| {
        doc.layers.last_mut().unwrap().surface_mut().unwrap().fill_rect(Rect::new(2, 2, 10, 10), &colour);
        Ok(())
    })
    .unwrap();
}

/// The number of History states of the active document and the name of the last one.
fn history(s: &Session) -> (usize, Option<String>) {
    let history = &s.active().unwrap().history;
    (history.past_len(), history.undo_label().map(str::to_string))
}

fn named(states: usize, name: &str) -> (usize, Option<String>) {
    (states, Some(name.to_string()))
}

#[test]
fn saving_the_contents_adds_update_smart_objects_to_the_parent() {
    let mut s = smart_object();
    let parent = s.active_index().unwrap();
    let (states, _) = history(&s);
    let child = s.execute("layer.smartObjects.editContents", json!({})).unwrap()["document"].as_u64().unwrap() as usize;
    paint(&mut s, [0.0, 1.0, 0.0, 1.0]);
    s.execute("layer.smartObjects.saveContents", json!({})).unwrap();
    s.set_active(parent);
    assert_eq!(history(&s), named(states + 1, "Update Smart Objects"));
    // Saving a later edit adds another state with the same name; closing adds none.
    s.set_active(child);
    paint(&mut s, [0.0, 0.0, 1.0, 1.0]);
    s.execute("layer.smartObjects.saveContents", json!({})).unwrap();
    s.set_active(parent);
    assert_eq!(history(&s), named(states + 2, "Update Smart Objects"));
    s.set_active(child);
    s.execute("file.close", json!({})).unwrap();
    s.set_active(parent);
    assert_eq!(history(&s), named(states + 2, "Update Smart Objects"));
}

#[test]
fn convert_to_layers_adds_convert_smart_object_to_layers() {
    let mut s = smart_object();
    let (states, _) = history(&s);
    s.execute("layer.smartObjects.convertToLayers", json!({})).unwrap();
    assert_eq!(history(&s), named(states + 1, "Convert Smart Object to Layers"));
}

#[test]
fn update_modified_content_adds_update_modified_smart_object() {
    let (mut s, dir) = linked_smart_object("update");
    let (states, _) = history(&s);
    s.execute("layer.smartObjects.updateModifiedContent", json!({})).unwrap();
    assert_eq!(history(&s), named(states + 1, "Update Modified Smart Object"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn embed_all_linked_adds_embed_all_linked_smart_objects() {
    let (mut s, dir) = linked_smart_object("embed");
    let (states, _) = history(&s);
    s.execute("layer.smartObjects.embedAllLinked", json!({})).unwrap();
    assert_eq!(history(&s), named(states + 1, "Embed All Linked Smart Objects"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_menu_entries_keep_their_labels() {
    let _session = crate::session();
    for (id, label) in [
        ("layer.smartObjects.editContents", "Edit Contents"),
        ("layer.smartObjects.convertToLayers", "Convert to Layers"),
        ("layer.smartObjects.updateModifiedContent", "Update Modified Content"),
        ("layer.smartObjects.embedAllLinked", "Embed All Linked"),
    ] {
        assert_eq!(crate::commands::find(id).unwrap().label, label, "{id}");
    }
}
