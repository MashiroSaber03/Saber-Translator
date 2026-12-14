//! #18182: Embed Linked embeds every smart object that links to the same file path, in one step.

use photocraft_doc::{LayerContent, SmartSource};
use serde_json::json;

use crate::Session;

fn is_linked(s: &Session, id: u64) -> bool {
    let layer = s.active().unwrap().doc.walk().into_iter().map(|(_, _, l)| l).find(|l| l.id.0 == id).unwrap();
    match &layer.content {
        LayerContent::Smart(sm) => matches!(sm.source, SmartSource::Linked { .. }),
        other => panic!("not smart: {}", other.kind_name()),
    }
}

fn linked_path(s: &Session, id: u64) -> String {
    let layer = s.active().unwrap().doc.walk().into_iter().map(|(_, _, l)| l).find(|l| l.id.0 == id).unwrap();
    match &layer.content {
        LayerContent::Smart(sm) => match &sm.source {
            SmartSource::Linked { path } => path.clone(),
            SmartSource::Embedded { .. } => panic!("embedded"),
        },
        other => panic!("not smart: {}", other.kind_name()),
    }
}

fn write_png(dir: &std::path::Path, name: &str, colour: [u8; 3]) -> std::path::PathBuf {
    let px: Vec<u8> = (0..8 * 8).flat_map(|_| colour).collect();
    let img = photocraft_codecs::Image::from_u8(8, 8, photocraft_codecs::ChannelLayout::Rgb, px).unwrap();
    let bytes = photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("pc-embed-same-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Two Place Linked from the same file, plus one linked to a different file.
fn three_linked(name: &str) -> (Session, std::path::PathBuf, [u64; 3]) {
    crate::install().unwrap();
    let dir = temp_dir(name);
    let path = write_png(&dir, "local.png", [40, 120, 200]);
    let other = write_png(&dir, "other.png", [200, 40, 40]);
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let a = s.execute("file.placeLinked", json!({"path": path.to_str().unwrap()})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("file.placeLinked", json!({"path": path.to_str().unwrap()})).unwrap()["layer"].as_u64().unwrap();
    let c = s.execute("file.placeLinked", json!({"path": other.to_str().unwrap()})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(linked_path(&s, a), linked_path(&s, b));
    assert_ne!(linked_path(&s, a), linked_path(&s, c));
    (s, dir, [a, b, c])
}

#[test]
fn embed_linked_embeds_every_layer_that_links_to_the_same_file() {
    let (mut s, dir, [a, b, c]) = three_linked("both");
    let before = s.active().unwrap().history.entries().len();

    s.execute("layer.smartObjects.convertToEmbedded", json!({"layer": a})).unwrap();

    assert!(!is_linked(&s, a) && !is_linked(&s, b), "both same-path links embed");
    assert!(is_linked(&s, c), "a different file stays linked");
    let entries = s.active().unwrap().history.entries();
    assert_eq!(entries.len(), before + 1, "one history step");

    s.execute("edit.undo", json!({})).unwrap();
    assert!(is_linked(&s, a) && is_linked(&s, b) && is_linked(&s, c));
    assert_eq!(s.active().unwrap().history.entries().len(), before);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn embed_linked_after_relink_to_the_same_file_embeds_both() {
    crate::install().unwrap();
    let dir = temp_dir("relink");
    let path = write_png(&dir, "local.png", [40, 120, 200]);
    let other = write_png(&dir, "other.png", [200, 40, 40]);
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let a = s.execute("file.placeLinked", json!({"path": path.to_str().unwrap()})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("file.placeLinked", json!({"path": other.to_str().unwrap()})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.smartObjects.relinkToFile", json!({"layer": b, "path": path.to_str().unwrap()})).unwrap();
    assert_eq!(linked_path(&s, a), linked_path(&s, b));

    s.execute("layer.smartObjects.convertToEmbedded", json!({"layer": b})).unwrap();
    assert!(!is_linked(&s, a) && !is_linked(&s, b));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn embed_all_linked_still_embeds_every_linked_object() {
    let (mut s, dir, [a, b, c]) = three_linked("all");
    s.execute("layer.smartObjects.embedAllLinked", json!({})).unwrap();
    assert!(!is_linked(&s, a) && !is_linked(&s, b) && !is_linked(&s, c));
    std::fs::remove_dir_all(&dir).ok();
}
