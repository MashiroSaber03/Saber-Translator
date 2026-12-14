//! Layers to Files writes a file for an adjustment layer, like an empty layer, for PNG and JPEG
//! (#13966); the formats that were not measured still skip it.

use super::*;

fn tmp(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("photocraft-l2f-adjustment-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.to_string_lossy().into_owned()
}

/// A 100 x 80 document: `Background`, then `Empty`, then a Levels adjustment layer named `Levels 1`.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": 8})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Empty"})).unwrap();
    s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    s.execute("layer.setProps", json!({"name": "Levels 1"})).unwrap();
    s
}

fn decode_file(dir: &str, name: &str) -> photocraft_codecs::Image {
    photocraft_codecs::decode(&std::fs::read(std::path::Path::new(dir).join(name)).unwrap()).unwrap()
}

#[test]
fn png_with_trim_writes_a_full_canvas_transparent_file_for_the_adjustment() {
    let dir = tmp("png");
    let mut s = session();
    let r = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "doc", "trim": true})).unwrap();
    assert_eq!(r["skipped"], json!([]));
    let files: Vec<&str> = r["files"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let names: Vec<&str> = files.iter().map(|f| f.rsplit(['/', '\\']).next().unwrap()).collect();
    assert_eq!(names, ["doc_0000_Levels-1.png", "doc_0001_Empty.png", "doc_0002_Background.png"]);
    let img = decode_file(&dir, "doc_0000_Levels-1.png");
    assert_eq!((img.width(), img.height()), (100, 80));
    let rgba = img.to_rgba8();
    assert!(rgba.chunks(4).all(|p| p[3] == 0), "every pixel is fully transparent");
    let empty = decode_file(&dir, "doc_0001_Empty.png");
    assert_eq!((empty.width(), empty.height()), (100, 80));
}

#[test]
fn jpeg_writes_a_white_full_canvas_image_for_the_adjustment() {
    let dir = tmp("jpeg");
    let mut s = session();
    let r = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "doc", "format": "jpg"})).unwrap();
    assert_eq!(r["skipped"], json!([]));
    let img = decode_file(&dir, "doc_0000_Levels 1.jpg");
    assert_eq!((img.width(), img.height()), (100, 80));
    let rgba = img.to_rgba8();
    assert!(rgba.chunks(4).all(|p| p[..3].iter().all(|&c| c >= 253)), "white");
    let empty = decode_file(&dir, "doc_0001_Empty.jpg").to_rgba8();
    assert_eq!(rgba, empty, "the same as the empty layer");
}

#[test]
fn a_hidden_adjustment_is_skipped_by_visible_only() {
    let dir = tmp("hidden");
    let mut s = session();
    let adjustment = s.active().unwrap().doc.layers.last().unwrap().id.0;
    s.execute("layer.setProps", json!({"visible": false})).unwrap();
    let r = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "doc"})).unwrap();
    assert_eq!(r["skipped"], json!([{"layer": adjustment, "name": "Levels 1", "reason": "hidden by visibleOnly"}]));
    assert_eq!(r["files"].as_array().unwrap().len(), 2);
    let all = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "all", "visibleOnly": false})).unwrap();
    assert_eq!(all["skipped"], json!([]));
    assert_eq!(all["files"].as_array().unwrap().len(), 3);
}

#[test]
fn other_formats_still_skip_the_adjustment_and_keep_its_number() {
    // Only PNG and JPEG were measured; PSD (like TIFF, BMP, Targa and PDF) keeps today's skip.
    let dir = tmp("psd");
    let mut s = session();
    let adjustment = s.active().unwrap().doc.layers.last().unwrap().id.0;
    let r = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "doc", "format": "psd"})).unwrap();
    assert_eq!(r["skipped"], json!([{"layer": adjustment, "name": "Levels 1", "reason": "adjustment layer has no pixels of its own"}]));
    let files: Vec<&str> = r["files"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let names: Vec<&str> = files.iter().map(|f| f.rsplit(['/', '\\']).next().unwrap()).collect();
    assert_eq!(names, ["doc_0001_Empty.psd", "doc_0002_Background.psd"]);
}

#[test]
fn an_adjustment_whose_mask_hides_part_of_it_is_still_skipped() {
    // Not measured: a mask that hides something (here made from a selection) keeps today's skip.
    let dir = tmp("masked");
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": 8})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 50, "height": 80})).unwrap();
    s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    let adjustment = s.active().unwrap().doc.layers.last().unwrap().id.0;
    let r = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "doc"})).unwrap();
    assert_eq!(r["skipped"], json!([{"layer": adjustment, "name": "Levels 1", "reason": "adjustment layer has no pixels of its own"}]));
    assert_eq!(r["files"].as_array().unwrap().len(), 1, "only the Background");
}

#[test]
fn an_adjustment_with_a_vector_mask_is_still_skipped() {
    let dir = tmp("vector-masked");
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": 8})).unwrap();
    let path = json!({"subpaths": [{"closed": true, "knots": [[0, 0], [50, 0], [50, 80], [0, 80]]}]});
    s.execute("layer.newAdjustmentLayer.levels", json!({"path": path})).unwrap();
    let adjustment = s.active().unwrap().doc.layers.last().unwrap().id.0;
    let r = s.execute("file.export.layersToFiles", json!({"dir": dir, "prefix": "doc", "format": "jpg"})).unwrap();
    assert_eq!(r["skipped"], json!([{"layer": adjustment, "name": "Levels 1", "reason": "adjustment layer has no pixels of its own"}]));
}

#[test]
fn an_adjustment_inside_a_group_is_still_skipped() {
    // Not measured: an adjustment in a group keeps today's skip, and its number.
    let mut s = session();
    s.edit("group the adjustment", |doc, _| {
        let levels = doc.layers.pop().unwrap();
        doc.layers.push(Layer::group("Grp", vec![levels]));
        Ok(())
    })
    .unwrap();
    let adjustment = s.active().unwrap().doc.layers.last().unwrap().children().unwrap()[0].id.0;
    let r = s.execute("file.export.layersToFiles", json!({"dir": tmp("grouped"), "prefix": "doc"})).unwrap();
    assert_eq!(r["skipped"], json!([{"layer": adjustment, "name": "Levels 1", "reason": "adjustment layer has no pixels of its own"}]));
    assert_eq!(r["files"].as_array().unwrap().len(), 2, "Empty and Background");
}
