//! A TIFF written by Layer Comps to Files keeps the layers and the layer comps, as the PSD does (#13948).

use super::*;
use photocraft_doc::Layer;
use photocraft_geom::Rect;

/// A document with a red square layer and two comps: "Both" (the layer shown) and "Hidden" (the layer hidden).
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 24})).unwrap();
    s.edit("setup", |doc, _| {
        let fmt = doc.pixel_format();
        let mut a = Layer::raster("Red", fmt);
        a.surface_mut().unwrap().fill_rect(Rect::new(4, 4, 20, 20), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
        doc.layers.push(a);
        Ok(())
    })
    .unwrap();
    s.execute("layerComp.new", json!({"name": "Shown"})).unwrap();
    let red = s.active().unwrap().doc.layers.iter().find(|l| l.name == "Red").unwrap().id;
    s.edit("hide", |d, _| {
        d.layer_mut(red).unwrap().visible = false;
        Ok(())
    })
    .unwrap();
    s.execute("layerComp.new", json!({"name": "Hidden"})).unwrap();
    s
}

/// Exports every comp as `format`, with `extra` params, and reopens the file of comp `index`.
fn export_and_open(format: &str, extra: Value, index: usize) -> photocraft_doc::Document {
    static RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("photocraft-comp-tiff-{format}-{}-{run}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = session();
    let mut params = json!({"dir": dir.to_string_lossy(), "format": format});
    for (k, v) in extra.as_object().unwrap() {
        params[k] = v.clone();
    }
    let r = s.execute("file.export.layerCompsToFiles", params).unwrap();
    let path = r["files"][index].as_str().unwrap().to_string();
    let doc = photocraft_io::import(&path, &std::fs::read(&path).unwrap()).unwrap().document;
    let _ = std::fs::remove_dir_all(&dir);
    doc
}

#[test]
fn a_tiff_keeps_the_layers_and_comps_like_the_psd() {
    let psd = export_and_open("psd", json!({}), 1);
    let tiff = export_and_open("tiff", json!({}), 1);
    assert!(tiff.layer_count() > 1, "the TIFF has its layers");
    assert_eq!(tiff.layer_count(), psd.layer_count());
    assert_eq!(tiff.layer_comps.len(), psd.layer_comps.len());
    assert!(tiff.layer_comps.len() >= 2, "the TIFF has the comps");
    // The comp's visibility is kept: in the "Hidden" file the red layer is hidden.
    assert!(tiff.layers.iter().any(|l| l.name == "Red" && !l.visible));
}

#[test]
fn tiff_layers_false_writes_a_flat_tiff() {
    let tiff = export_and_open("tiff", json!({"tiffLayers": false}), 0);
    assert_eq!(tiff.layer_count(), 1);
    assert!(tiff.layer_comps.is_empty());
}

#[test]
fn other_types_are_unchanged() {
    assert_eq!(export_and_open("png", json!({}), 0).layer_count(), 1);
}
