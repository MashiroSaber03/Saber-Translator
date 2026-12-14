//! Layer Comps to Files writes the types of the dialog's File Type list (#13947).

use super::*;
use photocraft_doc::Layer;
use photocraft_geom::Rect;

/// A transparent document with a red square layer and two comps: the square shown, and hidden.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 24, "background": "transparent"})).unwrap();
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

/// A directory made for one export and removed when dropped, also when an assertion panics.
struct OutDir(std::path::PathBuf);

impl std::ops::Deref for OutDir {
    type Target = std::path::Path;
    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

impl AsRef<std::path::Path> for OutDir {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for OutDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A fresh directory per call, so tests running at the same time never share files.
fn out_dir(tag: &str) -> OutDir {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("photocraft-comp-types-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    OutDir(dir)
}

fn export(format: &str) -> (OutDir, Vec<String>) {
    let dir = out_dir(format);
    let r = session().execute("file.export.layerCompsToFiles", json!({"dir": dir.to_string_lossy(), "format": format})).unwrap();
    let files = r["files"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    (dir, files)
}

/// The PNG IHDR colour type: 2 truecolour, 3 indexed, 6 truecolour with alpha.
fn png_color_type(path: &str) -> u8 {
    let bytes = std::fs::read(path).unwrap();
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "{path} is not a PNG");
    bytes[25]
}

#[test]
fn every_type_writes_one_file_per_comp_of_its_kind() {
    for (format, ext, magic) in [
        ("bmp", "bmp", &b"BM"[..]),
        ("jpg", "jpg", &b"\xff\xd8"[..]),
        ("pdf", "pdf", &b"%PDF-"[..]),
        ("psd", "psd", &b"8BPS"[..]),
        ("tiff", "tif", &b"II"[..]),
        ("png8", "png", &b"\x89PNG"[..]),
        ("png24", "png", &b"\x89PNG"[..]),
    ] {
        let (_dir, files) = export(format);
        assert_eq!(files.len(), 2, "{format}");
        for f in &files {
            let bytes = std::fs::read(f).unwrap();
            assert!(f.ends_with(&format!(".{ext}")) && (bytes.starts_with(magic) || (format == "tiff" && bytes.starts_with(b"MM"))), "{format}: {f}");
        }
    }
}

#[test]
fn targa_writes_a_tga_file_per_comp() {
    for format in ["tga", "targa"] {
        let (_dir, files) = export(format);
        assert_eq!(files.len(), 2, "{format}");
        assert!(files.iter().all(|f| f.ends_with(".tga") && photocraft_io::import("x.tga", &std::fs::read(f).unwrap()).is_ok()), "{format}");
    }
}

#[test]
fn png8_is_indexed_and_png24_is_truecolour() {
    let (dir8, files8) = export("png8");
    let (dir24, files24) = export("png24");
    for f in &files8 {
        assert_eq!(png_color_type(f), 3, "{f} is indexed");
        // The transparent areas keep alpha 0.
        let doc = photocraft_io::import("x.png", &std::fs::read(f).unwrap()).unwrap().document;
        let buf = photocraft_compose::flatten(&doc);
        let px = &buf.px;
        assert_eq!(px[0][3], 0.0, "{f}: the corner stays transparent");
    }
    for f in &files24 {
        assert_eq!(png_color_type(f), 6, "{f} is truecolour with alpha");
    }
    let _ = std::fs::remove_dir_all(&dir8);
    let _ = std::fs::remove_dir_all(&dir24);
}

#[test]
fn an_unknown_type_is_an_error_and_writes_nothing() {
    for format in ["", "../x", "a b", "nosuchtype"] {
        let dir = out_dir("unknown");
        let r = session().execute("file.export.layerCompsToFiles", json!({"dir": dir.to_string_lossy(), "format": format}));
        assert!(r.is_err(), "{format:?} is refused");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "{format:?} writes nothing");
    }
}
