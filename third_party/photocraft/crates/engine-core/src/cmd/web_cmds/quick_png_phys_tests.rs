use serde_json::json;

#[test]
fn quick_png_keeps_resolution_with_each_metadata_choice() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 4, "resolution": 300, "background": "transparent"})).unwrap();
    let dpi = s.active().unwrap().doc.resolution_dpi;
    assert_eq!(dpi, 300.0);
    s.execute("file.fileInfo", json!({"copyright": "Example copyright", "description": "Private notes"})).unwrap();

    for (choice, copyright, description) in [("none", false, false), ("copyright", true, false), ("all", true, true)] {
        s.execute("file.export.exportPreferences", json!({"quickExportFormat": "png", "metadata": choice})).unwrap();
        let path = dir.path().join(format!("{choice}.png"));
        s.execute("file.export.quickExport", json!({"path": path.to_str().unwrap()})).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let png = photocraft_codecs::decode(&bytes).unwrap();
        let (x, y) = png.meta.dpi.unwrap_or_else(|| panic!("{choice}: missing PNG resolution"));
        assert!((x - dpi).abs() < 0.02 && (y - dpi).abs() < 0.02, "{choice}: {x} × {y} ppi");
        let xmp = png.meta.xmp.as_deref().unwrap_or_default();
        assert_eq!(xmp.contains("Example copyright"), copyright, "{choice}");
        assert_eq!(xmp.contains("Private notes"), description, "{choice}");
        if choice == "none" {
            // Traverse only actual PNG chunk headers, never the compressed image payload.
            let mut chunks = &bytes[8..];
            while !chunks.is_empty() {
                let len = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
                assert!(!matches!(&chunks[4..8], b"tEXt" | b"zTXt" | b"iTXt" | b"eXIf"), "unexpected metadata chunk");
                chunks = &chunks[12 + len..];
            }
        }
    }
}
