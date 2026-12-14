use super::*;

const COMMAND: &str = "file.export.saveForWebLegacy";

fn document(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s
}

fn assert_refused(s: &mut Session, reason: &str) {
    let attempted = s.execute(COMMAND, json!({}));
    assert!(!s.is_enabled(COMMAND), "expected a disabled command for {reason}, got {attempted:?}");
    assert!(matches!(&attempted, Err(EngineError::Disabled(id, why)) if id == COMMAND && why.contains(reason)), "{attempted:?}");
}

fn assert_available(s: &mut Session) {
    let doc = &s.active().unwrap().doc;
    assert!(s.is_enabled(COMMAND), "Save for Web is available for {:?} at {:?}", doc.mode, doc.depth);
    let estimate = s.execute(COMMAND, json!({})).unwrap();
    assert!(estimate["bytes"].as_u64().is_some_and(|bytes| bytes > 0), "{estimate}");
}

#[test]
fn save_for_web_no_document_is_refused() {
    assert_refused(&mut crate::session(), "no document open");
}

#[test]
fn save_for_web_float_documents_are_refused() {
    for mode in ["rgb", "gray", "cmyk", "lab"] {
        let mut s = document(mode, 32);
        assert_eq!(s.active().unwrap().doc.depth, SampleType::F32);
        assert_refused(&mut s, "32-bit");
    }
}

#[test]
fn save_for_web_multichannel_documents_are_refused_at_both_integer_depths() {
    for depth in [8, 16] {
        let mut s = document("rgb", depth);
        s.execute("image.mode.multichannel", json!({})).unwrap();
        let doc = &s.active().unwrap().doc;
        assert_eq!(doc.mode, ColorMode::Multichannel);
        assert_eq!(doc.depth.bits(), depth);
        assert_refused(&mut s, "Multichannel");
    }
}

#[test]
fn save_for_web_reenables_after_conversion_from_float_with_layers() {
    let mut s = document("rgb", 8);
    s.execute("layer.new.layer", json!({})).unwrap();
    for integer_depth in ["image.mode.bits16", "image.mode.bits8"] {
        s.execute("image.mode.bits32", json!({})).unwrap();
        assert_refused(&mut s, "32-bit");
        s.execute(integer_depth, json!({})).unwrap();
        assert_available(&mut s);
    }
}

#[test]
fn save_for_web_integer_documents_keep_their_estimates() {
    for mode in ["rgb", "gray", "cmyk", "lab"] {
        for depth in [8, 16] {
            assert_available(&mut document(mode, depth));
        }
    }
    for (source, expected, command, params) in [
        ("rgb", ColorMode::Indexed, "image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none"})),
        ("gray", ColorMode::Bitmap, "image.mode.bitmap", json!({"method": "threshold"})),
    ] {
        let mut s = document(source, 8);
        s.execute(command, params).unwrap();
        assert_eq!(s.active().unwrap().doc.mode, expected);
        assert_available(&mut s);
        s.execute("image.mode.bits16", json!({})).unwrap();
        assert_eq!((s.active().unwrap().doc.mode, s.active().unwrap().doc.depth), (expected, SampleType::U16));
        assert_available(&mut s);
    }
}
