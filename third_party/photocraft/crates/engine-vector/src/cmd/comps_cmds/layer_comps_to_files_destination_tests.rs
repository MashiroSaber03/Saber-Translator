//! Layer Comps to Files needs a destination that exists, and writes nothing without one (#13953).

use super::*;

/// A fresh empty folder of its own.
fn folder(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("photocraft-comp-dest-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 12})).unwrap();
    s.execute("layerComp.new", json!({"name": "Comp A"})).unwrap();
    s
}

#[test]
fn an_empty_or_missing_destination_is_an_error() {
    for params in [json!({}), json!({"dir": ""}), json!({"dir": "   "})] {
        let err = session().execute("file.export.layerCompsToFiles", params.clone()).unwrap_err().to_string();
        assert!(err.contains("destination"), "{params}: {err}");
    }
}

#[test]
fn a_destination_that_does_not_exist_is_named_and_not_created() {
    let parent = folder("missing");
    let missing = parent.join("nosuchdir").join("x");
    let err = session().execute("file.export.layerCompsToFiles", json!({"dir": missing.to_string_lossy()})).unwrap_err().to_string();
    assert!(err.contains("does not exist") && err.contains("nosuchdir"), "{err}");
    assert!(!parent.join("nosuchdir").exists(), "no folder is created");
    let _ = std::fs::remove_dir_all(&parent);
}

#[test]
fn an_existing_destination_still_works() {
    let dir = folder("exists");
    let r = session().execute("file.export.layerCompsToFiles", json!({"dir": dir.to_string_lossy()})).unwrap();
    assert_eq!(r["files"].as_array().unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}
