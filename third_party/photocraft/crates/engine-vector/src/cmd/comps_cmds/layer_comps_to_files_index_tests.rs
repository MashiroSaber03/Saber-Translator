//! Layer Comps to Files can leave the running index out of the file names (#13941).

use super::*;

fn session(comps: &[&str]) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 12})).unwrap();
    for name in comps {
        s.execute("layerComp.new", json!({"name": name})).unwrap();
    }
    s
}

fn folder(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("photocraft-comp-index-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn export(s: &mut Session, dir: &std::path::Path, extra: Value) -> Result<Vec<String>> {
    let mut params = json!({"dir": dir.to_string_lossy(), "prefix": "lcomps-test", "format": "png24"});
    for (k, v) in extra.as_object().unwrap() {
        params[k] = v.clone();
    }
    let r = s.execute("file.export.layerCompsToFiles", params)?;
    Ok(r["files"].as_array().unwrap().iter().map(|f| std::path::Path::new(f.as_str().unwrap()).file_name().unwrap().to_string_lossy().into_owned()).collect())
}

#[test]
fn index_on_is_the_default_and_off_leaves_it_out() {
    let dir = folder("on-off");
    let mut s = session(&["Comp A", "Comp B"]);
    assert_eq!(export(&mut s, &dir, json!({})).unwrap(), ["lcomps-test_0000_Comp-A.png", "lcomps-test_0001_Comp-B.png"]);
    assert_eq!(export(&mut s, &dir, json!({"index": true})).unwrap(), ["lcomps-test_0000_Comp-A.png", "lcomps-test_0001_Comp-B.png"]);
    assert_eq!(export(&mut s, &dir, json!({"index": false})).unwrap(), ["lcomps-test_Comp-A.png", "lcomps-test_Comp-B.png"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn off_with_the_selected_comp_only_names_just_that_comp() {
    let dir = folder("one");
    let mut s = session(&["Comp A", "Comp B", "Comp C"]);
    let c = s.active().unwrap().doc.layer_comps[2].id;
    assert_eq!(export(&mut s, &dir, json!({"index": false, "comps": [c]})).unwrap(), ["lcomps-test_Comp-C.png"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn off_with_two_comps_of_one_name_is_an_error_and_writes_nothing() {
    let dir = folder("clash");
    let mut s = session(&["Same", "same"]);
    let err = export(&mut s, &dir, json!({"index": false})).unwrap_err().to_string();
    assert!(err.contains("more than one layer comp"), "{err}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    // With the index on, the same comps are written side by side.
    assert_eq!(export(&mut s, &dir, json!({})).unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}
