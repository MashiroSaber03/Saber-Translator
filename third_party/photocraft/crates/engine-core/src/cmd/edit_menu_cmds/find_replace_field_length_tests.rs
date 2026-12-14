//! Find What and Change To refuse values longer than 255 characters over automation (#18269).

use serde_json::json;

#[test]
fn find_longer_than_255_is_refused_by_name() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let find = "a".repeat(256);
    let err = s.execute("edit.findAndReplaceText", json!({"find": find, "replace": "x"})).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("find"), "{msg}");
    assert!(msg.contains("255"), "{msg}");
}

#[test]
fn replace_longer_than_255_is_refused_by_name() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let replace = "b".repeat(256);
    let err = s.execute("edit.findAndReplaceText", json!({"find": "hello", "replace": replace})).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("replace"), "{msg}");
    assert!(msg.contains("255"), "{msg}");
}

#[test]
fn find_and_replace_of_255_characters_are_accepted() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
    let find = "c".repeat(255);
    let replace = "d".repeat(255);
    // No type layer holds that Find text; the command still accepts the lengths and reports no matches.
    let r = s.execute("edit.findAndReplaceText", json!({"find": find, "replace": replace})).unwrap();
    assert_eq!(r["count"], 0);
}
