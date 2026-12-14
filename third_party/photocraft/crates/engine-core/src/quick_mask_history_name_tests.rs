//! #17493: entering Quick Mask is the History state "Enter Quick Mask", as in the reference
//! application; leaving stays "Exit Quick Mask".

use serde_json::{Value, json};

use crate::Session;

/// Runs `cmd` and returns the History states it added.
fn added(s: &mut Session, cmd: &str, p: Value) -> Vec<String> {
    let before = s.active().unwrap().history.entries().len();
    s.execute(cmd, p).unwrap_or_else(|e| panic!("{cmd}: {e}"));
    s.active().unwrap().history.entries()[before..].to_vec()
}

#[test]
fn entering_and_leaving_quick_mask_name_their_states() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 40})).unwrap();
    assert_eq!(added(&mut s, "select.editInQuickMaskMode", json!({"on": true})), ["Enter Quick Mask"]);
    assert_eq!(added(&mut s, "select.editInQuickMaskMode", json!({"on": false})), ["Exit Quick Mask"]);
}
