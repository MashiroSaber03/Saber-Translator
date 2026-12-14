//! Fill › History refuses a source state of another colour mode or bit depth than the document,
//! adding no state and changing no pixel, and fills again once they match (#17463). Both
//! `edit.fill` with `contents: "history"` and ⌘⌥⌫ (`edit.fillHistory`) are checked. An Indexed Color document
//! refuses History whatever the source (#17476).

use serde_json::{Value, json};

use crate::Session;

const FILLS: [(&str, &str); 2] = [("edit.fill", "contents"), ("edit.fillHistory", "")];

/// Rows Open (white), Fill (red), Fill (white), with the red row as the History Brush source.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 24, "height": 16, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
    s.execute("history.setSource", json!({"state": 1})).unwrap();
    s
}

fn rows(s: &Session) -> usize {
    s.active().unwrap().history.entries().len()
}

/// Only `edit.fill` takes `contents`; the key command sets it itself.
fn params(key: &str) -> Value {
    if key.is_empty() { json!({}) } else { json!({ key: "history" }) }
}

fn refused(s: &mut Session, case: &str) {
    refused_with(s, case, "colour mode and bit depth");
}

fn refused_with(s: &mut Session, case: &str, why: &str) {
    for (cmd, key) in FILLS {
        let (before, n) = (s.active().unwrap().doc.clone(), s.active().unwrap().history.past_len());
        let e = s.execute(cmd, params(key)).expect_err(&format!("{case}: {cmd}")).to_string();
        assert!(e.contains(why), "{case}: {cmd}: {e}");
        assert_eq!(s.active().unwrap().history.past_len(), n, "{case}: {cmd}: no state");
        assert!(s.active().unwrap().doc == before, "{case}: {cmd}: no pixel changed");
    }
}

/// Both commands fill from the source: the pixels change, one state named "Fill" is added (each
/// fill is undone before the next command runs).
fn fills(s: &mut Session, case: &str) {
    for (cmd, key) in FILLS {
        let (before, n) = (s.active().unwrap().doc.clone(), rows(s));
        s.execute(cmd, params(key)).unwrap_or_else(|e| panic!("{case}: {cmd}: {e}"));
        assert_eq!(rows(s), n + 1, "{case}: {cmd}: one state");
        assert_eq!(s.active().unwrap().history.entries().last().map(String::as_str), Some("Fill"), "{case}: {cmd}");
        assert!(s.active().unwrap().doc != before, "{case}: {cmd}: the red source filled");
        s.execute("history.undo", json!({})).unwrap();
    }
}

#[test]
fn another_mode_or_depth_than_the_source_is_refused() {
    let changes = ["image.mode.bits16", "image.mode.bits32", "image.mode.lab", "image.mode.grayscale", "image.mode.cmyk"];
    for change in changes {
        let mut s = session();
        s.execute(change, json!({})).unwrap();
        refused(&mut s, change);
    }
    let mut s = session();
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    refused_with(&mut s, "image.mode.indexedColor", INDEXED);
}

/// The refusal of History in any Indexed Color document (#17476).
const INDEXED: &str = "not available in Indexed Color";

#[test]
fn a_matching_mode_and_depth_fills_again() {
    for (there, back) in [("image.mode.bits16", "image.mode.bits8"), ("image.mode.lab", "image.mode.rgb")] {
        let mut s = session();
        s.execute(there, json!({})).unwrap();
        s.execute(back, json!({})).unwrap();
        fills(&mut s, &format!("{there} and back"));
    }
}

/// What counts is the source state: a source taken after the conversion fills. In Indexed Color History stays
/// refused even then (#17476).
#[test]
fn a_source_set_to_the_converted_state_fills() {
    for change in ["image.mode.bits16", "image.mode.indexedColor"] {
        let mut s = session();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute(change, json!({})).unwrap();
        let converted = rows(&s) - 1;
        s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
        s.execute("history.setSource", json!({"state": converted})).unwrap();
        if change == "image.mode.indexedColor" {
            refused_with(&mut s, change, INDEXED);
        } else {
            fills(&mut s, change);
        }
    }
}

#[test]
fn a_16_bit_source_with_an_8_bit_current_state_is_refused() {
    let mut s = session();
    s.execute("image.mode.bits16", json!({})).unwrap();
    let converted = rows(&s) - 1;
    s.execute("history.setSource", json!({"state": converted})).unwrap();
    s.execute("history.selectState", json!({"state": converted - 1})).unwrap();
    refused(&mut s, "stepped back to 8 bit");
}

/// Changes that keep the colour mode, bit depth and canvas size are not part of the rule.
#[test]
fn changes_outside_the_rule_keep_filling() {
    let changes = [
        ("image.imageSize", json!({"resolution": 144, "resample": "none"})),
        ("edit.convertToProfile", json!({"profile": "display-p3", "intent": "relative"})),
        ("image.imageRotation.180", json!({})),
        ("image.imageRotation.flipCanvasHorizontal", json!({})),
    ];
    for (change, p) in changes {
        let mut s = session();
        s.execute(change, p).unwrap();
        fills(&mut s, change);
    }
}
