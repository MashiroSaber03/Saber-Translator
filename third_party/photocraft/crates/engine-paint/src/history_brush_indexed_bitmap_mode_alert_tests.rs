//! #17841: in an Indexed Color or Bitmap document the History Brush refuses a source state of
//! another colour mode (RGB, Grayscale) with the colour mode alert of #12842, adding no state and
//! changing no pixel. The check runs before the layer lookup, so this text wins over "the target
//! did not exist" that the Indexed conversion's new layer would give. Sources of the same mode
//! paint as before.

use serde_json::{Value, json};

use crate::Session;
use crate::retouch_cmds::LiveRetouch;

const MODE: &str = "Could not use the history brush because the current color mode does not match that of the history state.";

/// Rows Open (white), Fill (red) in a `mode` document.
fn session(mode: &str) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 24, "height": 16, "mode": mode, "depth": 8, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s
}

fn steps(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn last_row(s: &Session) -> usize {
    s.active().unwrap().history.entries().len() - 1
}

fn params(state: Value) -> Value {
    json!({"points": [[4, 8], [20, 8]], "size": 6, "hardness": 100, "state": state})
}

fn refused(s: &mut Session, state: Value, case: &str) -> String {
    let (before, n) = (s.active().unwrap().doc.clone(), steps(s));
    let e = s.execute("paint.historyBrush", params(state)).expect_err(case).to_string();
    assert_eq!(steps(s), n, "{case}: no state");
    assert!(s.active().unwrap().doc == before, "{case}: no pixel changed");
    e
}

fn to_bitmap(s: &mut Session) {
    s.execute("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
}

#[test]
fn an_indexed_document_refuses_the_rgb_state_from_before_the_conversion() {
    for state in [json!(1), json!(0), Value::Null] {
        let mut s = session("rgb");
        s.execute("image.mode.indexedColor", json!({})).unwrap();
        let case = format!("indexed, state {state}");
        assert_eq!(refused(&mut s, state, &case), MODE, "{case}");
    }
}

#[test]
fn a_bitmap_document_refuses_an_rgb_or_grayscale_state() {
    // RGB → Grayscale → Bitmap: the RGB fill state and the Grayscale state just before Bitmap.
    let mut s = session("rgb");
    s.execute("image.mode.grayscale", json!({})).unwrap();
    let gray_row = last_row(&s);
    to_bitmap(&mut s);
    assert_eq!(refused(&mut s, json!(1), "bitmap, RGB state"), MODE);
    assert_eq!(refused(&mut s, json!(gray_row), "bitmap, Grayscale state"), MODE);
    assert_eq!(refused(&mut s, Value::Null, "bitmap, default source"), MODE);

    // A Grayscale document converted to Bitmap.
    let mut g = session("gray");
    to_bitmap(&mut g);
    assert_eq!(refused(&mut g, json!(1), "gray document to bitmap"), MODE);
}

#[test]
fn the_live_preview_is_refused_too() {
    let mut s = session("rgb");
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    let e = LiveRetouch::begin(&s, "paint.historyBrush", &params(json!(1))).err().map(|e| e.to_string());
    assert_eq!(e.as_deref(), Some(MODE));
}

#[test]
fn a_source_of_the_same_mode_still_paints() {
    let mut s = session("rgb");
    s.execute("image.mode.indexedColor", json!({})).unwrap();
    let row = last_row(&s);
    s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
    let (before, n) = (s.active().unwrap().doc.clone(), steps(&s));
    let r = s.execute("paint.historyBrush", params(json!(row))).unwrap();
    assert!(!r["damage"].is_null(), "{r}");
    assert_eq!(steps(&s), n + 1);
    assert!(s.active().unwrap().doc != before, "the Indexed state painted");
}
