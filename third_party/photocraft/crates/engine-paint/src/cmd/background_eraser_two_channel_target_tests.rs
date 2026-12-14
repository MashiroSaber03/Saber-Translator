//! With two of an RGB document's three colour channels targeted, `paint.backgroundEraser` refuses
//! with the reference application's alert (#18096): nothing is written, no History state, and the
//! live preview refuses too. All three colour channels erase as the composite. Partial sets in
//! CMYK and Lab documents were not measured and keep erasing those channels (#12488).

use super::transparency_lock_tests::{session, target};
use super::*;

const CLICK: [[f64; 2]; 1] = [[32.0, 20.0]];
const DRAG: [[f64; 2]; 3] = [[8.0, 20.0], [32.0, 20.0], [56.0, 20.0]];

fn stroke(points: &[[f64; 2]], extra: Value) -> Value {
    let mut p = json!({"points": points, "size": 20, "hardness": 1, "tolerance": 50});
    if let (Some(p), Some(extra)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(extra.clone());
    }
    p
}

/// Runs `p` and the live preview of its first point, expecting both refused with the alert text
/// and the document (pixels, layers, History) left as it was.
fn assert_refused(s: &mut Session, p: Value, case: &str) {
    let (doc, steps) = (s.active().unwrap().doc.clone(), s.active().unwrap().history.past_len());
    let mut first = p.clone();
    first["points"] = json!([p["points"][0]]);
    let live = live_background_eraser(s, &first).err().map(|e| e.to_string());
    assert_eq!(live.as_deref(), Some(CHANNEL_TARGET_REFUSED), "{case}: the live preview shows nothing");
    let err = s.execute("paint.backgroundEraser", p).unwrap_err().to_string();
    assert_eq!(err, CHANNEL_TARGET_REFUSED, "{case}");
    let st = s.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&doc, &st.doc), "{case}: nothing erased");
    assert_eq!(st.history.past_len(), steps, "{case}: no History step");
}

/// Runs `p`, expecting it to erase as one History step.
fn assert_erases(s: &mut Session, p: Value, case: &str) {
    let id = s.active().unwrap().active_layer.unwrap();
    let (before, steps) = (s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().clone(), s.active().unwrap().history.past_len());
    s.execute("paint.backgroundEraser", p).unwrap_or_else(|e| panic!("{case}: {e}"));
    let st = s.active().unwrap();
    assert!(*st.doc.layer(id).unwrap().surface().unwrap() != before, "{case}: erased");
    assert_eq!(st.history.past_len(), steps + 1, "{case}: one History step");
}

#[test]
fn two_colour_channels_from_the_channels_panel_refuse_the_click_and_the_drag() {
    for depth in [8, 16] {
        for (first, second) in [("red", "green"), ("green", "blue"), ("red", "blue")] {
            for points in [&CLICK[..], &DRAG[..]] {
                let mut s = session(depth);
                s.execute("channel.target", json!({"channel": first})).unwrap();
                s.execute("channel.target", json!({"channel": second, "extend": true})).unwrap();
                assert_refused(&mut s, stroke(points, json!({})), &format!("{depth}-bit, {first} + {second}, {} points", points.len()));
            }
        }
    }
}

#[test]
fn two_colour_channels_as_the_target_param_refuse_too() {
    for colors in [[0, 1], [0, 2], [1, 2]] {
        let mut s = session(8);
        assert_refused(&mut s, stroke(&DRAG, json!({"target": {"colors": colors}})), &format!("colors {colors:?}"));
    }
}

#[test]
fn all_three_colour_channels_still_erase_as_the_composite() {
    for depth in [8, 16] {
        let mut s = session(depth);
        s.execute("channel.target", json!({"channel": "red"})).unwrap();
        s.execute("channel.target", json!({"channel": "green", "extend": true})).unwrap();
        s.execute("channel.target", json!({"channel": "blue", "extend": true})).unwrap();
        assert_erases(&mut s, stroke(&CLICK, json!({})), &format!("{depth}-bit, the three channels from the panel"));
        assert_eq!(target(&s).surface().unwrap().rgba(32, 20)[3], 0.0, "{depth}-bit: erased to transparency");

        let mut s = session(depth);
        assert_erases(&mut s, stroke(&DRAG, json!({"target": {"colors": [0, 1, 2]}})), &format!("{depth}-bit, colors [0, 1, 2]"));
    }
}
