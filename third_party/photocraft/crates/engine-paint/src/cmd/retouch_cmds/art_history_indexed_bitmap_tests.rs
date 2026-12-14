use serde_json::{Value, json};

use super::art_history_noop_state_tests::{held_back_session, steps, stroke};
use crate::Session;

const INDEXED: &str = "Could not use the art history brush because it cannot paint in the current color mode.";
const MODE: &str = "Could not use the art history brush because the current color mode does not match that of the history state.";
const BITMAP: &str = "Could not use the art history brush because it does not work with Bitmap images (convert image to Grayscale mode to edit).";

fn last_row(session: &Session) -> usize {
    session.active().unwrap().history.entries().len() - 1
}

fn assert_refused(session: &mut Session, state: usize, points: Value, expected: &str) {
    let history = steps(session);
    let document = session.active().unwrap().doc.clone();
    let error = stroke(session, json!({"state": state, "points": points, "tolerance": 0})).unwrap_err().to_string();
    assert_eq!(error, expected, "source row {state}, points {points}");
    assert_eq!(steps(session), history, "the refusal adds no history step");
    assert_eq!(session.active().unwrap().doc, document, "the refusal leaves the pixels unchanged");
}

#[test]
fn indexed_art_history_refuses_pixels_after_checking_the_source_mode() {
    let mut session = held_back_session(8);
    let rgb = last_row(&session);
    session.execute("image.mode.indexedColor", json!({})).unwrap();
    let indexed = last_row(&session);
    session.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
    for points in [json!([[24, 16]]), json!([[8, 16], [40, 16]])] {
        assert_refused(&mut session, indexed, points.clone(), INDEXED);
        assert_refused(&mut session, rgb, points, MODE);
    }
}

#[test]
fn bitmap_art_history_refuses_pixels_before_checking_the_source_mode() {
    let mut session = held_back_session(8);
    let rgb = last_row(&session);
    session.execute("image.mode.grayscale", json!({})).unwrap();
    let grayscale = last_row(&session);
    session.execute("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
    let bitmap = last_row(&session);
    for state in [bitmap, grayscale, rgb] {
        for points in [json!([[24, 16]]), json!([[8, 16], [40, 16]])] {
            assert_refused(&mut session, state, points, BITMAP);
        }
    }
}
