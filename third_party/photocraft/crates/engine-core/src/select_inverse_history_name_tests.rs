//! #19569: Select Inverse records its canvas-menu name without changing the selection operation.

use crate::Session;
use serde_json::json;

fn mask(session: &Session) -> Vec<f32> {
    let selection = session.active().unwrap().doc.selection.as_ref().unwrap();
    (0..3)
        .flat_map(|y| {
            (0..4).map(move |x| {
                let mut value = [0.0];
                selection.read_pixel(x, y, &mut value);
                value[0]
            })
        })
        .collect()
}

#[test]
fn select_inverse_records_one_named_state_and_inverts_the_selection() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 4, "height": 3})).unwrap();
    session.execute("select.rect", json!({"x": 1, "y": 1, "width": 2, "height": 1})).unwrap();
    let before = mask(&session);
    let steps = session.active().unwrap().history.past_len();

    session.execute("select.inverse", json!({})).unwrap();

    let active = session.active().unwrap();
    assert_eq!(active.history.past_len(), steps + 1);
    assert_eq!(active.history.undo_label(), Some("Select Inverse"));
    let inverted = mask(&session);
    for (original, inverse) in before.iter().zip(&inverted) {
        assert_eq!(*inverse, 1.0 - original);
    }
    assert_eq!(session.execute("document.inspect", json!({})).unwrap()["selectionBounds"], json!([0, 0, 4, 3]));

    session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(mask(&session), before, "one undo restores the original selection");
    session.execute("edit.redo", json!({})).unwrap();
    assert_eq!(mask(&session), inverted);
    assert_eq!(session.active().unwrap().history.undo_label(), Some("Select Inverse"));
}
