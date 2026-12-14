//! The Normal Patch Transparent control records a boolean without changing the patch result (#12123).

use super::*;

fn checker_patch() -> Session {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 800, "height": 600, "depth": 8, "mode": "rgb"})).unwrap();
    session
        .edit("checker on green", |doc, active| {
            let bounds = doc.bounds();
            let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            surface.fill_rect(bounds, &[40.0 / 255.0, 160.0 / 255.0, 60.0 / 255.0, 1.0]);
            for row in 0..8 {
                for column in 0..8 {
                    let level = if (row + column) % 2 == 0 { 60.0 } else { 200.0 } / 255.0;
                    let (x, y) = (100 + 10 * column, 100 + 10 * row);
                    surface.fill_rect(Rect::new(x, y, x + 10, y + 10), &[level, level, level, 1.0]);
                }
            }
            Ok(())
        })
        .unwrap();
    session.execute("select.rect", json!({"x": 120, "y": 120, "width": 40, "height": 40})).unwrap();
    session
}

fn pixels(session: &Session) -> Vec<f32> {
    let active = session.active().unwrap();
    active.doc.layer(active.active_layer.unwrap()).unwrap().surface().unwrap().read_region(active.doc.bounds())
}

#[test]
fn transparent_keeps_the_destination_checker_pixels() {
    let mut session = checker_patch();
    let mut args = json!({"mode": "destination", "offset": [460, 280]});
    let before = pixels(&session);
    let default_result = session.execute("paint.patch", args.clone()).unwrap();
    let default_pixels = pixels(&session);
    assert_ne!(default_pixels, before, "the fixture must apply a real patch");

    for transparent in [false, true] {
        session.execute("edit.undo", json!({})).unwrap();
        args["transparent"] = json!(transparent);
        assert_eq!(session.execute("paint.patch", args.clone()).unwrap(), default_result);
        assert_eq!(pixels(&session), default_pixels, "transparent={transparent}");
    }
}

#[test]
fn transparent_rejects_non_boolean_values_before_editing() {
    let mut session = checker_patch();
    let before = session.active().unwrap().doc.clone();
    let history = session.active().unwrap().history.past_len();

    for transparent in [json!(null), json!("true"), json!(1)] {
        let error = session.execute("paint.patch", json!({"mode": "destination", "offset": [460, 280], "transparent": transparent})).unwrap_err();
        assert!(error.to_string().contains("transparent"), "{error}");
        let active = session.active().unwrap();
        assert!(std::sync::Arc::ptr_eq(&active.doc, &before));
        assert_eq!(active.history.past_len(), history);
    }
}
