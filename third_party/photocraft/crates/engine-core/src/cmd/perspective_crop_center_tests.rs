use serde_json::{Value, json};

use crate::Session;

const CROP: &str = "image.perspectiveCrop";
const SKEWED: [[f64; 2]; 4] = [[100.0, 50.0], [700.0, 80.0], [760.0, 450.0], [40.0, 420.0]];
const RECTANGLE: [[f64; 2]; 4] = [[100.0, 50.0], [700.0, 50.0], [700.0, 450.0], [100.0, 450.0]];

fn new_document(session: &mut Session, width: u32, height: u32) {
    session.execute("file.new", json!({"width": width, "height": height, "background": "white"})).unwrap();
}

fn size(session: &Session) -> (u32, u32) {
    let size = session.active().unwrap().doc.size;
    (size.width, size.height)
}

fn recorded_crop(session: &mut Session, params: Value) -> Value {
    session.execute("actions.record", json!({"name": "Crop photograph"})).unwrap();
    session.execute(CROP, params).unwrap();
    session.execute("actions.stop", json!({})).unwrap();
    let action = session.execute("actions.get", json!({"action": "Crop photograph"})).unwrap();
    let [step] = action["steps"].as_array().unwrap().as_slice() else { panic!("expected one recorded crop: {action}") };
    assert_eq!(step[0], CROP);
    step[1].clone()
}

#[test]
fn free_crop_records_the_pre_crop_center_and_replays_the_same_size() {
    let mut session = crate::session();
    new_document(&mut session, 800, 500);
    let params = recorded_crop(&mut session, json!({"corners": SKEWED}));
    assert_eq!(params["center"], json!([400.0, 250.0]));
    assert!(params.get("width").is_none() && params.get("height").is_none());
    let recorded = size(&session);
    assert!(recorded.0.abs_diff(732) <= 1 && recorded.1.abs_diff(588) <= 1, "recorded {recorded:?}");

    new_document(&mut session, 1600, 1000);
    session.execute(CROP, json!({"corners": SKEWED})).unwrap();
    assert_ne!(size(&session), recorded, "the larger document has a different default centre");

    new_document(&mut session, 1600, 1000);
    let played = session.execute("actions.play", json!({"action": "Crop photograph"})).unwrap();
    assert!(played.get("failed").is_none(), "{played}");
    assert_eq!(size(&session), recorded);
}

#[test]
fn recording_preserves_explicit_center_and_omits_it_for_fully_sized_crops() {
    for (options, expected_center, expected_size) in
        [(json!({"center": [400.0, 250.0]}), Some(json!([400.0, 250.0])), (732, 588)), (json!({"width": 400, "height": 300}), None, (400, 300))]
    {
        let mut session = crate::session();
        new_document(&mut session, 1600, 1000);
        let mut params = json!({"corners": SKEWED});
        params.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
        let step = recorded_crop(&mut session, params);
        assert_eq!(step.get("center"), expected_center.as_ref());
        let (w, h) = size(&session);
        if expected_center.is_some() {
            assert!(w.abs_diff(expected_size.0) <= 1 && h.abs_diff(expected_size.1) <= 1, "{w} x {h}");
        } else {
            assert_eq!((w, h), expected_size);
        }
    }
}

#[test]
fn one_sided_crop_records_its_center_and_replays_its_free_size_proportions() {
    for options in [json!({"width": 661, "height": null}), json!({"height": 400})] {
        let mut session = crate::session();
        new_document(&mut session, 1600, 1000);
        let mut params = json!({"corners": SKEWED});
        params.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
        let step = recorded_crop(&mut session, params);
        assert_eq!(step["center"], json!([800.0, 500.0]));
        let recorded = size(&session);

        new_document(&mut session, 800, 500);
        let played = session.execute("actions.play", json!({"action": "Crop photograph"})).unwrap();
        assert!(played.get("failed").is_none(), "{played}");
        assert_eq!(size(&session), recorded);
    }
}

#[test]
fn invalid_centers_do_not_edit_and_rectangular_crops_ignore_valid_centers() {
    let mut session = crate::session();
    new_document(&mut session, 800, 500);
    let before = session.active().unwrap().doc.clone();
    for center in [json!([]), json!([400]), json!([400, 250, 0]), json!([400, null]), json!(["400", 250]), json!({"x": 400, "y": 250})] {
        let error = session.execute(CROP, json!({"corners": RECTANGLE, "center": center})).unwrap_err();
        assert!(error.to_string().contains("`center`"), "{error}");
        assert!(std::sync::Arc::ptr_eq(&session.active().unwrap().doc, &before));
    }

    for center in [Value::Null, json!([400.5, 250.25]), json!([-150.0, 1200.0])] {
        new_document(&mut session, 800, 500);
        session.execute(CROP, json!({"corners": RECTANGLE, "center": center})).unwrap();
        assert_eq!(size(&session), (600, 400));
    }
}
