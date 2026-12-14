//! #21759: RAW Develop's ratings, labels and deletion marks reach the raw's sidecar on Done and come back on the next
//! open; Done moves a raw marked for deletion to the system's trash, and never deletes it for good.

use super::*;
use serde_json::json;

/// The rating and label of the sidecar bytes `bytes`.
fn marks_of(bytes: &[u8]) -> photocraft_io::camera_raw_xmp::Marks {
    let mut settings = CameraRaw::default();
    photocraft_io::camera_raw_xmp::load(&mut settings, bytes).expect("a sidecar PhotoCraft reads").marks
}

/// The trash calls the app made, and the app with a trash that records them.
fn recording_trash(app: &mut PhotocraftApp) -> Arc<std::sync::Mutex<Vec<String>>> {
    let moved: Arc<std::sync::Mutex<Vec<String>>> = Default::default();
    let sink = moved.clone();
    app.services.trash = Some(Box::new(move |path: &str| {
        sink.lock().unwrap().push(path.to_string());
        Ok(())
    }));
    moved
}

#[test]
fn done_writes_the_rating_and_label_and_the_next_open_shows_them() {
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("marks", None);
    let ctx = app.ctx().clone();
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    let reply = menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"rating": 4, "label": "approved"}}})).unwrap().unwrap();
    assert_eq!(reply["photos"][0]["rating"], json!(4), "the reply shows the mark: {reply}");
    let r = done(&mut app, &ctx).unwrap();
    assert_eq!(r["saved"], json!(["IMG_0100.xmp"]), "a rating and a label alone are worth a sidecar: {r}");
    let bytes = written.lock().unwrap().last().map(|(_, b)| b.clone()).expect("the sidecar was written");
    let marks = marks_of(&bytes);
    assert_eq!((marks.rating, marks.label.as_deref()), (4, Some("Approved")), "written as xmp:Rating and xmp:Label");

    // The next open reads them back into the dialog's tile.
    std::fs::write(sidecar_path(&raw_path), &bytes).unwrap();
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    let reply = describe(&app);
    assert_eq!((reply["photos"][0]["rating"].clone(), reply["photos"][0]["label"].clone()), (json!(4), json!("approved")), "{reply}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn done_moves_a_raw_marked_for_deletion_to_the_trash_and_keeps_no_sidecar_for_it() {
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("trash", None);
    let ctx = app.ctx().clone();
    let moved = recording_trash(&mut app);
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    let docs = app.session.documents().len();
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"contrast": 20, "markedForDeletion": true}}})).unwrap().unwrap();
    let r = done(&mut app, &ctx).unwrap();
    assert_eq!(r["trashed"], json!(["IMG_0100.cr2"]), "{r}");
    assert_eq!(moved.lock().unwrap().clone(), vec![raw_path.clone()], "the raw file goes to the trash");
    assert!(written.lock().unwrap().is_empty(), "no sidecar for a file that goes to the trash");
    assert!(app.raw.is_none() && app.session.documents().len() < docs, "Done closes it");
    assert!(app.ui.status.contains("trash"), "the status says where it went: {}", app.ui.status);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn without_a_trash_the_marked_raw_stays_and_the_user_is_told() {
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("no-trash", None);
    let ctx = app.ctx().clone();
    app.services.trash = Some(Box::new(|_: &str| Err("the volume has no trash".to_string())));
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"markedForDeletion": true, "rating": 3, "contrast": 20}}})).unwrap().unwrap();
    let r = done(&mut app, &ctx).unwrap();
    assert_eq!((r["trashed"].clone(), r["notTrashed"].clone()), (json!([]), json!(["IMG_0100.cr2"])), "{r}");
    // The raw that stays keeps its edits in its sidecar.
    let bytes = written.lock().unwrap().last().map(|(_, b)| b.clone()).expect("the kept raw's sidecar was written");
    let mut back = CameraRaw::default();
    let report = photocraft_io::camera_raw_xmp::load(&mut back, &bytes).unwrap();
    assert_eq!((back.contrast, report.marks.rating), (20.0, 3), "its settings and rating are kept");
    assert!(std::path::Path::new(&raw_path).exists(), "the file is never deleted for good");
    assert!(app.ui.notices.iter().any(|n| n.title.contains("IMG_0100.cr2") && n.title.contains("trash")), "a notice says it was kept");

    // With no trash service at all (the web), nothing moves either.
    app.services.trash = None;
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"markedForDeletion": true}}})).unwrap().unwrap();
    let r = done(&mut app, &ctx).unwrap();
    assert_eq!(r["notTrashed"], json!(["IMG_0100.cr2"]), "{r}");
    assert!(std::path::Path::new(&raw_path).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unmarked_raw_is_never_moved_and_open_keeps_the_marks_in_its_sidecar() {
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("open-marks", None);
    let ctx = app.ctx().clone();
    let moved = recording_trash(&mut app);
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    // Marked and unmarked again: Open develops it and writes its sidecar with the rating, and nothing moves.
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"markedForDeletion": true}}})).unwrap().unwrap();
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"markedForDeletion": false, "rating": 2, "contrast": 10}}})).unwrap().unwrap();
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"commit": true}})).unwrap().unwrap();
    assert!(moved.lock().unwrap().is_empty(), "Open moves nothing to the trash");
    let bytes = written.lock().unwrap().last().map(|(_, b)| b.clone()).expect("Open writes the sidecar");
    assert_eq!(marks_of(&bytes).rating, 2, "the sidecar Open writes keeps the rating");
    let _ = std::fs::remove_dir_all(&dir);
}
