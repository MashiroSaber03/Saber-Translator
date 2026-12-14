//! The open-time dialog's Reset to Open, Reset to Default and Apply Previous Settings: the defaults are the Camera Raw
//! Defaults' (Auto when that is on), and Open keeps the shown raw's settings for Apply Previous in the next window.

use serde_json::json;

use super::sync_tests::{kept, shown, three_raws, ui};
use super::{PhotocraftApp, filmstrip};

#[test]
fn open_keeps_the_settings_that_apply_previous_gives_the_next_raws() {
    let (mut app, ctx) = three_raws();
    let reply = ui(&mut app, &ctx, json!({"set": {"exposure": 0.7, "vibrance": 25.0}})).unwrap();
    assert_eq!(reply["settingsMenu"]["applyPrevious"], json!(false), "no raw has opened yet");
    assert!(ui(&mut app, &ctx, json!({"set": {"applyPrevious": true}})).is_err(), "and the field says so");
    let previous = shown(&app);
    ui(&mut app, &ctx, json!({"commit": true})).unwrap();
    assert!(app.raw.is_none(), "Open closed the dialog");

    reopen(&mut app, &ctx);
    let reply = ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    assert_eq!(reply["settingsMenu"]["applyPrevious"], json!(true), "{}", reply["settingsMenu"]);
    ui(&mut app, &ctx, json!({"set": {"applyPrevious": true}})).unwrap();
    assert_eq!(shown(&app), previous, "the shown raw takes the settings the last Open kept");
    assert_eq!(kept(&app, 1), Some(previous), "so does the other selected raw");
    assert_eq!(kept(&app, 2), None, "a raw not selected is left alone");
}

#[test]
fn reset_to_default_gives_the_camera_raw_defaults_auto_and_reset_to_open_the_opening_settings() {
    let (mut app, ctx) = three_raws();
    app.run("prefs.set", json!({"path": "rawDefaults.applyAutoTone", "value": true})).unwrap();
    // Opened again, the raws open with Auto, which is also their default.
    ui(&mut app, &ctx, json!({"cancel": true})).unwrap();
    reopen(&mut app, &ctx);
    let opened = shown(&app);
    assert!(!opened.is_identity(), "Auto changes this raw's settings, so the defaults differ from the plain ones");
    let reply = ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    assert_eq!(reply["settingsMenu"]["resetToDefault"], json!(false), "at its defaults, Reset to Default is disabled");

    ui(&mut app, &ctx, json!({"set": {"exposure": 3.0, "clarity": 40.0}})).unwrap();
    assert_eq!(kept(&app, 1).map(|s| s.clarity), Some(40.0));
    ui(&mut app, &ctx, json!({"set": {"resetToDefault": true}})).unwrap();
    assert_eq!(shown(&app), opened, "Reset to Default gives the shown raw the Camera Raw Defaults' Auto");
    assert_eq!(kept(&app, 1).map(|s| s.clarity), Some(0.0), "and resets the other selected raw too");

    ui(&mut app, &ctx, json!({"set": {"contrast": 30.0}})).unwrap();
    ui(&mut app, &ctx, json!({"set": {"resetToOpen": true}})).unwrap();
    assert_eq!(shown(&app), opened, "Reset to Open gives back what the raw opened with");
    ui(&mut app, &ctx, json!({"undo": true})).unwrap();
    assert_eq!(shown(&app).contrast, 30.0, "one undo takes the reset back");
}

/// Opens two raws again and shows the first: a new RAW Develop window.
fn reopen(app: &mut PhotocraftApp, ctx: &egui::Context) {
    use photocraft_raw::testgen::{DngSpec, mosaic, scene};
    let (w, h) = (48, 32);
    let mut spec = DngSpec::cfa(w, h, mosaic(&scene(w, h), w, [0, 1, 1, 2], 0, 30000));
    spec.as_shot_neutral = Some([0.5, 1.0, 0.7]);
    let dng = spec.build();
    for name in ["four.dng", "five.dng", "six.dng"] {
        app.open_bytes(name, &dng).unwrap();
    }
    filmstrip::open_held(app, ctx, 0).unwrap();
}

#[test]
fn an_open_where_the_shown_raw_failed_keeps_no_previous_settings() {
    let (mut app, ctx) = three_raws();
    ui(&mut app, &ctx, json!({"set": {"exposure": 0.7}})).unwrap();
    ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    // The shown raw's document is gone, so its open fails while the other selected raw opens.
    let shown_doc = app.raw.as_ref().and_then(|s| s.raw_open.as_ref()).map(|r| r.document).expect("a raw is shown");
    let index = super::open::document_index(&app, shown_doc).expect("its document is open");
    app.session.close(index);
    let reply = ui(&mut app, &ctx, json!({"commit": true}));
    assert!(reply.is_ok(), "the other raw opened: {reply:?}");

    reopen(&mut app, &ctx);
    let reply = ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    assert_eq!(reply["settingsMenu"]["applyPrevious"], json!(false), "a failed shown raw gives Apply Previous nothing");
}
