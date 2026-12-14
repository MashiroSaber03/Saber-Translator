//! RAW Develop's Save Images in the app: the selected raws are written with the settings each has in the dialog, the
//! dialog stays open, a file that can't be written is reported while the others are written, and an automation request
//! with no policy to judge it writes nothing.

use std::path::Path;

use serde_json::{Value, json};

use super::{PhotocraftApp, describe, filmstrip, menu};

/// An app that opens raws into the open-time dialog's filmstrip, and a small raw file.
fn raw_app() -> (Box<PhotocraftApp>, Vec<u8>) {
    use photocraft_raw::testgen::{DngSpec, mosaic, scene};
    let services = crate::Services {
        import: Some(Box::new(|name: &str, b: &[u8], opts: &photocraft_io::ImportOptions| {
            photocraft_io::import_with_options(name, b, opts).map(|r| (r.document, r.warnings)).map_err(|e| e.to_string())
        })),
        ..Default::default()
    };
    let (w, h) = (48, 32);
    let mut spec = DngSpec::cfa(w, h, mosaic(&scene(w, h), w, [0, 1, 1, 2], 0, 30000));
    spec.as_shot_neutral = Some([0.5, 1.0, 0.7]);
    (PhotocraftApp::new(photocraft_engine::Session::new(), services), spec.build())
}

/// Three raws in the filmstrip, the first shown.
fn three_raws() -> (Box<PhotocraftApp>, egui::Context) {
    let (mut app, dng) = raw_app();
    let ctx = app.ctx().clone();
    for name in ["one.dng", "two.dng", "three.dng"] {
        app.open_bytes(name, &dng).unwrap();
    }
    filmstrip::open_held(&mut app, &ctx, 0).unwrap();
    (app, ctx)
}

/// A RAW Develop control request, then frames so the workspace reports what it did and the app takes it.
fn ui(app: &mut PhotocraftApp, ctx: &egui::Context, request: Value) -> Result<Value, String> {
    let reply = menu(app, ctx, "filter.cameraRaw", &json!({ "ui": request })).expect("RAW Develop answers");
    for _ in 0..3 {
        crate::canvas::testing::frame(app);
    }
    reply
}

/// Opens the Save Options window and sets `options` in it.
fn save_options(app: &mut PhotocraftApp, ctx: &egui::Context, options: Value) {
    ui(app, ctx, json!({"set": {"saveImages": true}})).expect("Save Images opens its window");
    ui(app, ctx, json!({"set": {"saveOptions": options}})).expect("the window takes the options");
}

/// The mean brightness of the picture in the file at `path`.
fn brightness(path: &Path) -> f32 {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let doc = photocraft_io::import("saved.png", &bytes).unwrap().document;
    let flat = photocraft_compose::flatten(&doc);
    flat.px.iter().map(|p| p[0] + p[1] + p[2]).sum::<f32>() / flat.px.len().max(1) as f32
}

/// Options that write PNGs named `name_` + a three-digit serial from 7 into `folder`.
fn into(folder: &Path) -> Value {
    json!({"destination": "newLocation", "folder": folder, "format": "png", "begin": 7,
        "parts": [{"Name": "AsIs"}, {"Text": "_"}, {"Serial": {"digits": 3}}, null]})
}

#[test]
fn save_writes_the_selected_raws_with_their_own_settings_and_the_dialog_stays_open() {
    let (mut app, ctx) = three_raws();
    let dir = tempfile::tempdir().unwrap();
    ui(&mut app, &ctx, json!({"set": {"exposure": 2.0}})).unwrap();
    ui(&mut app, &ctx, json!({"set": {"select": [2]}})).unwrap();
    save_options(&mut app, &ctx, into(dir.path()));
    ui(&mut app, &ctx, json!({"set": {"saveImagesSave": true}})).expect("Save saves");

    let (first, third) = (dir.path().join("one_007.png"), dir.path().join("three_008.png"));
    assert!(first.is_file() && third.is_file(), "the selected raws, one counter across them");
    assert!(!dir.path().join("two_008.png").exists() && !dir.path().join("two_007.png").exists(), "the raw not selected is not saved");
    assert!(brightness(&first) > brightness(&third), "each raw is developed with its own settings");
    assert!(app.raw.is_some(), "RAW Develop stays open");
    assert!(app.ui.status.contains('2'), "the end is reported: {}", app.ui.status);
    let save = &describe(&app)["saveImages"];
    assert_eq!(save["progress"], Value::Null, "the save has ended");
    assert_eq!(save["enabled"], true, "a new save can start");
}

#[test]
fn a_file_that_cant_be_written_is_reported_and_the_other_raws_are_still_written() {
    let (mut app, ctx) = three_raws();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("one_007.png"), b"not ours").unwrap();
    ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    save_options(&mut app, &ctx, into(dir.path()));
    ui(&mut app, &ctx, json!({"set": {"saveImagesSave": true}})).expect("Save saves");
    assert_eq!(std::fs::read(dir.path().join("one_007.png")).unwrap(), b"not ours", "a file that is there is never replaced");
    assert!(dir.path().join("two_008.png").is_file(), "the other raw is written");
    assert!(app.ui.status.contains("Could not be saved: 1"), "the failure is in the summary: {}", app.ui.status);
}

#[test]
fn the_dialog_offers_the_formats_photocraft_writes() {
    let (mut app, ctx) = three_raws();
    ui(&mut app, &ctx, json!({"set": {}})).unwrap();
    let formats = describe(&app)["saveImages"]["formats"].clone();
    let listed = |id: &str| formats.as_array().is_some_and(|all| all.contains(&json!(id)));
    assert!(listed("jpeg") && listed("png") && listed("tiff") && listed("psd"), "{formats}");
    assert!(!listed("dng"), "no Digital Negative writer: {formats}");
}

#[test]
fn an_automation_request_with_no_policy_to_judge_it_writes_nothing() {
    let (mut app, ctx) = three_raws();
    let dir = tempfile::tempdir().unwrap();
    save_options(&mut app, &ctx, into(dir.path()));
    app.automation_input = true;
    let _ = ui(&mut app, &ctx, json!({"set": {"saveImagesSave": true}}));
    app.automation_input = false;
    let written: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert!(written.is_empty(), "nothing is written: {written:?}");
    assert!(app.ui.status.contains("refused"), "the refusal is reported: {}", app.ui.status);
    assert_eq!(describe(&app)["saveImages"]["progress"], Value::Null, "the refused save has ended");
}

#[test]
fn a_file_saved_with_a_note_says_so() {
    let (mut app, ctx) = three_raws();
    let dir = tempfile::tempdir().unwrap();
    let options = json!({"destination": "newLocation", "folder": dir.path(), "format": "jpeg", "quality": 12, "limitSize": true, "limitKb": 1});
    save_options(&mut app, &ctx, options);
    ui(&mut app, &ctx, json!({"set": {"saveImagesSave": true}})).expect("Save saves");
    assert!(dir.path().join("one.jpg").is_file(), "the file is written");
    let noted = app.ui.notices.iter().any(|notice| notice.lines.iter().any(|line| line.starts_with("one.jpg")));
    assert!(noted, "the unmet size limit is shown: {:?}", app.ui.notices.iter().map(|n| (&n.title, &n.lines)).collect::<Vec<_>>());
}
