//! The open-time dialog's Synchronize, Copy and Paste: what they give the other filmstrip raws reaches the raws the app
//! holds (which Open opens them with), and a copy outlives the raw it was made on.

use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use serde_json::{Value, json};

use super::tests::raw_app;
use super::{PhotocraftApp, filmstrip, menu};

/// Three raws in the filmstrip, the first shown.
pub(super) fn three_raws() -> (Box<PhotocraftApp>, egui::Context) {
    let (mut app, dng) = raw_app();
    let ctx = app.ctx().clone();
    for name in ["one.dng", "two.dng", "three.dng"] {
        app.open_bytes(name, &dng).unwrap();
    }
    assert_eq!(app.raw_shelf.len(), 3);
    filmstrip::open_held(&mut app, &ctx, 0).unwrap();
    (app, ctx)
}

/// A RAW Develop control request, then frames so the workspace reports what it did and the app takes it.
pub(super) fn ui(app: &mut PhotocraftApp, ctx: &egui::Context, request: Value) -> Result<Value, String> {
    let reply = menu(app, ctx, "filter.cameraRaw", &json!({ "ui": request })).expect("RAW Develop answers");
    for _ in 0..3 {
        crate::canvas::testing::frame(app);
    }
    reply
}

/// The settings filmstrip raw `index` keeps.
pub(super) fn kept(app: &PhotocraftApp, index: usize) -> Option<CameraRaw> {
    app.raw_shelf.get(index).and_then(|held| held.kept.as_ref()).map(|(settings, _)| settings.clone())
}

/// The settings RAW Develop shows.
pub(super) fn shown(app: &PhotocraftApp) -> CameraRaw {
    super::settings(app).cloned().expect("RAW Develop is open")
}

#[test]
fn sync_gives_the_held_raws_the_ticked_groups() {
    let (mut app, ctx) = three_raws();
    ui(&mut app, &ctx, json!({"set": {"exposure": 1.5, "temperature": 30.0}})).unwrap();
    let reply = ui(&mut app, &ctx, json!({"set": {"select": [2]}})).unwrap();
    assert_eq!(reply["settingsMenu"]["syncSettings"], json!(true), "two raws selected: Sync Settings is enabled: {}", reply["settingsMenu"]);

    ui(&mut app, &ctx, json!({"set": {"syncSettings": ["light"]}})).unwrap();
    let third = kept(&app, 2).expect("the selected raw takes the sync");
    assert_eq!(third.exposure, 1.5, "the synced group reaches the held raw");
    assert_eq!(third.temperature, 0.0, "a group not named stays the raw's own");
    assert_eq!(kept(&app, 1), None, "the raw not selected is left alone");

    ui(&mut app, &ctx, json!({"undo": true})).unwrap();
    assert_eq!(kept(&app, 2).map(|s| s.exposure), Some(0.0), "one undo takes the sync back on the held raw");
    ui(&mut app, &ctx, json!({"redo": true})).unwrap();
    assert_eq!(kept(&app, 2).map(|s| s.exposure), Some(1.5), "redo gives it back");
}

#[test]
fn copy_on_one_raw_pastes_onto_the_next_shown() {
    let (mut app, ctx) = three_raws();
    let reply = ui(&mut app, &ctx, json!({"set": {"exposure": -1.0}})).unwrap();
    assert_eq!(reply["settingsMenu"]["pasteSettings"], json!(false), "Paste is disabled until something is copied");
    ui(&mut app, &ctx, json!({"set": {"copySettings": true}})).unwrap();

    ui(&mut app, &ctx, json!({"set": {"show": 1}})).unwrap();
    assert_eq!(shown(&app).exposure, 0.0);
    ui(&mut app, &ctx, json!({"set": {"pasteSettings": true}})).unwrap();
    assert_eq!(shown(&app).exposure, -1.0, "the copy pastes onto the raw shown next");
}

#[test]
fn a_group_raw_develop_has_no_settings_for_is_refused() {
    let (mut app, ctx) = three_raws();
    ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    let refused = ui(&mut app, &ctx, json!({"set": {"syncSettings": ["masks"]}}));
    assert!(refused.as_ref().is_err_and(|e| e.contains("Masking")), "{refused:?}");
    assert_eq!(kept(&app, 1), None, "and nothing was synced");
}

#[test]
fn the_first_edit_reaching_a_held_raw_keeps_its_sidecar_crop_for_open() {
    let sidecar = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HasCrop="True" crs:CropTop="0.25" crs:CropLeft="0.125" crs:CropBottom="0.75" crs:CropRight="0.625" crs:CropAngle="0"/></rdf:RDF></x:xmpmeta>"#;
    let (mut app, dng, dir, raw_path, _) = super::tests::raw_with_sidecar("synccrop", Some(sidecar));
    let other = dir.join("IMG_0101.cr2").to_string_lossy().into_owned();
    std::fs::write(&other, &dng).unwrap();
    std::fs::write(super::sidecar_path(&other), sidecar).unwrap();
    // Queued while sidecars are ignored, the raws hold no crop; the preference is back on before any edit.
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": true})).unwrap();
    let ctx = app.ctx().clone();
    app.open_file(&raw_path, &dng).unwrap();
    app.open_file(&other, &dng).unwrap();
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": false})).unwrap();
    filmstrip::open_held(&mut app, &ctx, 0).unwrap();

    ui(&mut app, &ctx, json!({"set": {"select": [1]}})).unwrap();
    ui(&mut app, &ctx, json!({"set": {"exposure": 0.5}})).unwrap();
    assert!(kept(&app, 1).is_some(), "the edit reached the held raw");
    let reply = ui(&mut app, &ctx, json!({"commit": true})).unwrap();
    assert_eq!(reply["opened"].as_array().map(Vec::len), Some(2), "{reply}");
    let sizes: Vec<_> = app.session.documents().iter().map(|st| (st.doc.size.width, st.doc.size.height)).collect();
    assert_eq!(sizes, vec![(24, 16); 2], "the held raw opens with its sidecar's crop too");
    let _ = std::fs::remove_dir_all(&dir);
}
