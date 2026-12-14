use super::*;
use serde_json::json;

#[test]
fn old_raw_defaults_keep_the_sidecar_read_only_state() {
    let old: photocraft_engine::prefs::RawDefaults = serde_json::from_value(json!({"writeXmpSidecars": false})).unwrap();
    assert!(!old.write_xmp_sidecars);
    assert!(!old.ignore_xmp_sidecars, "a missing field does not turn legacy read-only into Ignore");
}

#[test]
fn sidecar_choice_round_trips_and_keeps_legacy_prefs_set_semantics() {
    let (mut app, _) = raw_app();
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": true})).unwrap();
    assert!(app.session.prefs().raw_defaults.ignore_xmp_sidecars);
    assert!(!app.session.prefs().raw_defaults.write_xmp_sidecars, "ignore disables automatic writes");

    // Returning to Always from Ignore updates both parts of the selector's draft.
    app.run("prefs.set", json!({"values": {"rawDefaults.writeXmpSidecars": true, "rawDefaults.ignoreXmpSidecars": false}})).unwrap();
    assert!(app.session.prefs().raw_defaults.write_xmp_sidecars);
    assert!(!app.session.prefs().raw_defaults.ignore_xmp_sidecars);

    // The intermediate read-only state remains distinguishable from Ignore.
    app.run("prefs.set", json!({"values": {"rawDefaults.writeXmpSidecars": false, "rawDefaults.ignoreXmpSidecars": false}})).unwrap();
    assert!(!app.session.prefs().raw_defaults.write_xmp_sidecars);
    assert!(!app.session.prefs().raw_defaults.ignore_xmp_sidecars);

    // Older clients use only writeXmpSidecars: true means use/write sidecars; false means read-only.
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": true})).unwrap();
    app.run("prefs.set", json!({"path": "rawDefaults.writeXmpSidecars", "value": true})).unwrap();
    assert!(app.session.prefs().raw_defaults.write_xmp_sidecars);
    assert!(!app.session.prefs().raw_defaults.ignore_xmp_sidecars);
    app.run("prefs.set", json!({"path": "rawDefaults.writeXmpSidecars", "value": false})).unwrap();
    assert!(!app.session.prefs().raw_defaults.write_xmp_sidecars);
    assert!(!app.session.prefs().raw_defaults.ignore_xmp_sidecars);

    // A rejected sibling change cannot leave the preference half-normalized.
    app.run("prefs.set", json!({"path": "rawDefaults.writeXmpSidecars", "value": true})).unwrap();
    assert!(app.run("prefs.set", json!({"values": {"rawDefaults.ignoreXmpSidecars": true, "rawDefaults.colorSpace": "unsupported"}}),).is_err());
    assert!(app.session.prefs().raw_defaults.write_xmp_sidecars);
    assert!(!app.session.prefs().raw_defaults.ignore_xmp_sidecars);
}

/// Ignore skips sidecar reads for filmstrip and no-dialog opens, leaves the file untouched, and
/// suppresses both automatic Open and explicit Done writes. Explicit Load Settings stays separate.
#[test]
fn ignore_sidecar_choice_skips_open_routes_but_keeps_explicit_file_import() {
    let mut source_settings = CameraRaw::default();
    source_settings.exposure = 1.0;
    let crop = photocraft_io::camera_raw_xmp::Crop { top: 0.25, left: 0.125, bottom: 0.75, right: 0.625 };
    let sidecar = photocraft_io::camera_raw_xmp::save_with_crop(&source_settings, Some(crop));
    let files = Arc::new(ScriptedFiles::answering([]));
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar_and_files("ignored-choice", Some(&sidecar), Some(files.clone()));
    let before = std::fs::read_to_string(sidecar_path(&raw_path)).unwrap();
    let ctx = app.ctx().clone();

    // File-list admission may have captured a crop before the user changes the choice. Ignore
    // must still take effect when that queued filmstrip entry is shown.
    app.open_file(&raw_path, &dng).unwrap();
    let second_path = dir.join("IMG_0101.cr2").to_string_lossy().into_owned();
    std::fs::write(&second_path, &dng).unwrap();
    std::fs::write(sidecar_path(&second_path), &sidecar).unwrap();
    app.open_file(&second_path, &dng).unwrap();
    assert_eq!(app.raw_shelf.len(), 2);
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": true})).unwrap();
    filmstrip::open_held(&mut app, &ctx, 0).unwrap();
    assert_eq!(shown(&app).exposure, 0.0, "the ignored sidecar does not fill RAW Develop");
    let opened = menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"contrast": 15, "selectAll": true}, "commit": true}})).unwrap().unwrap();
    assert_eq!(opened["opened"].as_array().map(Vec::len), Some(2));
    let sizes: Vec<_> = app.session.documents().iter().map(|st| (st.doc.size.width, st.doc.size.height)).collect();
    assert_eq!(sizes, [(48, 32); 2], "the shown and never-shown raws both ignore cached sidecar crops");
    assert!(written.lock().unwrap().is_empty(), "Ignore suppresses automatic filmstrip writes");
    assert_eq!(std::fs::read_to_string(sidecar_path(&raw_path)).unwrap(), before);
    assert_eq!(std::fs::read_to_string(sidecar_path(&second_path)).unwrap(), sidecar);

    // The no-dialog open uses the same Ignore setting.
    app.run("prefs.set", json!({"path": "rawDefaults.openInCameraRaw", "value": false})).unwrap();
    let third_path = dir.join("IMG_0102.cr2").to_string_lossy().into_owned();
    std::fs::write(&third_path, &dng).unwrap();
    std::fs::write(sidecar_path(&third_path), &sidecar).unwrap();
    app.open_file(&third_path, &dng).unwrap();
    let st = app.session.active().unwrap();
    assert_eq!((st.doc.size.width, st.doc.size.height), (48, 32), "the no-dialog path ignores the crop too");
    assert_eq!(st.saved_revision, st.revision);

    // Explicit Done is still a user-requested sidecar write in the legacy modes, but Ignore blocks it
    // before checking whether an adjacent file belongs to PhotoCraft.
    app.run("prefs.set", json!({"path": "rawDefaults.openInCameraRaw", "value": true})).unwrap();
    let fourth_path = dir.join("IMG_0103.cr2").to_string_lossy().into_owned();
    std::fs::write(&fourth_path, &dng).unwrap();
    open_dialog_at(&mut app, &ctx, &dng, &fourth_path);
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"contrast": 20}}})).unwrap().unwrap();
    let done = done(&mut app, &ctx).unwrap();
    assert_eq!(done["saved"], json!([]));
    assert!(written.lock().unwrap().is_empty(), "Done cannot write in Ignore mode");

    // The explicit Load Settings picker remains available even though automatic sidecar reads are ignored.
    files.queue(Picked::Contents(vec![("Manual.xmp".into(), {
        let mut settings = CameraRaw::default();
        settings.exposure = 0.75;
        photocraft_io::camera_raw_xmp::save(&settings).into_bytes()
    })]));
    let manual_path = dir.join("IMG_0104.cr2").to_string_lossy().into_owned();
    std::fs::write(&manual_path, &dng).unwrap();
    open_dialog_at(&mut app, &ctx, &dng, &manual_path);
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"loadSettings": true}})).unwrap().unwrap();
    frame(&mut app);
    app.poll_file_dialog();
    frame(&mut app);
    assert!(matches!(files.requests().as_slice(), [request] if request.kind == PickKind::Open), "Load Settings asks for one file");
    assert_eq!(shown(&app).exposure, 0.75, "explicit file import remains available");

    let _ = std::fs::remove_dir_all(&dir);
}

/// An edit made with an unshown raw selected keeps the crop of the sidecar it started from: once the raw keeps
/// settings, Open no longer reads its sidecar.
#[test]
fn a_synced_edit_keeps_the_sidecar_crop_of_an_unshown_raw() {
    use photocraft_io::camera_raw_xmp::{Crop, save_with_crop};

    let crop = Crop { top: 0.25, left: 0.125, bottom: 0.75, right: 0.625 };
    let mut settings = CameraRaw::default();
    settings.exposure = 1.0;
    let (mut app, dng, dir, first_path, _written) = raw_with_sidecar("synced-crop", None);
    let ctx = app.ctx().clone();
    let second_path = dir.join("IMG_0101.cr2").to_string_lossy().into_owned();
    std::fs::write(&second_path, &dng).unwrap();
    std::fs::write(sidecar_path(&second_path), save_with_crop(&settings, Some(crop))).unwrap();
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": true})).unwrap();
    app.open_file(&first_path, &dng).unwrap();
    app.open_file(&second_path, &dng).unwrap();
    assert!(app.raw_shelf[1].raw.crop.is_none(), "Ignore omits the queued crop");
    filmstrip::open_held(&mut app, &ctx, 0).unwrap();
    app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": false})).unwrap();

    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"select": [1]}}})).unwrap().unwrap();
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"contrast": 10}}})).unwrap().unwrap();
    for _ in 0..3 {
        crate::canvas::testing::frame(&mut app);
    }
    // The tile took its settings while Ignore was on: the edit starts from the defaults, as the dialog showed them.
    assert_eq!(app.raw_shelf[1].kept.as_ref().map(|(p, _)| p.contrast), Some(10.0), "the raw keeps the edit");
    assert_eq!(app.raw_shelf[1].raw.crop, Some(crop), "and keeps its crop");
    let opened = menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"commit": true}})).unwrap().unwrap();
    assert_eq!(opened["opened"].as_array().map(Vec::len), Some(2), "{opened}");
    let sizes: Vec<_> = app.session.documents().iter().map(|s| (s.doc.size.width, s.doc.size.height)).collect();
    assert_eq!(sizes, [(48, 32), (24, 16)], "Open crops the synced raw");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn enabling_sidecars_after_queueing_applies_and_preserves_the_unshown_crop() {
    use photocraft_io::camera_raw_xmp::{Crop, load, save_with_crop};

    let crop = Crop { top: 0.25, left: 0.125, bottom: 0.75, right: 0.625 };
    let mut settings = CameraRaw::default();
    settings.exposure = 1.0;
    for (tag, save_only) in [("unshown-crop-open", false), ("unshown-crop-done", true)] {
        let (mut app, dng, dir, first_path, written) = raw_with_sidecar(tag, None);
        let ctx = app.ctx().clone();
        let second_path = dir.join("IMG_0101.cr2").to_string_lossy().into_owned();
        let second_sidecar = sidecar_path(&second_path);
        std::fs::write(&second_path, &dng).unwrap();
        std::fs::write(&second_sidecar, save_with_crop(&settings, Some(crop))).unwrap();

        app.run("prefs.set", json!({"path": "rawDefaults.ignoreXmpSidecars", "value": true})).unwrap();
        app.open_file(&first_path, &dng).unwrap();
        app.open_file(&second_path, &dng).unwrap();
        assert_eq!(app.raw_shelf.len(), 2);
        assert!(app.raw_shelf[1].raw.crop.is_none(), "Ignore omits the queued crop");
        filmstrip::open_held(&mut app, &ctx, 0).unwrap();
        app.run("prefs.set", json!({"values": {"rawDefaults.writeXmpSidecars": true, "rawDefaults.ignoreXmpSidecars": false}})).unwrap();

        if save_only {
            let reply = done(&mut app, &ctx).unwrap();
            assert_eq!(reply["saved"], json!(["IMG_0101.xmp"]));
            let writes = written.lock().unwrap();
            let [(path, bytes)] = writes.as_slice() else { panic!("expected one sidecar write") };
            assert_eq!(path, &second_sidecar);
            let mut saved = CameraRaw::default();
            assert_eq!(load(&mut saved, bytes).unwrap().crop, Some(crop));
            assert_eq!(saved.exposure, settings.exposure);
        } else {
            let opened = menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"set": {"selectAll": true}, "commit": true}})).unwrap().unwrap();
            assert_eq!(opened["opened"].as_array().map(Vec::len), Some(2));
            let sizes: Vec<_> = app.session.documents().iter().map(|s| (s.doc.size.width, s.doc.size.height)).collect();
            assert_eq!(sizes, [(48, 32), (24, 16)], "Open All applies the crop to the unshown raw");
            assert!(written.lock().unwrap().is_empty(), "opening unchanged settings does not rewrite the sidecar");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
