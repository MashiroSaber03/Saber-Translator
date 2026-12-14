//! RAW Develop's Save Images through `file.rawSaveImages`: each raw developed with its own settings and written under
//! the name the parts give it, a taken name never replaced, the size, depth and format options applied, and every
//! option PhotoCraft can't honour refused before anything is written.

use std::path::{Path, PathBuf};

use photocraft_raw::testgen::{DngSpec, mosaic, scene};
use serde_json::{Value, json};

use super::{RAW_SAVE_IMAGES, RawSaveInput, save_raw_images};
use crate::jobs::JobCtx;

const SIZE: (usize, usize) = (48, 32);

/// A small raw file.
fn dng() -> Vec<u8> {
    let (w, h) = SIZE;
    let mut spec = DngSpec::cfa(w, h, mosaic(&scene(w, h), w, [0, 1, 1, 2], 0, 30000));
    spec.as_shot_neutral = Some([0.5, 1.0, 0.7]);
    spec.build()
}

/// Raws `names` written into `dir`.
fn raws(dir: &Path, names: &[&str]) -> Vec<PathBuf> {
    let bytes = dng();
    names
        .iter()
        .map(|name| {
            let path = dir.join(name);
            std::fs::write(&path, &bytes).unwrap();
            path
        })
        .collect()
}

/// Name parts `name_` + a three-digit serial number.
fn numbered() -> Value {
    json!([{"Name": "AsIs"}, {"Text": "_"}, {"Serial": {"digits": 3}}, null])
}

fn save(files: Value, options: Value) -> crate::Result<Value> {
    crate::session().execute(RAW_SAVE_IMAGES, json!({"files": files, "options": options}))
}

/// The mean brightness and the size of the picture in the file at `path`.
fn picture(path: &Path) -> (f32, u32, u32) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let doc = photocraft_io::import(&path.file_name().unwrap().to_string_lossy(), &bytes).unwrap().document;
    let flat = photocraft_compose::flatten(&doc);
    let mean = flat.px.iter().map(|p| p[0] + p[1] + p[2]).sum::<f32>() / flat.px.len().max(1) as f32;
    (mean, doc.size.width, doc.size.height)
}

#[test]
fn each_raw_is_developed_with_its_own_settings_and_named_by_the_parts_with_one_counter() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let [a, b] = raws(dir.path(), &["a.dng", "b.dng"]).try_into().unwrap();
    let before = std::fs::read(&a).unwrap();
    let files = json!([{"path": a, "settings": {"exposure": 0.0}}, {"path": b, "settings": {"exposure": 2.0}}]);
    let options = json!({"destination": "newLocation", "folder": out, "parts": numbered(), "begin": 7, "format": "png"});
    let report = save(files, options).unwrap();
    assert_eq!(report["errors"], json!([]), "{report}");
    let (first, second) = (out.join("a_007.png"), out.join("b_008.png"));
    assert!(first.is_file() && second.is_file(), "one counter across the raws: {report}");
    assert!(report["nextBegin"].as_u64() > Some(8), "the next save starts after the last number used");
    assert!(picture(&second).0 > picture(&first).0, "the raw with more exposure is brighter");
    assert_eq!(std::fs::read(&a).unwrap(), before, "the original is untouched");
}

#[test]
fn a_taken_name_is_never_replaced_and_the_other_raws_are_still_written() {
    let dir = tempfile::tempdir().unwrap();
    let [a, b] = raws(dir.path(), &["a.dng", "b.dng"]).try_into().unwrap();
    let taken = dir.path().join("a.jpg");
    std::fs::write(&taken, b"not ours").unwrap();
    let report = save(json!([{"path": a}, {"path": b}]), json!({"format": "jpeg"})).unwrap();
    assert_eq!(std::fs::read(&taken).unwrap(), b"not ours", "the file that was there is kept");
    assert_eq!(report["errors"].as_array().map(Vec::len), Some(1), "{report}");
    assert_eq!(report["errors"][0]["file"], "a.dng");
    assert!(dir.path().join("b.jpg").is_file(), "Save in Same Location writes beside the original, and the other raw is written");
}

#[test]
fn resize_depth_and_the_extension_case_apply() {
    let dir = tempfile::tempdir().unwrap();
    let [a] = raws(dir.path(), &["a.dng"]).try_into().unwrap();
    let options = json!({"format": "png", "extension": "upper", "resize": true, "fit": "longSide", "side": 20, "depth": "bits16"});
    let report = save(json!([{"path": a}]), options).unwrap();
    let written = dir.path().join("a.PNG");
    assert!(report["files"][0].as_str().is_some_and(|file| file.ends_with("a.PNG")), "the extension takes the upper case: {report}");
    let (_, w, h) = picture(&written);
    assert!(w.max(h) == 20 && w > h, "the long side is fitted and the proportions kept: {w}x{h}");
    let bytes = std::fs::read(&written).unwrap();
    let doc = photocraft_io::import("a.png", &bytes).unwrap().document;
    assert_eq!(doc.depth, photocraft_color::SampleType::U16, "16 bits per channel");
}

#[test]
fn limit_file_size_writes_the_smallest_jpeg_and_says_the_limit_was_not_met() {
    let dir = tempfile::tempdir().unwrap();
    let [a] = raws(dir.path(), &["a.dng"]).try_into().unwrap();
    let report = save(json!([{"path": a}]), json!({"format": "jpeg", "quality": 12, "limitSize": true, "limitKb": 1})).unwrap();
    assert!(dir.path().join("a.jpg").is_file(), "{report}");
    assert_eq!(report["warnings"].as_array().map(Vec::len), Some(1), "the unmet limit is reported: {report}");
}

#[test]
fn what_photocraft_cant_honour_is_refused_before_anything_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let [a] = raws(dir.path(), &["a.dng"]).try_into().unwrap();
    let file = json!([{"path": a}]);
    for (files, options, why) in [
        (file.clone(), json!({"format": "dng"}), "a format without a writer"),
        (file.clone(), json!({"metadata": "copyrightOnly"}), "a metadata choice"),
        (file.clone(), json!({"removeLocation": true}), "Remove Location Info"),
        (file.clone(), json!({"qualty": 3}), "an unknown option"),
        (file.clone(), json!({"destination": "newLocation"}), "a new location without a folder"),
        (json!([{"path": a, "demosaic": "fast"}]), json!({}), "an unknown demosaic"),
        (json!([]), json!({}), "no raws"),
    ] {
        assert!(save(files, options).is_err(), "{why} is refused");
    }
    let written: Vec<_> = std::fs::read_dir(dir.path()).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name()).collect();
    assert_eq!(written.len(), 1, "nothing but the raw: {written:?}");
}

#[test]
fn stop_saving_ends_before_the_next_raw_and_still_reports() {
    let dir = tempfile::tempdir().unwrap();
    let paths = raws(dir.path(), &["a.dng", "b.dng"]);
    let inputs: Vec<RawSaveInput> = paths
        .iter()
        .map(|path| {
            RawSaveInput::new(super::file_name_of(&path.to_string_lossy()), Some(path.to_string_lossy().into_owned()), Default::default(), Default::default())
        })
        .collect();
    let ctx = JobCtx::new();
    ctx.cancel();
    let report = save_raw_images(crate::session().prefs(), &inputs, &Default::default(), &ctx);
    assert_eq!(report["stopped"], true);
    assert_eq!(report["files"], json!([]), "nothing is written after the stop");
}

#[test]
fn stop_saving_a_running_save_still_delivers_what_it_finished() {
    let dir = tempfile::tempdir().unwrap();
    let paths = raws(dir.path(), &["a.dng"]);
    let inputs: Vec<RawSaveInput> =
        paths.iter().map(|path| RawSaveInput::new("a.dng", Some(path.to_string_lossy().into_owned()), Default::default(), Default::default())).collect();
    let mut s = crate::session();
    let prefs = s.prefs().clone();
    // The worker waits for the cancel, so the stop lands while it runs.
    let work = move |ctx: &JobCtx| {
        let started = std::time::Instant::now();
        while !ctx.cancelled() && started.elapsed() < std::time::Duration::from_secs(20) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(save_raw_images(&prefs, &inputs, &Default::default(), ctx))
    };
    let started = s.start_job(RAW_SAVE_IMAGES, json!({}), "Save Images", false, work, |_, report| Ok(report)).unwrap();
    let crate::jobs::Started::Job(id) = started else { panic!("a session with workers runs it as a job") };
    assert!(s.cancel_job(id), "Stop Saving is accepted while the worker runs");
    let started = std::time::Instant::now();
    let outcome = loop {
        if let Some(event) = s.poll_jobs().into_iter().find(|event| event.id == id) {
            break event.outcome;
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(30), "the stopped save never ended");
        std::thread::sleep(std::time::Duration::from_millis(2));
    };
    let crate::jobs::JobOutcome::Done(report) = outcome else { panic!("the stopped save ends with its report, not as a bare cancel: {outcome:?}") };
    assert_eq!(report["stopped"], true, "{report}");
    assert_eq!(report["cancelled"], true, "the report says the save was stopped: {report}");
}

#[cfg(unix)]
#[test]
fn same_location_reads_the_folder_by_the_hosts_path_rules() {
    assert_eq!(super::folder_of("/photos/weird\name.dng"), ("/photos".to_owned(), "photos".to_owned()), "a backslash is part of a Unix file name");
    assert_eq!(super::folder_of("/a.dng").0, "/", "a file at the root saves at the root");
}

#[cfg(unix)]
#[test]
fn same_location_writes_into_a_folder_whose_name_ends_in_a_backslash() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("set\\");
    std::fs::create_dir(&folder).unwrap();
    let [a] = raws(&folder, &["a.dng"]).try_into().unwrap();
    let report = save(json!([{"path": a}]), json!({"format": "png"})).unwrap();
    assert!(folder.join("a.png").is_file(), "the file is beside its original: {report}");
}
