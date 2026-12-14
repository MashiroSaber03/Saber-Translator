//! #13767: File › Export › Data Sets as Files with a data set whose Pixel Replacement image is
//! missing. The form asks, naming the set, whether to export the remaining sets: Yes leaves that
//! set out and goes on (asking again at the next missing image), No stops with the files written
//! so far. A missing image in the last set keeps today's error (not measured). Agents get the same
//! choice without a prompt through the command's `missingImage` and `start` parameters, and the
//! result lists the sets left out (`skipped`) or stopped at (`stopped`).
use crate::PhotocraftApp;
use craft::ui::dialog::{DialogId, StandardPrompt};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const EXPORT: &str = "file.export.dataSetsAsFiles";

/// A fresh scratch folder for one test, holding `ok.png` (a real image) and an `out` folder to come.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pc-13767-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 4, "height": 4})).unwrap();
    let png = photocraft_io::export(&s.active().unwrap().doc, "png", &Default::default()).unwrap().bytes;
    std::fs::write(dir.join("ok.png"), png).unwrap();
    dir
}

/// A document whose raster layer `photo` is bound to a Pixel Replacement variable, with one data
/// set per entry of `images` ("Data Set 1", …): `true` names `ok.png`, `false` a file that is not there.
fn app(dir: &Path, images: &[bool]) -> (Box<PhotocraftApp>, egui::Context) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    app.run("layer.new.layer", json!({"name": "photo"})).unwrap();
    let layer = app.session.active().unwrap().active_layer.unwrap().0;
    app.run("image.variables.define", json!({"defs": [{"name": "photo", "layer": layer, "type": "pixelReplacement"}]})).unwrap();
    let sets: Vec<Value> = images
        .iter()
        .enumerate()
        .map(|(i, ok)| {
            let file = if *ok { dir.join("ok.png") } else { dir.join(format!("missing-{}.png", i + 1)) };
            json!({"name": format!("Data Set {}", i + 1), "values": [{"variable": "photo", "kind": "pixels", "value": file}]})
        })
        .collect();
    app.run("image.variables.dataSets", json!({"dataSets": sets})).unwrap();
    app.sync_views();
    let ctx = app.ctx().clone();
    (app, ctx)
}

/// The files in `dir`, by name, sorted.
fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir).map(|r| r.map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    names.sort();
    names
}

/// Opens the form through the menu and confirms it with `out` as the destination.
fn export_from_form(app: &mut PhotocraftApp, ctx: &egui::Context, out: &Path) {
    let reply = crate::menus::invoke(app, ctx, EXPORT, json!({})).unwrap();
    let want = reply["dialog"].as_str().unwrap().to_owned();
    let dialog = app.framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).unwrap();
    app.framework.dialogs.set_json_field(ctx, dialog, "dir", json!(out)).unwrap();
    crate::dialogs::confirm(app, ctx, dialog).unwrap();
}

/// The open missing-image question and its message.
fn question(app: &PhotocraftApp) -> Option<(DialogId, String)> {
    let id = crate::dialogs::alerts::prompt_tagged::<crate::view_cmds::dialogs::DataSetsMissingImage>(app)?;
    let prompt = app.framework.dialogs.get::<StandardPrompt>()?;
    let host = app.framework.host();
    let buttons: Vec<String> = prompt.shown_buttons(host).into_iter().map(|(_, label)| label).collect();
    Some((id, format!("{} | {} | {}", prompt.shown_title(host), prompt.shown_message(host), buttons.join(" / "))))
}

fn answer(app: &mut PhotocraftApp, ctx: &egui::Context, id: DialogId, yes: bool) {
    if !yes {
        app.framework.dialogs.set_json_field(ctx, id, "choice", json!("cancel")).unwrap();
    }
    crate::dialogs::confirm(app, ctx, id).unwrap();
}

#[test]
fn the_form_asks_yes_no_naming_the_set_and_yes_exports_the_others() {
    let dir = scratch("yes");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, true]);
    export_from_form(&mut app, &ctx, &out);

    let (id, message) = question(&app).expect("a missing image asks");
    assert!(message.contains("Data Set 2"), "{message}");
    assert_eq!(files(&out), ["Data Set 1.psd"], "the sets before it are written before the question");
    assert!(message.ends_with("| Yes / No"), "Yes and No: {message}");

    answer(&mut app, &ctx, id, true);
    assert!(question(&app).is_none());
    assert_eq!(files(&out), ["Data Set 1.psd", "Data Set 3.psd"], "Yes leaves set 2 out and writes set 3");
    assert!(app.ui.status.contains("Data Set 2") && !app.ui.status_error, "the status lists the skipped set: {}", app.ui.status);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn no_stops_with_the_files_written_so_far() {
    let dir = scratch("no");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, true]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    answer(&mut app, &ctx, id, false);
    assert!(question(&app).is_none());
    assert_eq!(files(&out), ["Data Set 1.psd"], "No writes nothing more");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn several_missing_images_in_a_row_ask_once_each_in_every_combination() {
    for (answers, want) in
        [(vec![true, true], vec!["Data Set 1.psd", "Data Set 4.psd"]), (vec![true, false], vec!["Data Set 1.psd"]), (vec![false], vec!["Data Set 1.psd"])]
    {
        let dir = scratch(&format!("row-{answers:?}").replace([' ', ',', '[', ']'], ""));
        let out = dir.join("out");
        let (mut app, ctx) = app(&dir, &[true, false, false, true]);
        export_from_form(&mut app, &ctx, &out);
        let mut asked = Vec::new();
        for yes in &answers {
            let (id, message) = question(&app).expect("asked");
            asked.push(message);
            answer(&mut app, &ctx, id, *yes);
        }
        assert!(question(&app).is_none(), "{answers:?}: no further question");
        assert_eq!(files(&out), want, "{answers:?}");
        assert!(asked[0].contains("Data Set 2"), "{asked:?}");
        if let Some(second) = asked.get(1) {
            assert!(second.contains("Data Set 3"), "{asked:?}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn a_missing_image_in_the_last_set_keeps_todays_error() {
    let dir = scratch("last");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false]);
    export_from_form(&mut app, &ctx, &out);
    assert!(question(&app).is_none(), "not measured: no question for the last set");
    assert_eq!(files(&out), ["Data Set 1.psd"]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_command_reports_skipped_and_stopped_sets_without_a_prompt() {
    let dir = scratch("cmd");
    let (mut app, _) = app(&dir, &[true, false, true]);
    let out = |n: &str| dir.join(n).to_string_lossy().into_owned();

    // Default: today's error, after Data Set 1.
    let e = app.run(EXPORT, json!({"dir": out("error")})).unwrap_err();
    assert!(e.starts_with(photocraft_engine::DATA_SET_FILE_MISSING), "{e}");
    assert_eq!(files(&dir.join("error")), ["Data Set 1.psd"]);

    let r = app.run(EXPORT, json!({"dir": out("skip"), "missingImage": "skip"})).unwrap();
    assert_eq!(r["skipped"], json!(["Data Set 2"]));
    assert_eq!(r["count"], json!(2));
    assert!(r.get("stopped").is_none());
    assert_eq!(files(&dir.join("skip")), ["Data Set 1.psd", "Data Set 3.psd"]);

    let r = app.run(EXPORT, json!({"dir": out("stop"), "missingImage": "stop", "naming": "{index}"})).unwrap();
    assert_eq!(r["stopped"]["name"], json!("Data Set 2"));
    assert_eq!(r["stopped"]["index"], json!(1));
    assert_eq!(r["stopped"]["remaining"], json!(1));
    assert!(r["stopped"]["error"].as_str().unwrap().starts_with(photocraft_engine::DATA_SET_FILE_MISSING));
    assert!(r.get("skipped").is_none(), "nothing was skipped: {r}");
    assert_eq!(files(&dir.join("stop")), ["001.psd"]);

    // `start` resumes after the stop and keeps the numbering of the whole batch.
    let r = app.run(EXPORT, json!({"dir": out("stop"), "missingImage": "stop", "naming": "{index}", "start": 2})).unwrap();
    assert_eq!(r["count"], json!(1));
    assert_eq!(files(&dir.join("stop")), ["001.psd", "003.psd"]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn bad_missing_image_and_start_params_are_errors_not_panics() {
    let dir = scratch("bad");
    let (mut app, _) = app(&dir, &[true, false]);
    let out = dir.join("out").to_string_lossy().into_owned();
    for params in [
        json!({"dir": out, "missingImage": "maybe"}),
        json!({"dir": out, "missingImage": 3}),
        json!({"dir": out, "start": 2}),
        json!({"dir": out, "start": -1}),
        json!({"dir": out, "start": 1.5}),
        json!({"dir": out, "start": "1"}),
        json!({"dir": out, "start": u64::MAX}),
    ] {
        assert!(app.run(EXPORT, params.clone()).is_err(), "{params}");
    }
    assert!(files(&dir.join("out")).is_empty(), "a refused batch writes nothing");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn data_sets_changed_while_asking_end_the_export_instead_of_resuming_at_another_set() {
    let dir = scratch("changed");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, true]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    // Reorder the sets while the question is open: position 2 is now another set.
    let sets = app.run("variables.list", json!({})).unwrap()["dataSets"].as_array().unwrap().clone();
    let reordered: Vec<Value> = [2, 0, 1].iter().map(|i| sets[*i].clone()).collect();
    app.run("image.variables.dataSets", json!({"dataSets": reordered})).unwrap();
    answer(&mut app, &ctx, id, true);
    assert!(question(&app).is_none());
    assert_eq!(files(&out), ["Data Set 1.psd"], "nothing more is written");
    assert!(app.ui.status_error && app.ui.status.contains("changed"), "{}", app.ui.status);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn no_after_an_earlier_yes_lists_every_set_left_out() {
    let dir = scratch("yes-no-status");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, false, true]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    answer(&mut app, &ctx, id, true);
    let (id, _) = question(&app).expect("set 3 asks too");
    answer(&mut app, &ctx, id, false);
    assert_eq!(files(&out), ["Data Set 1.psd"], "No writes nothing more");
    let status = &app.ui.status;
    assert!(status.contains("Data Set 2") && status.contains("Data Set 3") && !app.ui.status_error, "both sets left out are listed: {status}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn another_document_made_active_while_asking_does_not_stop_the_next_yes() {
    let dir = scratch("other-doc");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, false, true]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    // A second document, with no data sets, becomes the active one while the question is open.
    app.run("file.new", json!({"width": 8, "height": 8})).unwrap();
    app.sync_views();
    let other = app.session.active().unwrap().doc.id;
    answer(&mut app, &ctx, id, true);
    assert_eq!(app.session.active().unwrap().doc.id, other, "the other document stays active");
    let (id, message) = question(&app).expect("set 3 asks");
    assert!(message.contains("Data Set 3"), "{message}");
    answer(&mut app, &ctx, id, true);
    assert!(question(&app).is_none());
    assert_eq!(files(&out), ["Data Set 1.psd", "Data Set 4.psd"], "the export goes on with the document it ran on");
    assert!(!app.ui.status_error, "{}", app.ui.status);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_variable_bound_anew_while_asking_ends_the_export() {
    let dir = scratch("rebound");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, true]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    // Bind the variable to another layer while the question is open: the rest would come from it.
    app.run("layer.new.layer", json!({"name": "other"})).unwrap();
    let layer = app.session.active().unwrap().active_layer.unwrap().0;
    app.run("image.variables.define", json!({"defs": [{"name": "photo", "layer": layer, "type": "pixelReplacement"}]})).unwrap();
    answer(&mut app, &ctx, id, true);
    assert!(question(&app).is_none());
    assert_eq!(files(&out), ["Data Set 1.psd"], "nothing more is written");
    assert!(app.ui.status_error && app.ui.status.contains("changed"), "{}", app.ui.status);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_document_edited_while_asking_ends_the_export() {
    let dir = scratch("edited");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, true]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    // Resize the canvas while the question is open: the rest would no longer match the files written.
    app.run("image.canvasSize", json!({"width": 24, "height": 24})).unwrap();
    answer(&mut app, &ctx, id, true);
    assert!(question(&app).is_none());
    assert_eq!(files(&out), ["Data Set 1.psd"], "nothing more is written");
    assert!(app.ui.status_error && app.ui.status.contains("changed"), "{}", app.ui.status);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_missing_last_set_after_a_yes_still_lists_the_set_left_out() {
    let dir = scratch("yes-then-last");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, false]);
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    answer(&mut app, &ctx, id, true);
    assert!(question(&app).is_none(), "the last set keeps today's error, no question");
    assert_eq!(files(&out), ["Data Set 1.psd"]);
    let status = &app.ui.status;
    assert!(app.ui.status_error && status.starts_with(photocraft_engine::DATA_SET_FILE_MISSING), "{status}");
    assert!(status.contains("Data Set 2"), "the set an earlier Yes left out stays listed: {status}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_recorded_step_keeps_the_forms_question_parameters_out() {
    let dir = scratch("journal");
    let out = dir.join("out");
    let (mut app, ctx) = app(&dir, &[true, false, false, true]);
    let from = app.session.journal.len();
    export_from_form(&mut app, &ctx, &out);
    let (id, _) = question(&app).unwrap();
    answer(&mut app, &ctx, id, true);
    let (id, _) = question(&app).unwrap();
    answer(&mut app, &ctx, id, true);
    assert_eq!(files(&out), ["Data Set 1.psd", "Data Set 4.psd"]);

    let steps: Vec<&Value> = app.session.journal[from..].iter().filter(|(id, _)| id == EXPORT).map(|(_, p)| p).collect();
    assert_eq!(steps.len(), 1, "the resumed runs are not recorded as steps: {steps:?}");
    for key in ["missingImage", "start"] {
        assert!(steps[0].get(key).is_none(), "{key} stays out of the recorded step: {:?}", steps[0]);
    }
    let _ = std::fs::remove_dir_all(dir);
}
