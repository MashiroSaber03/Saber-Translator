//! #13945: Layer Comps to Files with Selected Layer Comps Only on exports the comp selected in the Layer Comps panel, not
//! the one applied last.
use crate::PhotocraftApp;
use craft::ui::dialog::DialogId;
use serde_json::json;
use std::path::Path;

const COMMAND: &str = "file.export.layerCompsToFiles";

/// A document with comps A, B and C (ids returned) and B applied last.
fn app() -> (Box<PhotocraftApp>, egui::Context, Vec<u32>) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    let mut ids = Vec::new();
    for name in ["Comp A", "Comp B", "Comp C"] {
        let r = app.run("layerComp.new", json!({"name": name})).unwrap();
        ids.push(r["comp"].as_u64().unwrap() as u32);
    }
    app.run("layerComp.apply", json!({"comp": ids[1]})).unwrap();
    app.sync_views();
    let ctx = app.ctx().clone();
    (app, ctx, ids)
}

fn open(app: &mut PhotocraftApp, ctx: &egui::Context, dir: &Path, selected_only: bool) -> DialogId {
    let reply = crate::menus::invoke(app, ctx, COMMAND, json!({})).unwrap();
    let want = reply["dialog"].as_str().unwrap().to_owned();
    let dialog = app.framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).unwrap();
    for (key, value) in [("dir", json!(dir)), ("prefix", json!("out")), ("selectedOnly", json!(selected_only)), ("format", json!("bmp"))] {
        app.framework.dialogs.set_json_field(ctx, dialog, key, value).unwrap_or_else(|e| panic!("{key}: {e}"));
    }
    dialog
}

fn written(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    names
}

#[test]
fn the_selected_comp_is_exported_not_the_applied_one() {
    let (mut app, ctx, ids) = app();
    crate::comps_ui::select(&mut app, Some(ids[2]));
    let dir = tempfile::tempdir().unwrap();
    let dialog = open(&mut app, &ctx, dir.path(), true);
    crate::dialogs::confirm(&mut app, &ctx, dialog).unwrap();
    let names = written(dir.path());
    assert_eq!(names.len(), 1, "{names:?}");
    assert!(names[0].contains("Comp C"), "{names:?}");
}

#[test]
fn without_selected_only_every_comp_is_exported() {
    let (mut app, ctx, ids) = app();
    crate::comps_ui::select(&mut app, Some(ids[2]));
    let dir = tempfile::tempdir().unwrap();
    let dialog = open(&mut app, &ctx, dir.path(), false);
    crate::dialogs::confirm(&mut app, &ctx, dialog).unwrap();
    assert_eq!(written(dir.path()).len(), 3);
}

#[test]
fn with_no_comp_to_target_the_run_is_refused_and_writes_nothing() {
    let (mut app, ctx, _) = app();
    crate::comps_ui::select(&mut app, None);
    app.session
        .edit("forget", |doc, _| {
            doc.last_applied_comp = None;
            Ok(())
        })
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let dialog = open(&mut app, &ctx, dir.path(), true);
    let _ = crate::dialogs::confirm(&mut app, &ctx, dialog);
    assert!(written(dir.path()).is_empty(), "nothing is written, not even every comp");
    assert!(app.ui.status_error, "the run reports an error: {}", app.ui.status);
}

/// Comp ids are numbered per document: a comp selected on one document is not the selection on another that has a
/// comp with the same id, so Selected Layer Comps Only exports that other document's applied comp.
#[test]
fn a_selection_made_on_another_document_does_not_apply() {
    let (mut app, ctx, ids) = app();
    crate::comps_ui::select(&mut app, Some(ids[2]));
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    let mut other = Vec::new();
    for name in ["Other A", "Other B", "Other C"] {
        other.push(app.run("layerComp.new", json!({"name": name})).unwrap()["comp"].as_u64().unwrap() as u32);
    }
    assert!(other.contains(&ids[2]), "the second document has a comp with the selected id: {other:?} vs {ids:?}");
    app.run("layerComp.apply", json!({"comp": other[0]})).unwrap();
    app.sync_views();
    assert_eq!(crate::comps_ui::target(&app), Some(other[0]), "the applied comp, not the other document's selection");
    let dir = tempfile::tempdir().unwrap();
    let dialog = open(&mut app, &ctx, dir.path(), true);
    crate::dialogs::confirm(&mut app, &ctx, dialog).unwrap();
    let names = written(dir.path());
    assert!(names.len() == 1 && names[0].contains("Other A"), "{names:?}");
}
