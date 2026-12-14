//! #13778: Paths to Illustrator's first dialog has only the Paths choice; OK opens the save
//! dialog for the `.ai` file, named after the document with its last extension replaced, and
//! Cancel writes nothing. Adding a missing `.ai` and asking before replacing a file are the file
//! service's, from the request's suggested extension.

use super::*;
use craft::host::{PickKind, PickRequest, Picked, ScriptedFiles};
use craft::ui::dialog::DialogId;
use std::path::PathBuf;
use std::sync::Arc;

const COMMAND: &str = "file.export.pathsToIllustrator";

/// A document `name` with the saved path `Rect A`, whose file dialogs stay open until the test answers them.
fn app(name: &str) -> (Box<PhotocraftApp>, Arc<ScriptedFiles>) {
    let files = Arc::new(ScriptedFiles::held());
    let services = crate::Services { files: Some(files.clone()), ..Default::default() };
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), services);
    app.run("file.new", json!({"width": 300, "height": 200, "name": name})).unwrap();
    app.run("path.set", json!({"name": "Rect A", "path": {"subpaths": [{"closed": true, "knots": [[10.0, 10.0], [60.0, 10.0], [60.0, 40.0]]}]}})).unwrap();
    (app, files)
}

/// Opens the dialog as the menu item does and lets it show once.
fn open(app: &mut PhotocraftApp) -> DialogId {
    let ctx = app.ctx().clone();
    let r = crate::dialogs::file_ui::invoke(app, &ctx, COMMAND, &json!({})).unwrap().unwrap();
    let id = serde_json::from_value(r["dialog"].clone()).expect("the menu opened the dialog");
    crate::dialogs::testing::show(app);
    id
}

/// Presses OK on the open dialog `id`.
fn ok(app: &mut PhotocraftApp, id: DialogId) {
    crate::dialogs::testing::confirm(app, id).unwrap();
}

/// The one open Save request.
fn asked(files: &ScriptedFiles) -> PickRequest {
    assert_eq!(files.open(), 1, "one dialog is open");
    let request = files.requests().pop().expect("a request");
    assert_eq!(request.kind, PickKind::Save, "{request:?}");
    request
}

fn answer(app: &mut PhotocraftApp, files: &ScriptedFiles, picked: Picked) {
    files.answer(picked).expect("a dialog is open");
    app.poll_file_dialog();
}

fn chose(path: PathBuf) -> Picked {
    Picked::Paths(vec![path])
}

#[test]
fn the_first_dialog_has_only_the_paths_choice() {
    let (app, _) = app("paths-test");
    let rows = paths_to_file_rows(&app);
    assert_eq!(rows.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(), ["paths"], "no path text field");
}

#[test]
fn ok_asks_for_the_ai_file_named_after_the_document() {
    for (name, want) in [("paths-test", "paths-test.ai"), ("My Doc.v2.psd", "My Doc.v2.ai")] {
        let (mut app, files) = app(name);
        let id = open(&mut app);
        ok(&mut app, id);
        let request = asked(&files);
        assert_eq!(request.file_name.as_deref(), Some(want), "{name}");
        assert_eq!(request.suggested_extension.as_deref(), Some("ai"), "{name}: a bare name gets .ai");
    }
}

#[test]
fn the_chosen_file_gets_the_paths() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, files) = app("paths-test");
    let id = open(&mut app);
    ok(&mut app, id);
    answer(&mut app, &files, chose(dir.path().join("chosen.ai")));
    let text = std::fs::read_to_string(dir.path().join("chosen.ai")).expect("written");
    assert!(text.starts_with("%!PS-Adobe-2.0"));
}

#[test]
fn cancel_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, files) = app("paths-test");
    let id = open(&mut app);
    ok(&mut app, id);
    answer(&mut app, &files, Picked::Cancelled);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    assert_eq!(files.open(), 0, "no dialog left open");
}

/// CodeRabbit on #15067: the save dialog answers on a later frame. A document activated meanwhile does
/// not take the export: the file holds the paths of the document whose OK was pressed.
#[test]
fn the_file_is_the_document_that_asked_even_if_another_is_active_by_then() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, files) = app("first");
    let first = app.session.active().unwrap().doc.id;
    let id = open(&mut app);
    ok(&mut app, id);
    app.run("file.new", json!({"width": 300, "height": 200, "name": "second"})).unwrap();
    app.run("path.set", json!({"name": "Rect A", "path": {"subpaths": [{"closed": true, "knots": [[200.0, 10.0], [260.0, 10.0], [260.0, 40.0]]}]}})).unwrap();
    assert_ne!(app.session.active().unwrap().doc.id, first, "another document is active while the picker is open");
    answer(&mut app, &files, chose(dir.path().join("out.ai")));
    let text = std::fs::read_to_string(dir.path().join("out.ai")).expect("written");
    assert!(text.contains("10.0000 190.0000 m") && !text.contains("200.0000 190.0000 m"), "the first document's paths: {text}");
    assert_eq!(app.session.active().unwrap().doc.id, first, "and it is the active one again");
}

/// CodeRabbit on #15051: through the save dialog too, the row for a saved path called `all` exports that
/// path, not All Paths and not the one called `path:all`.
#[test]
fn a_saved_path_row_called_all_exports_that_path_through_the_save_dialog() {
    let dir = tempfile::tempdir().unwrap();
    let (mut app, files) = app("first");
    app.run("path.set", json!({"name": "all", "path": {"subpaths": [{"closed": true, "knots": [[100.0, 10.0], [160.0, 10.0], [160.0, 40.0]]}]}})).unwrap();
    let id = open(&mut app);
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "paths", json!("path:all")).unwrap();
    crate::dialogs::testing::show(&mut app);
    ok(&mut app, id);
    answer(&mut app, &files, chose(dir.path().join("all.ai")));
    let text = std::fs::read_to_string(dir.path().join("all.ai")).expect("written").replace('\r', "\n");
    assert!(text.contains("100.0000 190.0000 m") && !text.contains("10.0000 190.0000 m\n"), "only the path called all: {text}");
}
