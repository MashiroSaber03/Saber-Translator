//! #17383: a Paths row's menu ends with Make Symmetry Path and Disable Symmetry Path after a
//! separator; Make is greyed on the row that is already the active symmetry, Disable while no
//! symmetry is on, and both run their engine command on that row's path.

use craft::draw::ui::paths::PathsEvent;
use craft::ui::menu::MenuRow;

use super::paths_panel::{DISABLE_SYMMETRY_PATH, MAKE_SYMMETRY_PATH, apply, symmetry_entries};
use super::*;
use crate::direct_select::PathRef;

/// A document with two saved paths, "Path 1" and "Path 2".
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    for name in ["Path 1", "Path 2"] {
        app.session.execute("path.set", json!({"name": name, "path": {"subpaths": [{"knots": [[20, 20], [120, 160]]}]}})).unwrap();
    }
    app.sync_views();
    app
}

/// The row menu's app entries for `key`: each entry's command and whether it is enabled; a
/// separator is `("-", false)`.
fn entries(app: &PhotocraftApp, key: &PathRef) -> Vec<(String, bool)> {
    symmetry_entries(app, key)
        .into_iter()
        .map(|row| match row {
            MenuRow::Entry(entry) if entry.is_separator() => ("-".to_owned(), false),
            MenuRow::Entry(entry) => (entry.value().cloned().unwrap_or_default(), entry.is_enabled()),
            other => panic!("only plain entries: {other:?}"),
        })
        .collect()
}

fn source(app: &PhotocraftApp) -> Option<String> {
    app.session.active()?.symmetry.as_ref()?.path_source().map(str::to_owned)
}

#[test]
fn the_entries_follow_a_separator_and_grey_as_the_symmetry_stands() {
    let mut app = app();
    let make = |on: bool| (MAKE_SYMMETRY_PATH.to_owned(), on);
    let disable = |on: bool| (DISABLE_SYMMETRY_PATH.to_owned(), on);
    let separator = ("-".to_owned(), false);
    assert_eq!(entries(&app, &PathRef::Saved(0)), [separator.clone(), make(true), disable(false)], "no symmetry: Disable is grey");

    app.run(MAKE_SYMMETRY_PATH, json!({"name": "Path 1"})).unwrap();
    assert_eq!(entries(&app, &PathRef::Saved(0)), [separator.clone(), make(false), disable(true)], "the active symmetry path greys Make");
    assert_eq!(entries(&app, &PathRef::Saved(1)), [separator.clone(), make(true), disable(true)], "a plain path offers both");

    // An inactive symmetry path offers both too.
    app.run(MAKE_SYMMETRY_PATH, json!({"name": "Path 2"})).unwrap();
    assert_eq!(entries(&app, &PathRef::Saved(0)), [separator, make(true), disable(true)]);
}

#[test]
fn the_entries_run_their_commands_on_the_rows_path() {
    let mut app = app();
    apply(&mut app, PathsEvent::menu(PathRef::Saved(1), MAKE_SYMMETRY_PATH));
    assert_eq!(source(&app).as_deref(), Some("Path 2"), "Make Symmetry Path takes the row the menu was opened on");
    let doc = &app.session.active().unwrap().doc;
    assert!(doc.paths[1].symmetry.as_ref().is_some_and(|sym| sym.active) && doc.paths[1].name == "Path 2", "the path keeps its name and is the active one");

    apply(&mut app, PathsEvent::menu(PathRef::Saved(0), DISABLE_SYMMETRY_PATH));
    assert!(app.session.active().unwrap().symmetry.is_none(), "Disable Symmetry Path turns symmetry off");
    assert_eq!(app.session.active().unwrap().history.undo_label(), Some("Symmetry Path"));
}

/// A layer's path is the symmetry only on the layer it was taken from: with another layer's vector
/// mask active, that row offers Make Symmetry Path.
#[test]
fn a_layer_row_is_the_symmetry_only_for_the_layer_it_was_taken_from() {
    let mut app = app();
    let mask = json!({"subpaths": [{"knots": [[30, 0], [30, 80]]}]});
    let layer = |app: &mut PhotocraftApp, name: &str| {
        app.session.execute("layer.new.layer", json!({"name": name})).unwrap();
        app.session.execute("layer.vectorMask.add", json!({"path": mask.clone()})).unwrap();
        app.session.active().unwrap().active_layer.unwrap()
    };
    let a = layer(&mut app, "A");
    app.run(MAKE_SYMMETRY_PATH, json!({"name": "layer"})).unwrap();
    let b = layer(&mut app, "B");
    let make = |app: &PhotocraftApp, id: photocraft_doc::LayerId| entries(app, &PathRef::Layer(id.0))[1].1;
    assert!(make(&app, b), "layer B's path is not the symmetry");
    app.session.execute("layer.select", json!({"layer": a.0, "mode": "replace"})).unwrap();
    assert!(!make(&app, a), "layer A's path is");
}
