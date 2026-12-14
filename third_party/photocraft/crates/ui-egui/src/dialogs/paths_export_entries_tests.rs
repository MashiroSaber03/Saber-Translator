//! #13776: the Paths to Illustrator dropdown reads Document Bounds, All Paths and Work Path, with
//! separators below Document Bounds and below All Paths, the saved paths before the Work Path
//! and the active layer's path last. A saved path named `all` or `work` is still that path.

use super::*;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::HostedParamDialog;

const COMMAND: &str = "file.export.pathsToIllustrator";

fn path(x: f64) -> Value {
    json!({"subpaths": [{"closed": true, "knots": [[x, 10.0], [x + 30.0, 10.0], [x + 30.0, 40.0]]}]})
}

/// Saved `Rect A` and `all` (a reserved word as a name), a Work Path and the shape layer
/// `Rectangle 1` active.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
    for (name, x) in [("Rect A", 10.0), ("all", 60.0), ("work", 110.0)] {
        app.run("path.set", json!({"name": name, "path": path(x)})).unwrap();
    }
    app.run("shape.create", json!({"kind": "rectangle", "rect": [200, 120, 60, 50]})).unwrap();
    app
}

fn values(entries: &[(String, String)]) -> Vec<&str> {
    entries.iter().map(|(v, _)| v.as_str()).collect()
}

#[test]
fn entries_labels_and_separators_follow_the_reference_order() {
    let (entries, groups) = paths_export_entries(&app());
    assert_eq!(values(&entries), ["documentBounds", "all", "Rect A", "path:all", "work", "layer"]);
    let labels: Vec<&str> = entries.iter().map(|(_, l)| l.as_str()).collect();
    assert_eq!(labels, ["Document Bounds", "All Paths", "Rect A", "all", "Work Path", "Rectangle 1 Shape Path"]);
    assert_eq!(groups, ["all", "Rect A"], "separators above All Paths and above the first path");
}

#[test]
fn a_document_without_paths_offers_document_bounds_alone_without_separators() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
    let (entries, groups) = paths_export_entries(&app);
    assert_eq!(values(&entries), ["documentBounds"]);
    assert!(groups.is_empty());
}

/// The values stay `all`, `work` and the names; a saved path named `all` goes by `path:all`.
#[test]
fn a_saved_path_named_all_is_exported_as_that_path() {
    let mut app = app();
    let one = app.run(COMMAND, paths_export_params("path:all")).unwrap();
    assert_eq!(one["paths"], 1, "only the saved path named all");
    assert!(one["ai"].as_str().unwrap().contains("60.0000"), "its own points");
    let all = app.run(COMMAND, json!({"paths": "all"})).unwrap();
    assert_eq!(all["paths"], 4, "All Paths: Rect A, all, the Work Path and the shape path");
    assert_eq!(app.run(COMMAND, json!({"paths": "work"})).unwrap()["paths"], 1);
}

/// The form has only the Paths choice, and its dropdown shows the labels, not the raw values, in the
/// reference order.
#[test]
fn the_dropdown_shows_the_labels_in_order() {
    let rows = paths_to_file_rows(&app());
    assert_eq!(rows.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(), ["paths"], "only the Paths choice");
    let Some(ParamKind::Choice { options, .. }) = rows.first().map(|p| &p.kind) else { panic!("a Paths choice") };
    let shown: Vec<&str> = options.iter().map(|(_, l)| l.as_str()).collect();
    assert_eq!(shown, ["Document Bounds", "All Paths", "Rect A", "all", "Work Path", "Rectangle 1 Shape Path"]);
}

/// CodeRabbit on #15051: every entry has its own value. Saved paths called `layer` and `path:all` get
/// `path:` values, and the active layer's path is `layer` whatever a saved path is named, so two rows
/// never send the same value.
#[test]
fn every_entry_has_its_own_value_even_for_awkward_names() {
    let mut app = app();
    for (name, x) in [("layer", 150.0), ("path:all", 180.0), ("Rectangle 1 Shape Path", 210.0)] {
        app.run("path.set", json!({"name": name, "path": path(x)})).unwrap();
    }
    let (entries, _) = paths_export_entries(&app);
    let names = values(&entries);
    let unique: std::collections::HashSet<_> = names.iter().collect();
    assert_eq!(unique.len(), names.len(), "{names:?}");
    assert!(names.contains(&"path:layer") && names.contains(&"path:path:all") && names.contains(&"layer"));
    // The layer row and the saved path of the same display name export different geometry.
    let layer_rows: Vec<_> = entries.iter().filter(|(_, l)| l == "Rectangle 1 Shape Path").collect();
    assert_eq!(layer_rows.len(), 2, "one saved path and the layer, same label: {layer_rows:?}");
    // What the dialog's OK sends for a chosen row.
    let mut ai = |v: &str| app.run(COMMAND, paths_export_params(v)).unwrap()["ai"].as_str().unwrap().to_string();
    assert!(ai("layer").contains("200.0000") && !ai("layer").contains("210.0000"));
    assert!(ai("Rectangle 1 Shape Path").contains("210.0000"));
    assert!(ai("path:all").contains("60.0000 190.0000 m") && !ai("path:all").contains("180.0000 190.0000 m"), "the row for the path called all");
    assert!(ai("path:path:all").contains("180.0000 190.0000 m"), "the row for the path called path:all");
    assert!(ai("path:layer").contains("150.0000 190.0000 m"), "the row for the path called layer");
}

/// CodeRabbit on #15056: the Paths panel's selection key is the raw name, so `layer` and `work` can be a
/// saved path as well as the layer row or the Work Path. The dialog then opens on All Paths instead of
/// guessing; without such a saved path it opens on the selected row.
#[test]
fn a_selection_that_names_a_saved_path_and_a_reserved_row_opens_on_all_paths() {
    let opens_on = |app: &mut PhotocraftApp, selected: &str| {
        app.ui.selected_path = Some(selected.into());
        let ctx = app.ctx().clone();
        let r = crate::dialogs::file_ui::invoke(app, &ctx, COMMAND, &json!({})).unwrap().unwrap();
        let id: DialogId = serde_json::from_value(r["dialog"].clone()).expect("the menu opened the dialog");
        let dialog = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("the hosted form");
        let on = dialog.fields().text("paths").unwrap_or_default().to_string();
        assert!(app.framework.dialogs.cancel_by_id(&ctx, id));
        on
    };
    let mut app = app();
    assert_eq!(opens_on(&mut app, "layer"), "layer", "no saved path called layer: the layer row");
    assert_eq!(opens_on(&mut app, "work"), "work", "the fixture's `work` is the Work Path, no saved path");
    app.run("path.set", json!({"name": "layer", "path": path(150.0)})).unwrap();
    assert_eq!(opens_on(&mut app, "layer"), "all");
    assert_eq!(opens_on(&mut app, "Rect A"), "Rect A", "a plain name is unambiguous");
}
