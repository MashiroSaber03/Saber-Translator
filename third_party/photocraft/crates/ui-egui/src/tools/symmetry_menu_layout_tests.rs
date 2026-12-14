//! #17378, #17379: the painting symmetry menu as the reference application lays it out: no radio or check marks, Last
//! Used Symmetry after Symmetry Off, and one Selected Path entry in place of a row per path, driven through the options
//! bar.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

const BUTTON: &str = "Set painting symmetry options";

/// A 100 x 80 document with a saved path "Curve" and a Work Path, the Brush picked.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 80})).unwrap();
    app.run("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[20, 0], [20, 80]]}]}})).unwrap();
    app.run("path.set", json!({"name": "Curve", "path": {"subpaths": [{"knots": [[60, 0], [70, 80]]}]}})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    app
}

/// The options bar over `app`, with the symmetry menu open.
fn open_menu(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1800.0, 600.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h.get_by_label(BUTTON).click();
    h.run_steps(4);
    h
}

fn disabled(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> bool {
    h.get_by_label(label).accesskit_node().is_disabled()
}

fn source(app: &PhotocraftApp) -> Option<String> {
    app.session.active()?.symmetry.as_ref()?.path_source().map(str::to_owned)
}

#[test]
fn no_entry_carries_a_mark_and_paths_have_one_selected_path_entry() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    let h = open_menu(app);
    assert_eq!(h.query_all_by_role(Role::MenuItemRadio).count(), 0, "no radio marks, also not on the active type");
    assert_eq!(h.query_all_by_role(Role::MenuItemCheckBox).count(), 0, "no check marks");
    assert!(h.query_by_label("Vertical").is_some(), "the type rows stay");
    assert!(h.query_by_label("Curve").is_none() && h.query_by_label("Work Path").is_none(), "no row per path");
    let names: Vec<String> = h.query_all_by_role(Role::MenuItem).filter_map(|n| n.accesskit_node().label()).collect();
    let at = |name: &str| names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} in {names:?}"));
    assert!(at("Diagonal") < at("Selected Path") && at("Selected Path") < at("Transform Symmetry"), "{names:?}");
    assert!(disabled(&h, "Selected Path"), "no path targeted in the Paths panel");
}

#[test]
fn selected_path_makes_the_targeted_path_the_symmetry() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    app.ui.selected_path = Some("Curve".into());
    let mut h = open_menu(app);
    assert!(!disabled(&h, "Selected Path"), "a symmetry is on and a path is targeted");
    h.get_by_label("Selected Path").click();
    h.run_steps(4);
    assert_eq!(source(h.state()).as_deref(), Some("Curve"), "the targeted path is the symmetry now");
}

#[test]
fn with_no_symmetry_on_off_and_selected_path_are_grey() {
    let mut app = app();
    app.ui.selected_path = Some("Curve".into());
    let h = open_menu(app);
    assert!(disabled(&h, "Symmetry Off"), "nothing to turn off");
    assert!(disabled(&h, "Selected Path"), "Selected Path needs an active symmetry");
    assert!(disabled(&h, "Last Used Symmetry"), "a fresh document has nothing to bring back");
}

#[test]
fn last_used_follows_off_and_brings_the_symmetry_back_from_the_menu() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "horizontal", "center": [30, 50], "rotation": 10})).unwrap();
    let before = app.session.active().unwrap().symmetry.clone();
    app.run("paint.symmetryDisable", json!({})).unwrap();
    let mut h = open_menu(app);
    let names: Vec<String> = h.query_all_by_role(Role::MenuItem).filter_map(|n| n.accesskit_node().label()).collect();
    let at = |name: &str| names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} in {names:?}"));
    assert!(at("Symmetry Off") < at("Last Used Symmetry") && at("Last Used Symmetry") < at("Vertical"), "{names:?}");
    assert!(!disabled(&h, "Last Used Symmetry"), "enabled after Symmetry Off");
    h.get_by_label("Last Used Symmetry").click();
    h.run_steps(4);
    assert_eq!(h.state().session.active().unwrap().symmetry, before, "back where it was");
}

#[test]
fn a_refused_last_used_keeps_an_open_transform_symmetry() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "ui.symmetryTransform", json!({})).unwrap();
    assert!(app.run("paint.symmetryLastUsed", json!({})).is_err(), "a symmetry is on");
    assert!(crate::symmetry_ui::in_box(&app), "the Transform Symmetry box stays open");
}
