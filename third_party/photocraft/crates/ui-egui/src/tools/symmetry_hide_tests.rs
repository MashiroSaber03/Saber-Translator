//! #17380: Hide Symmetry hides the axis on the canvas while strokes keep being mirrored, and reads Show Symmetry until
//! it shows it again.

use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::shown_guides;
use crate::PhotocraftApp;
use crate::state::Tool;

const BUTTON: &str = "Set painting symmetry options";

/// A white 100 x 80 document with a pixel layer, the Brush picked.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 100, "height": 80, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    app
}

/// Opens the symmetry menu in the options bar over `app`, picks `entry` when given, and gives the app back with
/// whether `probe` was disabled before the pick.
fn menu(app: Box<PhotocraftApp>, probe: &str, entry: Option<&str>) -> (Box<PhotocraftApp>, bool) {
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
    let disabled = h.get_by_label(probe).accesskit_node().is_disabled();
    match entry {
        Some(entry) => h.get_by_label(entry).click(),
        // The menu stays open in the context's memory; the next call's press would close it.
        None => h.key_press(egui::Key::Escape),
    }
    h.run_steps(4);
    (h.into_state(), disabled)
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn hide_is_grey_with_no_symmetry_and_toggles_the_axis_with_its_label() {
    let (mut app, grey) = menu(app(), "Hide Symmetry", None);
    assert!(grey, "nothing to hide while no symmetry is on");

    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    assert!(shown_guides(&app).is_some(), "the axis shows");
    let past = history(&app);
    let (app, grey) = menu(app, "Hide Symmetry", Some("Hide Symmetry"));
    assert!(!grey, "enabled with a symmetry on");
    assert!(shown_guides(&app).is_none(), "Hide Symmetry hides the axis");
    assert!(app.session.active().unwrap().symmetry.is_some(), "the symmetry stays on");

    let (app, grey) = menu(app, "Show Symmetry", Some("Show Symmetry"));
    assert!(!grey, "the entry reads Show Symmetry while hidden");
    assert!(shown_guides(&app).is_some(), "Show Symmetry brings the axis back");
    assert_eq!(history(&app), past, "Hide and Show add no history state");
}

#[test]
fn a_stroke_while_hidden_is_still_mirrored() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical", "center": [50, 40]})).unwrap();
    app.run("paint.symmetryHide", json!({"hidden": true})).unwrap();
    assert!(shown_guides(&app).is_none());
    let params = json!({"points": [[20, 40], [22, 40]], "size": 5, "hardness": 1.0, "color": "#000000", "opacity": 1.0, "smoothing": 0.0});
    app.run("paint.stroke", params).unwrap();
    let st = app.session.active().unwrap();
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    assert!(surface.rgba(21, 40)[3] > 0.5, "the stroke itself");
    assert!(surface.rgba(79, 40)[3] > 0.5, "its mirror across the hidden axis");
}

#[test]
fn last_used_shows_the_hidden_axis_again() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    app.run("paint.symmetryHide", json!({})).unwrap();
    assert!(shown_guides(&app).is_none());
    app.run("paint.symmetryDisable", json!({})).unwrap();
    app.run("paint.symmetryLastUsed", json!({})).unwrap();
    assert!(shown_guides(&app).is_some(), "Last Used Symmetry resets Hide");
}

#[test]
fn each_document_keeps_its_own_hide() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    app.run("paint.symmetryHide", json!({"hidden": true})).unwrap();
    app.run("file.new", json!({"width": 60, "height": 60})).unwrap();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    assert!(shown_guides(&app).is_some(), "the second document shows its axis");
}

#[test]
fn hide_leaves_a_floating_selection_floating() {
    let mut app = app();
    app.run("paint.setSymmetry", json!({"mode": "vertical"})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 20})).unwrap();
    app.run("select.float", json!({"dx": 5, "dy": 0})).unwrap();
    assert!(app.session.active().unwrap().floating.is_some(), "a floating piece");
    let past = history(&app);
    app.run("paint.symmetryHide", json!({"hidden": true})).unwrap();
    assert!(app.session.active().unwrap().floating.is_some(), "the piece still floats");
    assert_eq!(history(&app), past, "no Move state");
}
