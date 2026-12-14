//! #17433: the Symmetry Fill dialog picks the symmetry type from a list (factory `33: wallpaperP6M symmetry`); the
//! picked type reaches the fill, is remembered after OK, and Cancel fills nothing.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::smart_filter_dialog::tests::{cancel, confirm, newest, open_count, pass, set};

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 20, "height": 30})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("edit.definePattern", json!({"name": "probe", "rect": [0, 0, 40, 30]})).unwrap();
    app.run("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app
}

/// Opens Fill with the probe pattern and Symmetry Fill chosen, and presses OK: the Symmetry Fill dialog opens.
fn open_symmetry(app: &mut PhotocraftApp) {
    let id = super::super::fill_ui::open(app);
    set(app, id, "contents", json!("pattern"));
    let probe = app.session.patterns.items.iter().find(|p| p.name == "probe").map(|p| p.id.clone());
    set(app, id, "pattern", json!(probe));
    set(app, id, "script", json!(true));
    set(app, id, "scriptName", json!("symmetryFill"));
    confirm(app, id);
    pass(app);
}

fn text(app: &PhotocraftApp, key: &str) -> Option<String> {
    app.framework.dialogs.get_by_id::<HostedParamDialog>(newest(app))?.fields().text(key).map(str::to_string)
}

fn painted(app: &PhotocraftApp, x: i32, y: i32) -> bool {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)[3] > 0.0
}

fn past(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn the_symmetry_type_is_a_list_that_opens_on_p6m() {
    let mut app = app();
    open_symmetry(&mut app);
    assert_eq!(text(&app, "symmetryType").as_deref(), Some("33"));
    crate::theme::install_fonts(app.ctx());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1400.0, 900.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    h.run_steps(4);
    let list =
        h.query_all_by_role(Role::ComboBox).find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("Symmetry type"))).expect("a Symmetry type list");
    assert!(format!("{:?}", list.accesskit_node()).contains("33: wallpaperP6M symmetry"), "shows the factory type");
}

#[test]
fn the_picked_type_fills_and_is_remembered_and_cancel_fills_nothing() {
    let mut app = app();
    let before = past(&app);
    open_symmetry(&mut app);
    let id = newest(&app);
    cancel(&mut app, id);
    assert_eq!((open_count(&app), past(&app)), (0, before), "Cancel: no history state");
    open_symmetry(&mut app);
    let id = newest(&app);
    set(&mut app, id, "symmetryType", json!("1"));
    pass(&mut app);
    assert_eq!(text(&app, "preset").as_deref(), Some("custom"), "a picked type is a custom value");
    confirm(&mut app, id);
    assert_eq!(past(&app), before + 1);
    // Line reflection: the tile right of the centre line and its mirror image left of it, nothing far away.
    assert!(painted(&app, 315, 210) && painted(&app, 285, 210));
    assert!(!painted(&app, 20, 20));
    open_symmetry(&mut app);
    assert_eq!(text(&app, "symmetryType").as_deref(), Some("1"), "reopens on the confirmed type");
}
