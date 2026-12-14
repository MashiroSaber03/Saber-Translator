//! View > Snap To > None (#19606): listed under All, clears the five targets, greyed when none is checked.

use serde_json::{Value, json};

use crate::PhotocraftApp;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 48, "height": 32})).unwrap();
    app.sync_views();
    app
}

fn targets(app: &PhotocraftApp) -> [bool; 5] {
    let flags = app.ui.view.snap_to;
    [flags.guides, flags.grid, flags.layers, flags.slices, flags.document_bounds]
}

fn menu(app: &mut PhotocraftApp, id: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, params).unwrap()
}

#[test]
fn snap_to_menu_lists_none_right_under_all() {
    let rows: Vec<_> = crate::menu_catalog::CATALOG.iter().filter(|row| row.0 == ["View", "Snap To"]).collect();
    let all = rows.iter().position(|row| row.3 == "view.snapTo.all").expect("Snap To lists All");
    let none = rows.get(all + 1).expect("an item follows All");
    assert_eq!((none.1, none.2, none.3), ("None", None, "view.snapTo.none"));
}

#[test]
fn none_clears_every_target_keeps_the_master_and_adds_no_history() {
    let mut app = app();
    let history_before = app.session.active().unwrap().history.past_len();
    for master_on in [true, false] {
        assert_eq!(menu(&mut app, "view.snapTo.all", json!({})), true);
        if !master_on {
            assert_eq!(menu(&mut app, "view.snap", json!({})), false);
        }
        assert!(crate::menus::is_enabled(&app, "view.snapTo.none"), "None is live while targets are checked");
        menu(&mut app, "view.snapTo.none", json!({}));
        assert_eq!(targets(&app), [false; 5]);
        assert_eq!(app.ui.extras.snap, master_on, "None leaves View > Snap as it was");
        assert!(!crate::menus::is_enabled(&app, "view.snapTo.none"), "None is greyed with nothing to clear");
    }
    assert_eq!(menu(&mut app, "view.snapTo.slices", json!({"on": true})), true);
    assert!(crate::menus::is_enabled(&app, "view.snapTo.none"), "one checked target is enough");
    assert_eq!(app.session.active().unwrap().history.past_len(), history_before);
}
