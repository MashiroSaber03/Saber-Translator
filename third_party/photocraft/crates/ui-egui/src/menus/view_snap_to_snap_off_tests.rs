//! Snap To commands and the master flag share the normal menu and control dispatch.

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};

const TARGETS: [&str; 5] = ["guides", "grid", "layers", "slices", "documentBounds"];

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

fn control(app: &mut PhotocraftApp, method: &str, id: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (request, _rx) = ControlRequest::new(method, json!({"command": id, "params": params}));
    let Reply::Done(answer) = crate::control::handle(app, &ctx, &request) else { panic!("Snap To commands reply immediately") };
    answer
}

fn turn_off(app: &mut PhotocraftApp) {
    if app.ui.extras.snap {
        assert_eq!(menu(app, "view.snap", json!({})), false);
    }
}

#[test]
fn choosing_any_target_while_snap_is_off_activates_only_that_target() {
    let mut app = app();
    let history_before = app.session.active().unwrap().history.past_len();
    let journal_before = app.session.journal.len();

    for (i, target) in TARGETS.into_iter().enumerate() {
        let command = format!("view.snapTo.{target}");
        for was_checked in [true, false] {
            assert_eq!(menu(&mut app, "view.snapTo.all", json!({})), true);
            turn_off(&mut app);
            if !was_checked {
                assert_eq!(menu(&mut app, &command, json!({"on": false})), false);
            }
            assert!(!app.ui.extras.snap);
            assert_eq!(targets(&app)[i], was_checked);
            let answer = control(&mut app, "ui.menu.invoke", &command, json!({}));
            assert_eq!(answer["ok"], true, "{answer}");
            assert_eq!(answer["result"], true);
            assert!(app.ui.extras.snap);
            assert_eq!(targets(&app), std::array::from_fn(|at| at == i), "{target}");
        }
    }

    assert_eq!(app.session.active().unwrap().history.past_len(), history_before);
    assert_eq!(app.session.journal.len(), journal_before);
}

#[test]
fn bulk_and_explicit_commands_preserve_the_expected_master_state() {
    let mut app = app();
    turn_off(&mut app);
    assert_eq!(menu(&mut app, "view.snapTo.none", json!({})), false);
    assert_eq!(targets(&app), [false; 5]);
    assert!(!app.ui.extras.snap);

    let grid = control(&mut app, "engine.execute", "view.snapTo.grid", json!({"on": true}));
    assert_eq!(grid["ok"], true, "{grid}");
    assert_eq!(grid["result"], true);
    assert_eq!(targets(&app), [false, true, false, false, false]);
    assert!(!app.ui.extras.snap);

    let unknown = control(&mut app, "ui.menu.invoke", "view.snapTo.unknown", json!({}));
    assert_eq!(unknown["ok"], false, "{unknown}");
    assert_eq!(targets(&app), [false, true, false, false, false]);
    assert!(!app.ui.extras.snap);

    assert_eq!(menu(&mut app, "view.snapTo.all", json!({})), true);
    assert_eq!(targets(&app), [true; 5]);
    assert!(app.ui.extras.snap);
    assert_eq!(menu(&mut app, "view.snapTo.layers", json!({})), false);
    assert_eq!(targets(&app), [true, true, false, true, true]);
    assert_eq!(menu(&mut app, "view.snapTo.none", json!({})), false);
    assert_eq!(targets(&app), [false; 5]);
    assert!(app.ui.extras.snap);
    assert_eq!(menu(&mut app, "view.snapTo.slices", json!({})), true);
    assert_eq!(menu(&mut app, "view.snapTo.slices", json!({})), false);
    assert_eq!(targets(&app), [false; 5]);
    assert!(app.ui.extras.snap, "unchecking the last target does not turn the master off");
}
