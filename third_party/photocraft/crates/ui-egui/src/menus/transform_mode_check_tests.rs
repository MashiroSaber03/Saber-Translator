use serde_json::json;

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};

const MODES: [&str; 6] =
    ["edit.freeTransform", "edit.transform.scale", "edit.transform.rotate", "edit.transform.skew", "edit.transform.distort", "edit.transform.perspective"];

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64, "background": "white"})).unwrap();
    app.sync_views();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    app.run("select.rect", json!({"x": 8, "y": 8, "width": 24, "height": 24})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app
}

fn choose(app: &mut PhotocraftApp, id: &str) {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, id, json!({})).unwrap();
}

fn assert_checked(app: &mut PhotocraftApp, wanted: Option<&str>) {
    let rows = crate::menus::menu_rows(app);
    for id in MODES {
        let row = crate::menus::row(&rows, id).unwrap();
        assert_eq!(row.kind.checked(), Some(wanted == Some(id)), "{id}");
    }
    let ctx = app.ctx().clone();
    let (request, _reply) = ControlRequest::new("ui.menu.list", json!({}));
    let Reply::Done(reply) = crate::control::handle(app, &ctx, &request) else { panic!("expected menu list") };
    assert_eq!(reply["ok"], true);
    for id in MODES {
        let row = reply["result"].as_array().unwrap().iter().find(|row| row["id"] == id).unwrap();
        assert_eq!(row["checked"], wanted == Some(id), "listed {id}");
    }
}

#[test]
fn each_mode_stays_checked_after_commit_and_cancel() {
    for commit in [false, true] {
        let mut app = app();
        assert_checked(&mut app, None);
        for id in MODES {
            choose(&mut app, id);
            assert!(app.ui.transform.is_some());
            assert_checked(&mut app, Some(id));
            if commit {
                crate::transform_tool::commit(&mut app);
            } else {
                crate::transform_tool::cancel(&mut app);
            }
            assert!(app.ui.transform.is_none());
            assert_checked(&mut app, Some(id));
        }
    }
}

#[test]
fn switching_an_open_box_checks_only_the_new_mode() {
    let mut app = app();
    choose(&mut app, MODES[0]);
    let session = app.ui.transform.as_ref().unwrap().id;
    for id in MODES.into_iter().rev() {
        choose(&mut app, id);
        assert_eq!(app.ui.transform.as_ref().unwrap().id, session);
        assert_checked(&mut app, Some(id));
    }
}

#[test]
fn a_greyed_distort_keeps_its_check_on_a_type_layer() {
    let mut app = app();
    choose(&mut app, "edit.transform.distort");
    crate::transform_tool::cancel(&mut app);
    app.run("type.create", json!({"x": 4, "y": 24, "text": "Sample"})).unwrap();
    assert!(!crate::menus::is_enabled(&app, "edit.transform.distort"));
    assert_checked(&mut app, Some("edit.transform.distort"));
}

#[test]
fn move_controls_check_free_transform_before_any_mode_is_used() {
    let mut app = app();
    app.ui.tool = crate::state::Tool::Move;
    app.ui.tool_options.move_show_transform = true;
    app.ui.view.extras = true;
    assert_checked(&mut app, Some("edit.freeTransform"));
}

#[test]
fn warp_keeps_its_existing_check_rule() {
    let mut app = app();
    choose(&mut app, "edit.transform.warp");
    assert!(super::checked(&app, "edit.transform.warp").unwrap());
    crate::transform_tool::cancel(&mut app);
    assert!(!super::checked(&app, "edit.transform.warp").unwrap());
}

#[test]
fn menu_cache_follows_a_cancelled_mode_and_move_controls() {
    let mut app = app();
    let before = crate::menus::facts::key(&app);
    choose(&mut app, "edit.transform.skew");
    crate::transform_tool::cancel(&mut app);
    assert_ne!(crate::menus::facts::key(&app), before);
    let mut app = self::app();
    app.ui.tool = crate::state::Tool::Move;
    let before = crate::menus::facts::key(&app);
    app.ui.tool_options.move_show_transform = !app.ui.tool_options.move_show_transform;
    assert_ne!(crate::menus::facts::key(&app), before);
}

fn add_painted_document(app: &mut PhotocraftApp, name: &str) {
    app.run("file.new", json!({"name":name,"width":64,"height":64,"background":"white"})).unwrap();
    app.run("layer.new.layer", json!({"name":"Paint"})).unwrap();
    app.run("select.rect", json!({"x":8,"y":8,"width":24,"height":24})).unwrap();
    app.run("edit.fill", json!({"contents":"color","color":"#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
}

fn remembered_count(app: &PhotocraftApp) -> usize {
    app.ctx().data(|data| data.get_temp::<super::TransformModeMemory>(super::transform_modes_id()).map_or(0, |modes| modes.len()))
}

#[test]
fn skew_and_rotate_are_remembered_independently_across_cancel_and_document_switches() {
    let mut app = app();
    let a = app.session.active().unwrap().doc.id;
    let a_before = app.session.active().unwrap().doc.clone();
    let a_history = app.session.active().unwrap().history.past_len();
    choose(&mut app, "edit.transform.skew");
    crate::transform_tool::cancel(&mut app);
    add_painted_document(&mut app, "B");
    let b = app.session.active().unwrap().doc.id;
    let b_before = app.session.active().unwrap().doc.clone();
    let b_history = app.session.active().unwrap().history.past_len();
    assert_checked(&mut app, None);
    choose(&mut app, "edit.transform.rotate");
    crate::transform_tool::cancel(&mut app);
    for (index, id, mode, before, history) in [
        (0, a, "edit.transform.skew", &a_before, a_history),
        (1, b, "edit.transform.rotate", &b_before, b_history),
        (0, a, "edit.transform.skew", &a_before, a_history),
    ] {
        app.session.set_active(index);
        app.sync_views();
        assert_eq!(app.session.active().unwrap().doc.id, id);
        assert_checked(&mut app, Some(mode));
        assert_eq!(*app.session.active().unwrap().doc, **before);
        assert_eq!(app.session.active().unwrap().history.past_len(), history, "mode selection/cancel adds no history");
    }
    assert_eq!(remembered_count(&app), 2);
    app.session.close(0).unwrap();
    app.sync_views();
    assert_eq!(app.session.active().unwrap().doc.id, b);
    assert_checked(&mut app, Some("edit.transform.rotate"));
    assert_eq!(remembered_count(&app), 1, "closed A is removed without erasing B");
}

#[test]
fn a_reopened_document_with_the_same_saved_id_starts_without_the_old_mode() {
    let mut app = app();
    choose(&mut app, "edit.transform.skew");
    crate::transform_tool::cancel(&mut app);
    let id = app.session.active().unwrap().doc.id;
    let source = app.session.tracked(id).unwrap().source();
    let closed = app.session.close(0).unwrap();
    // Reopen before sync_views, as a command can do: the file preserves its DocId, not its lifetime.
    app.session.add_document((*closed.doc).clone(), None);
    assert_eq!(app.session.active().unwrap().doc.id, id);
    assert_ne!(app.session.tracked(id).unwrap().source(), source);
    assert_checked(&mut app, None);
    app.sync_views();
    assert_checked(&mut app, None);
    assert_eq!(remembered_count(&app), 0, "the old lifetime entry is reclaimed");
    choose(&mut app, "edit.transform.rotate");
    crate::transform_tool::cancel(&mut app);
    assert_checked(&mut app, Some("edit.transform.rotate"));
}

#[test]
fn ordinary_edits_keep_document_mode_memory_and_closing_every_document_drops_it() {
    let mut app = app();
    choose(&mut app, "edit.transform.skew");
    crate::transform_tool::cancel(&mut app);
    let id = app.session.active().unwrap().doc.id;
    let source = app.session.tracked(id).unwrap().source();
    app.run("layer.renameLayer", json!({"name":"Renamed paint"})).unwrap();
    assert_eq!(app.session.tracked(id).unwrap().source(), source);
    assert_checked(&mut app, Some("edit.transform.skew"));
    app.session.close(0).unwrap();
    app.sync_views();
    assert_eq!(remembered_count(&app), 0);
    assert_checked(&mut app, None);
    add_painted_document(&mut app, "Fresh");
    assert_checked(&mut app, None);
}
