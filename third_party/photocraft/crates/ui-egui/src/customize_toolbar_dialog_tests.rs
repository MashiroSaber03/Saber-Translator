//! #14616: Edit › Toolbar… opens the Customize Toolbar dialog: the help text, a Toolbar list and an
//! Extra Tools list of tool groups from the stored layout, Done (the default, Enter), Cancel,
//! Restore Defaults and Clear Tools. Restore Defaults and Clear Tools change only the dialog until
//! Done; Cancel leaves the toolbar as it was. No history state; it opens with no document; its
//! state is the `toolbar` and `extras` fields over the control channel.

use craft::ui::dialog::{DialogId, StackDialog as _};
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::{Value, json};

use super::{CustomizeToolbarDialog, HELP, ToolLists};
use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};

fn app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default())
}

fn open(app: &mut PhotocraftApp) -> DialogId {
    let ctx = app.ctx().clone();
    let reply = crate::menus::invoke(app, &ctx, "edit.toolbar", json!({})).expect("Edit › Toolbar… opens a dialog");
    let want = reply["dialog"].as_str().expect("a dialog id").to_owned();
    app.framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).expect("the dialog is open")
}

fn lists(app: &PhotocraftApp, id: DialogId) -> ToolLists {
    app.framework.dialogs.get_by_id::<CustomizeToolbarDialog>(id).expect("the dialog is open").lists.clone()
}

fn edit(app: &mut PhotocraftApp, id: DialogId, change: impl FnOnce(&mut ToolLists)) {
    change(&mut app.framework.dialogs.get_mut_by_id::<CustomizeToolbarDialog>(id).expect("the dialog is open").lists);
}

fn is_open(app: &PhotocraftApp, id: DialogId) -> bool {
    app.framework.dialogs.get_by_id::<CustomizeToolbarDialog>(id).is_some()
}

fn confirm(app: &mut PhotocraftApp, id: DialogId) -> Result<(), String> {
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(app, &ctx, id)
}

fn cancel(app: &mut PhotocraftApp, id: DialogId) {
    let ctx = app.ctx().clone();
    crate::dialogs::cancel(app, &ctx, id).unwrap();
}

fn set(app: &mut PhotocraftApp, id: DialogId, key: &str, value: Value) -> Result<(), String> {
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, key, value)
}

fn stored(app: &PhotocraftApp) -> photocraft_engine::prefs::ToolbarLayout {
    app.session.prefs().toolbar.layout()
}

fn defaults() -> photocraft_engine::prefs::ToolbarLayout {
    photocraft_engine::prefs::ToolbarCustomization::default().layout()
}

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new(method, params);
    match handle(app, &ctx, &req) {
        Reply::Done(v) => v,
        _ => panic!("{method}: expected an immediate reply"),
    }
}

#[test]
fn edit_toolbar_opens_customize_toolbar_on_the_stored_layout_with_no_document() {
    let mut app = app();
    assert!(app.session.active().is_none(), "no document open");
    let id = open(&mut app);
    assert_eq!(lists(&app, id).toolbar, defaults().toolbar);
    assert_eq!(lists(&app, id).toolbar[0], ["Move", "Artboard"], "groups in toolbar order");
    assert!(lists(&app, id).extras.is_empty(), "Extra Tools is empty by default");
    // A customised layout shows as stored.
    cancel(&mut app, id);
    app.run("edit.toolbar", json!({"extras": [["Zoom"]]})).unwrap();
    let id = open(&mut app);
    assert_eq!(lists(&app, id).extras, [["Zoom"]]);
    assert!(!lists(&app, id).toolbar.iter().flatten().any(|t| t == "Zoom"));
}

#[test]
fn clear_tools_moves_every_group_to_extra_tools_and_done_allows_an_empty_toolbar() {
    let mut app = app();
    let id = open(&mut app);
    let before = lists(&app, id).toolbar;
    edit(&mut app, id, ToolLists::clear_tools);
    assert!(lists(&app, id).toolbar.is_empty());
    assert_eq!(lists(&app, id).extras, before, "every group, in order");
    confirm(&mut app, id).unwrap();
    assert!(!is_open(&app, id));
    let layout = stored(&app);
    assert!(layout.toolbar.is_empty(), "Done with an empty Toolbar list is allowed");
    assert_eq!(layout.extras, before);
}

#[test]
fn restore_defaults_and_cancel_only_change_the_dialog() {
    let mut app = app();
    app.run("edit.toolbar", json!({"extras": [["Zoom"], ["Hand", "RotateView"]]})).unwrap();
    let custom = stored(&app);
    // Restore Defaults, then Cancel: the toolbar stays as it was.
    let id = open(&mut app);
    edit(&mut app, id, ToolLists::restore_defaults);
    assert_eq!((lists(&app, id).toolbar, lists(&app, id).extras), (defaults().toolbar, defaults().extras));
    cancel(&mut app, id);
    assert_eq!(stored(&app), custom);
    // Clear Tools, then Cancel: the same.
    let id = open(&mut app);
    edit(&mut app, id, ToolLists::clear_tools);
    cancel(&mut app, id);
    assert_eq!(stored(&app), custom);
    // Restore Defaults, then Done: the defaults.
    let id = open(&mut app);
    edit(&mut app, id, ToolLists::restore_defaults);
    confirm(&mut app, id).unwrap();
    assert_eq!(stored(&app), defaults());
}

#[test]
fn no_history_state_is_added() {
    let mut app = app();
    app.run("file.new", json!({"width": 40, "height": 30})).unwrap();
    let steps = app.session.active().unwrap().history.past_len();
    let id = open(&mut app);
    edit(&mut app, id, ToolLists::clear_tools);
    confirm(&mut app, id).unwrap();
    assert_eq!(app.session.active().unwrap().history.past_len(), steps);
}

#[test]
fn the_dialog_is_read_and_set_over_the_control_channel() {
    let mut app = app();
    let id = open(&mut app);
    let inspect = call(&mut app, "ui.inspect", json!({}));
    let listed =
        inspect["result"]["dialogs"].as_array().unwrap().iter().find(|d| d["id"].as_str() == Some(id.value().to_string().as_str())).cloned().expect("listed");
    assert_eq!(listed["fields"]["toolbar"][0], json!(["Move", "Artboard"]));
    for (k, v) in [("toolbar", json!([["Brush", "Pencil"], ["Move"]])), ("extras", json!([["Zoom"]]))] {
        let r = call(&mut app, "ui.dialog.set", json!({"dialog": id.value().to_string(), "field": k, "value": v}));
        assert_eq!(r["ok"], true, "{k}: {r}");
    }
    let r = call(&mut app, "ui.dialog.confirm", json!({"dialog": id.value().to_string()}));
    assert_eq!(r["ok"], true, "{r}");
    let layout = stored(&app);
    assert_eq!(layout.toolbar[..2], [vec!["Brush".to_string(), "Pencil".to_string()], vec!["Move".to_string()]]);
    assert!(layout.extras.contains(&vec!["Zoom".to_string()]));
}

/// CodeRabbit on #20129: Restore Defaults on lists that already hold the defaults changes only the pending Show flags;
/// `restored` reads and sets that, and Cancel still drops it.
#[test]
fn the_pending_restore_is_read_and_set_over_the_control_channel() {
    let flag = |app: &PhotocraftApp| app.session.prefs().get("toolbar.showColors");
    let mut app = app();
    app.run("edit.toolbar", json!({"showColors": false})).unwrap();
    let id = open(&mut app);
    let fields = |app: &PhotocraftApp| app.framework.dialogs.get_by_id::<CustomizeToolbarDialog>(id).unwrap().json_fields().unwrap();
    assert_eq!(fields(&app)["restored"], false);
    edit(&mut app, id, ToolLists::restore_defaults);
    assert_eq!(fields(&app)["restored"], true, "Restore Defaults shows, though the lists did not change");
    set(&mut app, id, "restored", json!(false)).unwrap();
    confirm(&mut app, id).unwrap();
    assert_eq!(flag(&app), Some(json!(false)), "taken back over the channel: Done leaves the flag off");
    let id = open(&mut app);
    assert!(set(&mut app, id, "restored", json!("yes")).is_err(), "a non-boolean is refused");
    set(&mut app, id, "restored", json!(true)).unwrap();
    cancel(&mut app, id);
    assert_eq!(flag(&app), Some(json!(false)), "Cancel drops it");
    let id = open(&mut app);
    set(&mut app, id, "restored", json!(true)).unwrap();
    confirm(&mut app, id).unwrap();
    assert_eq!(flag(&app), Some(json!(true)), "set over the channel, Done turns the flag on");
}

/// CodeRabbit on #14811: a malformed list is refused when it is set, not stored as an empty layout at Done.
#[test]
fn a_malformed_list_is_refused_and_the_stored_layout_kept() {
    let mut app = app();
    let before = stored(&app);
    let id = open(&mut app);
    for (key, bad) in [("toolbar", json!("Move")), ("extras", json!({"a": 1})), ("toolbar", json!([["Move"], 3]))] {
        assert!(set(&mut app, id, key, bad.clone()).is_err(), "{key} = {bad} is refused");
    }
    assert_eq!(lists(&app, id).toolbar, before.toolbar, "the refused values left the lists alone");
    // `null` is no groups.
    set(&mut app, id, "extras", Value::Null).unwrap();
    set(&mut app, id, "toolbar", json!([["Move"]])).unwrap();
    confirm(&mut app, id).unwrap();
    assert_eq!(stored(&app).toolbar, vec![vec!["Move".to_string()]]);
}

type H = Harness<'static, Box<PhotocraftApp>>;

fn harness(height: f32) -> (H, DialogId) {
    let mut app = app();
    let id = open(&mut app);
    let h = Harness::builder()
        .with_size(egui::vec2(1100.0, height))
        .with_max_steps(64)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    (h, id)
}

#[test]
fn the_dialog_shows_its_lists_and_buttons_and_its_buttons_work() {
    let (mut h, id) = harness(900.0);
    h.run_steps(4);
    for label in [HELP, "Toolbar", "Extra Tools", "Move", "Rectangular Marquee"] {
        assert!(h.query_all_by_label(label).next().is_some(), "{label} is shown");
    }
    for label in ["Done", "Cancel", "Restore Defaults", "Clear Tools"] {
        assert!(h.query_by_role_and_label(Role::Button, label).is_some(), "the {label} button is shown");
    }
    h.get_by_role_and_label(Role::Button, "Clear Tools").click();
    h.run_steps(4);
    assert!(lists(h.state(), id).toolbar.is_empty(), "Clear Tools empties the Toolbar list");
    assert!(is_open(h.state(), id), "and leaves the dialog open");
    h.get_by_role_and_label(Role::Button, "Restore Defaults").click();
    h.run_steps(4);
    assert_eq!(lists(h.state(), id).toolbar, defaults().toolbar);
    // Done commits the lists.
    h.get_by_role_and_label(Role::Button, "Clear Tools").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::Button, "Done").click();
    h.run_steps(4);
    assert!(!is_open(h.state(), id), "Done closed it");
    assert!(stored(h.state()).toolbar.is_empty(), "and committed it");
}

/// CodeRabbit on #14811: in a window about 600 points high the lists shrink so the buttons stay
/// on screen.
#[test]
fn the_buttons_stay_on_screen_in_a_short_window() {
    let (mut h, _id) = harness(600.0);
    h.run_steps(5);
    for label in ["Done", "Cancel", "Restore Defaults", "Clear Tools"] {
        let bottom = h.get_by_role_and_label(Role::Button, label).rect().bottom();
        assert!(bottom <= 600.0, "{label} ends at {bottom}, inside the 600-point window");
    }
}
