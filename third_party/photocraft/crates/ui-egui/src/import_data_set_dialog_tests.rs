//! #13925: the modal wraps synthetic visibility data; no external fixture files are used.

use std::sync::Arc;

use craft::host::{FileFilter, PickKind, Picked, ScriptedFiles};
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui::{Key, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable};
use serde_json::{Value, json};

use super::COMMAND;
use crate::control::{ControlRequest, Reply};
use crate::{PhotocraftApp, Services};

const TITLE: &str = "Import Data Set";
const CSV: &[u8] = b"Flag\ntrue\nfalse\n";
type H = Harness<'static, Box<PhotocraftApp>>;

fn app() -> (H, Arc<ScriptedFiles>) {
    let files = Arc::new(ScriptedFiles::held());
    let service = files.clone();
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(
            cc.egui_ctx.clone(),
            photocraft_engine::Session::new(),
            Services { files: Some(service.clone()), ..Default::default() },
        );
        app.background_jobs = false;
        app.run("file.new", json!({"width": 2, "height": 1})).unwrap();
        let layer = app.session.active().unwrap().active_layer.unwrap();
        app.run("image.variables.define", json!({"defs": [{"name": "Flag", "layer": layer.0, "type": "visibility"}]})).unwrap();
        app
    });
    h.run_steps(3);
    (h, files)
}

fn open(h: &mut H) -> DialogId {
    let ctx = h.ctx.clone();
    let reply = crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    assert!(reply.get("dialog").is_some());
    h.run_steps(4);
    h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some(COMMAND)).unwrap().id
}

fn field(h: &H, id: DialogId, key: &str) -> Value {
    let fields = h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields();
    serde_json::to_value(fields).unwrap()[key].clone()
}

fn call(h: &mut H, method: &str, p: Value) -> Value {
    let ctx = h.ctx.clone();
    let (request, _rx) = ControlRequest::new(method, p);
    let Reply::Done(reply) = crate::control::handle(h.state_mut(), &ctx, &request) else { panic!("{method} must answer immediately") };
    reply
}

fn set(h: &mut H, id: DialogId, key: &str, value: Value) {
    let reply = call(h, "ui.dialog.set", json!({"dialog": id.value().to_string(), "field": key, "value": value}));
    assert_eq!(reply["ok"], true, "{reply}");
    h.run_steps(2);
}

fn choose(h: &mut H, files: &ScriptedFiles, picked: Picked) {
    h.get_by_role_and_label(Role::Dialog, TITLE).get_by_role_and_label(Role::Button, "Select File…").click();
    h.run_steps(3);
    files.answer(picked).unwrap();
    h.state_mut().poll_file_dialog();
    h.run_steps(4);
}

fn confirm(h: &mut H, id: DialogId) {
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(4);
    assert!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).is_none());
}

fn dismiss_alert(h: &mut H) -> String {
    let alert = h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some("alert")).unwrap();
    let message = alert.fields.as_ref().unwrap()["message"].as_str().unwrap().to_owned();
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, alert.id).unwrap();
    h.run_steps(3);
    message
}

fn history(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}
fn count(h: &H) -> usize {
    h.state().session.active().unwrap().doc.variables.data_sets.len()
}

#[test]
fn menu_opens_the_ordered_modal_with_defaults_and_no_implicit_picker() {
    let (mut h, files) = app();
    let id = open(&mut h);
    assert!(files.requests().is_empty());
    let modal = h.get_by_role_and_label(Role::Dialog, TITLE);
    let file = modal.get_by_role_and_label(Role::Button, "Select File…").rect();
    let encoding = modal.get_by_role_and_label(Role::ComboBox, "Encoding").rect();
    let first = modal.get_by_role_and_label(Role::CheckBox, "Use First Column For Data Set Names").rect();
    let replace = modal.get_by_role_and_label(Role::CheckBox, "Replace Existing Data Sets").rect();
    assert!(file.center().y < encoding.center().y && encoding.center().y < first.center().y && first.center().y < replace.center().y);
    assert!(modal.query_all_by_label("Import Options").next().is_some());
    assert!(modal.query_all_by_label("No file has been selected").next().is_some());
    assert!(modal.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled());
    assert_eq!((field(&h, id, "encoding"), field(&h, id, "useFirstColumn"), field(&h, id, "replaceExisting")), (json!("automatic"), json!(false), json!(true)));
    let ctx = h.ctx.clone();
    assert!(crate::dialogs::confirm(h.state_mut(), &ctx, id).is_err());
    assert!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).is_some());
}

#[test]
fn picker_has_load_title_named_filters_last_data_folder_and_cancel_keeps_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.txt");
    let (mut h, files) = app();
    let id = open(&mut h);
    choose(&mut h, &files, Picked::Paths(vec![path.clone()]));
    let request = files.requests().last().unwrap().clone();
    assert_eq!(request.kind, PickKind::Open);
    assert_eq!(request.title.as_deref(), Some("Load"));
    assert_eq!(request.filters, vec![FileFilter::new("Text File (*.TXT)", &["txt"]), FileFilter::new("CSV (*.CSV)", &["csv"])]);
    assert_eq!(field(&h, id, "path"), json!(path));
    choose(&mut h, &files, Picked::Cancelled);
    assert_eq!(files.requests().last().unwrap().directory.as_deref(), Some(dir.path()));
    assert_eq!(field(&h, id, "path"), json!(path));
    assert!(!h.get_by_role_and_label(Role::Dialog, TITLE).get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled());
}

#[test]
fn successful_and_failed_ok_close_and_remember_but_cancel_and_escape_discard() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.csv");
    let empty = dir.path().join("empty.csv");
    std::fs::write(&good, CSV).unwrap();
    std::fs::write(&empty, []).unwrap();
    let (mut h, _) = app();
    let id = open(&mut h);
    set(&mut h, id, "path", json!(good));
    let before = history(&h);
    confirm(&mut h, id);
    assert_eq!(count(&h), 2);
    assert_eq!(history(&h), before + 1);
    for escape in [false, true] {
        let id = open(&mut h);
        assert_eq!(field(&h, id, "path"), json!(good));
        set(&mut h, id, "path", json!(empty));
        set(&mut h, id, "useFirstColumn", json!(true));
        set(&mut h, id, "replaceExisting", json!(false));
        if escape {
            h.key_press(Key::Escape);
        } else {
            h.get_by_role_and_label(Role::Dialog, TITLE).get_by_role_and_label(Role::Button, "Cancel").click();
        }
        h.run_steps(4);
        assert!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).is_none());
    }
    let id = open(&mut h);
    assert_eq!(field(&h, id, "path"), json!(good));
    assert_eq!(field(&h, id, "useFirstColumn"), json!(false));
    assert_eq!(field(&h, id, "replaceExisting"), json!(true));
    set(&mut h, id, "path", json!(empty));
    let before = history(&h);
    confirm(&mut h, id);
    assert!(!dismiss_alert(&mut h).is_empty());
    assert_eq!((count(&h), history(&h)), (2, before));
    let id = open(&mut h);
    assert_eq!(field(&h, id, "path"), json!(empty), "a failed OK still commits the dialog settings");
}

#[test]
fn unsupported_nondefault_flags_are_remembered_and_reported_without_importing() {
    let (mut h, _) = app();
    let id = open(&mut h);
    set(&mut h, id, "path", json!("chosen.csv"));
    set(&mut h, id, "useFirstColumn", json!(true));
    set(&mut h, id, "replaceExisting", json!(false));
    let before = history(&h);
    confirm(&mut h, id);
    assert!(dismiss_alert(&mut h).contains("not supported"));
    assert_eq!((count(&h), history(&h)), (0, before));
    let id = open(&mut h);
    assert_eq!(field(&h, id, "useFirstColumn"), json!(true));
    assert_eq!(field(&h, id, "replaceExisting"), json!(false));
    assert!(serde_json::to_value(&h.state().ui).unwrap().get("import_data_set_dialog").is_none(), "the settings are session-only");
}

#[test]
fn web_contents_import_and_late_picker_answers_use_the_correct_opening() {
    let (mut h, files) = app();
    let reply = call(&mut h, "ui.dialog.open", json!({"kind": "command", "command": COMMAND}));
    assert_eq!(reply["ok"], true, "{reply}");
    h.run_steps(4);
    let id = h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some(COMMAND)).unwrap().id;
    choose(&mut h, &files, Picked::Contents(vec![("web.csv".into(), CSV.to_vec())]));
    confirm(&mut h, id);
    assert_eq!(count(&h), 2);
    let id = open(&mut h);
    h.get_by_role_and_label(Role::Dialog, TITLE).get_by_role_and_label(Role::Button, "Select File…").click();
    h.run_steps(3);
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    let id = open(&mut h);
    files.answer(Picked::Contents(vec![("late.csv".into(), CSV.to_vec())])).unwrap();
    h.state_mut().poll_file_dialog();
    h.run_steps(4);
    assert_eq!(field(&h, id, "path"), json!("web.csv"));
    let inspect = call(&mut h, "ui.inspect", json!({}));
    assert!(inspect["result"]["dialogs"].as_array().unwrap().iter().any(|dialog| dialog["fields"]["path"] == "web.csv"));
    set(&mut h, id, "replaceExisting", json!(false));
    assert_eq!(field(&h, id, "replaceExisting"), json!(false));
}

#[test]
fn parameterized_path_import_stays_direct_and_opens_no_dialog_or_picker() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("script.csv");
    std::fs::write(&path, CSV).unwrap();
    let (mut h, files) = app();
    let ctx = h.ctx.clone();
    let reply = crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({"path":path})).unwrap();
    assert_eq!(reply["imported"], 2);
    assert!(h.state().framework.dialogs.open_dialogs().is_empty());
    assert!(files.requests().is_empty());
}

#[test]
fn invalid_web_utf8_is_refused_at_ok_and_the_failed_file_is_remembered() {
    let (mut h, files) = app();
    let id = open(&mut h);
    choose(&mut h, &files, Picked::Contents(vec![("broken.csv".into(), vec![0xff])]));
    assert_eq!(field(&h, id, "path"), json!("broken.csv"));
    let before = history(&h);
    confirm(&mut h, id);
    assert!(dismiss_alert(&mut h).contains("UTF-8"));
    assert_eq!((count(&h), history(&h)), (0, before));
    let id = open(&mut h);
    assert_eq!(field(&h, id, "path"), json!("broken.csv"));
}
