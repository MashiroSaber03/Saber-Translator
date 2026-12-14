//! #13764: a synthetic two-pixel document must not export into an implicit folder.

use std::path::PathBuf;
use std::sync::Arc;

use craft::host::{PickKind, Picked, ScriptedFiles};
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui::{Key, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, Services};

const COMMAND: &str = "file.export.dataSetsAsFiles";
const TITLE: &str = "Export Data Sets as Files";
type H = Harness<'static, Box<PhotocraftApp>>;

fn opened(saved: Option<PathBuf>) -> (H, DialogId, Arc<ScriptedFiles>) {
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
        app.run("image.variables.dataSets", json!({"dataSets": [{"name": "Example", "values": []}]})).unwrap();
        app.session.active_mut().unwrap().path = saved.as_ref().map(|path| path.to_string_lossy().into_owned());
        app
    });
    h.run_steps(3);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    let id = h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some(COMMAND)).unwrap().id;
    h.run_steps(4);
    (h, id, files)
}

fn destination(h: &H, id: DialogId) -> String {
    h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().text("dir").unwrap_or_default().to_owned()
}

#[test]
fn first_open_has_no_destination_and_enter_cannot_export_for_saved_or_unsaved_documents() {
    let saved = tempfile::tempdir().unwrap();
    for path in [None, Some(saved.path().join("source.pcraft"))] {
        let (mut h, id, _) = opened(path);
        assert!(destination(&h, id).is_empty());
        let modal = h.get_by_role_and_label(Role::Dialog, TITLE);
        assert!(modal.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled());
        modal.get_by_role_and_label(Role::Button, "Select Folder…");
        modal.get_by_role_and_label(Role::TextInput, "Destination").click();
        let journal = h.state().session.journal.len();
        h.key_press(Key::Enter);
        h.run_steps(3);
        assert!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).is_some());
        assert_eq!(h.state().session.journal.len(), journal, "Enter must not dispatch an export");
        assert!(std::fs::read_dir(saved.path()).unwrap().next().is_none());
        h.key_press(Key::Escape);
        h.run_steps(3);
        assert!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).is_none());
    }
}

#[test]
fn select_folder_uses_the_platform_picker_shows_the_full_path_and_keeps_it_on_cancel() {
    let chosen = tempfile::tempdir().unwrap();
    let full_path = chosen.path().to_string_lossy().into_owned();
    let (mut h, id, files) = opened(None);
    for answer in [Picked::Cancelled, Picked::Paths(vec![chosen.path().to_path_buf()]), Picked::Cancelled] {
        h.get_by_role_and_label(Role::Dialog, TITLE).get_by_role_and_label(Role::Button, "Select Folder…").click();
        h.run_steps(3);
        assert_eq!(files.requests().last().unwrap().kind, PickKind::Folder);
        files.answer(answer).unwrap();
        h.run_steps(4);
        let path = destination(&h, id);
        let modal = h.get_by_role_and_label(Role::Dialog, TITLE);
        assert_eq!(modal.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled(), path.is_empty());
        assert_eq!(modal.get_by_role_and_label(Role::TextInput, "Destination").accesskit_node().value().as_deref(), Some(path.as_str()));
    }
    assert_eq!(destination(&h, id), full_path);
    h.get_by_role_and_label(Role::Dialog, TITLE).get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    assert!(h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).is_none());
    assert!(std::fs::read_dir(chosen.path()).unwrap().next().is_some(), "the chosen folder receives the export");
}

#[test]
fn direct_engine_calls_still_require_dir_and_other_exports_keep_their_default_folder() {
    let saved = tempfile::tempdir().unwrap();
    let (mut h, id, _) = opened(Some(saved.path().join("source.pcraft")));
    assert!(h.state_mut().session.execute(COMMAND, json!({})).is_err());
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    h.state_mut().run("layer.new.layer", json!({"name": "Ink"})).unwrap();
    crate::menus::invoke(h.state_mut(), &ctx, "file.export.layersToFiles", json!({})).unwrap();
    h.run_steps(4);
    let modal = h.get_by_role(Role::Dialog);
    assert_eq!(modal.get_by_role_and_label(Role::TextInput, "Destination").accesskit_node().value().as_deref(), Some(saved.path().to_string_lossy().as_ref()));
    assert!(!modal.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled());
}
