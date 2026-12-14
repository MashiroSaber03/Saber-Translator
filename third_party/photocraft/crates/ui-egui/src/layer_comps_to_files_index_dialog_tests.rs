//! #13941: Layer Comps to Files has a checkbox, ticked by default, that turns the running index in the file names on or
//! off.
use crate::PhotocraftApp;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use serde_json::{Value, json};
use std::path::Path;

const COMMAND: &str = "file.export.layerCompsToFiles";

fn app() -> (Box<PhotocraftApp>, egui::Context) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    app.run("layerComp.new", json!({"name": "Comp A"})).unwrap();
    app.sync_views();
    let ctx = app.ctx().clone();
    (app, ctx)
}

fn open(app: &mut PhotocraftApp, ctx: &egui::Context) -> DialogId {
    let reply = crate::menus::invoke(app, ctx, COMMAND, json!({})).unwrap();
    let want = reply["dialog"].as_str().unwrap().to_owned();
    app.framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).unwrap()
}

fn set(app: &mut PhotocraftApp, ctx: &egui::Context, dialog: DialogId, key: &str, value: Value) {
    app.framework.dialogs.set_json_field(ctx, dialog, key, value).unwrap_or_else(|e| panic!("{key}: {e}"));
}

fn names(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect()
}

fn run(index: Option<bool>) -> (Option<Value>, Vec<String>) {
    let (mut app, ctx) = app();
    let dir = tempfile::tempdir().unwrap();
    let dialog = open(&mut app, &ctx);
    let shown = serde_json::to_value(app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog).unwrap().fields()).unwrap().get("index").cloned();
    set(&mut app, &ctx, dialog, "dir", json!(dir.path()));
    set(&mut app, &ctx, dialog, "prefix", json!("out"));
    set(&mut app, &ctx, dialog, "format", json!("bmp"));
    if let Some(index) = index {
        set(&mut app, &ctx, dialog, "index", json!(index));
    }
    let _ = crate::dialogs::confirm(&mut app, &ctx, dialog);
    (shown, names(dir.path()))
}

#[test]
fn the_index_checkbox_starts_ticked_and_names_carry_the_index() {
    let (shown, files) = run(None);
    assert_eq!(shown, Some(json!(true)));
    assert_eq!(files, ["out_0000_Comp A.bmp"]);
}

#[test]
fn unticked_the_names_have_no_index() {
    let (_, files) = run(Some(false));
    assert_eq!(files, ["out_Comp A.bmp"]);
}
