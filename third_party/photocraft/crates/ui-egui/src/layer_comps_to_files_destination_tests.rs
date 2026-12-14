//! #13953: Layer Comps to Files refuses an empty or missing destination with an alert and stays open, and says when a run
//! finished.
use crate::PhotocraftApp;
use craft::ui::dialog::{DialogId, HostedAlert, StackDialog};
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use serde_json::{Value, json};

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

/// Presses OK and lets the host judge it.
fn press_ok(app: &mut PhotocraftApp, ctx: &egui::Context, dialog: DialogId) {
    let _ = crate::dialogs::confirm(app, ctx, dialog);
    crate::dialogs::params::take(app, ctx);
}

fn is_open(app: &PhotocraftApp, dialog: DialogId) -> bool {
    app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog).is_some()
}

fn field(app: &PhotocraftApp, dialog: DialogId, key: &str) -> Option<Value> {
    serde_json::to_value(app.framework.dialogs.get_by_id::<HostedParamDialog>(dialog)?.fields()).ok()?.get(key).cloned()
}

fn alert_text(app: &PhotocraftApp) -> String {
    app.framework.dialogs.get::<HostedAlert>().and_then(|a| a.json_fields()).map(|f| f.to_string()).unwrap_or_default()
}

#[test]
fn a_refused_destination_keeps_the_dialog_open_with_its_values() {
    let (mut app, ctx) = app();
    let parent = tempfile::tempdir().unwrap();
    let missing = parent.path().join("nosuchdir");
    let dialog = open(&mut app, &ctx);
    set(&mut app, &ctx, dialog, "prefix", json!("trial"));
    for (dir, message) in [(json!(""), "Please specify destination."), (json!(missing), "Destination does not exist.")] {
        set(&mut app, &ctx, dialog, "dir", dir.clone());
        press_ok(&mut app, &ctx, dialog);
        assert!(is_open(&app, dialog), "{message}: the dialog stays open");
        assert_eq!(field(&app, dialog, "prefix"), Some(json!("trial")), "{message}: its values are kept");
        assert!(alert_text(&app).contains(message), "{message}: {}", alert_text(&app));
        // OK on the alert; the dialog is still there.
        let _ = app.framework.dialogs.take::<HostedAlert>();
    }
    assert!(!missing.exists(), "no folder is created");
}

#[test]
fn a_finished_run_says_so() {
    let (mut app, ctx) = app();
    let dir = tempfile::tempdir().unwrap();
    let dialog = open(&mut app, &ctx);
    set(&mut app, &ctx, dialog, "dir", json!(dir.path()));
    press_ok(&mut app, &ctx, dialog);
    assert!(!is_open(&app, dialog));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    assert!(alert_text(&app).contains("Layer Comps To Files was successful."), "{}", alert_text(&app));
}

/// The folder is checked as typed, as the engine takes it: a folder that exists only without the trailing space the
/// person typed is refused here too, rather than accepted and then refused after the dialog closes. (Windows ignores
/// trailing spaces in a path, so this holds on Unix.)
#[cfg(unix)]
#[test]
fn a_destination_is_checked_with_its_trailing_space() {
    let (mut app, ctx) = app();
    let parent = tempfile::tempdir().unwrap();
    let real = parent.path().join("export");
    std::fs::create_dir(&real).unwrap();
    let dialog = open(&mut app, &ctx);
    set(&mut app, &ctx, dialog, "dir", json!(format!("{} ", real.display())));
    press_ok(&mut app, &ctx, dialog);
    assert!(is_open(&app, dialog), "the dialog stays open");
    assert!(alert_text(&app).contains("Destination does not exist."), "{}", alert_text(&app));
}
