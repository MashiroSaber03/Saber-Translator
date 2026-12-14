//! The File-menu forms that run a command from a few values: Contact Sheet II, Create Droplet, Script Events
//! Manager, Package and Export Paths to File. Each is a hosted command form whose key is the command id; OK runs
//! the command through the `filter_dialog` family runner.

use craft::ui::contract::Bind;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::Label;
use craft::ui::runtime::requests::PathKind;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::params;
use crate::menus::view_cmds::dialogs::label_of;

const CONTACT_SHEET: &str = crate::dialogs::contact_sheet_ui::COMMAND;
const CREATE_DROPLET: &str = "file.automate.createDroplet";
const SCRIPT_EVENTS: &str = "file.scripts.scriptEventsManager";
const PACKAGE: &str = "file.package";
const PATHS_TO_FILE: &str = "file.export.pathsToIllustrator";

/// Whether `key` is the command id of one of these forms.
pub(crate) fn owns(key: &str) -> bool {
    matches!(key, CONTACT_SHEET | CREATE_DROPLET | SCRIPT_EVENTS | PACKAGE | PATHS_TO_FILE)
}

/// The folder of the active document, else the working directory.
pub(crate) fn default_dir(app: &PhotocraftApp) -> String {
    app.session.active().and_then(|d| d.path.as_deref()).and_then(|p| p.rfind(['/', '\\']).map(|i| p[..i].to_string())).unwrap_or_else(|| ".".into())
}

/// A packaged macOS app does not start in a useful writable working directory. A saved
/// document keeps its own folder; otherwise prefer the user's Documents folder.
pub(crate) fn droplet_default_dir(app: &PhotocraftApp) -> String {
    let dir = default_dir(app);
    if dir != "." {
        return dir;
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME") {
        let home = std::path::PathBuf::from(home);
        let documents = home.join("Documents");
        return if documents.is_dir() { documents } else { home }.to_string_lossy().into_owned();
    }
    dir
}

/// The active document's name without its extension.
pub(crate) fn doc_stem(app: &PhotocraftApp) -> String {
    app.session.active().map(|d| d.doc.name.rsplit_once('.').map_or(d.doc.name.clone(), |(a, _)| a.to_string())).unwrap_or_else(|| tl!("Untitled").into())
}

/// Choice options whose labels are the ids read as words.
fn ids(ids: &[&str]) -> Vec<(String, Label)> {
    ids.iter().map(|id| ((*id).to_owned(), Label::from(tl!(&label_of(id)).to_string()))).collect()
}

/// Choice options that are names (actions, sets, paths), shown as they are.
fn names(names: &[String]) -> Vec<(String, Label)> {
    names.iter().map(|name| (name.clone(), Label::from(name.clone()))).collect()
}

fn open_form(app: &mut PhotocraftApp, key: &'static str, title: &str, rows: Vec<Param>) -> DialogId {
    let title = Label::from(title.to_string());
    // Contact Sheet II's Load…, Save… and Reset… (#13698).
    let extra = if key == CONTACT_SHEET { crate::dialogs::contact_sheet_ui::footer_buttons() } else { Vec::new() };
    params::open_param(app, key, DialogFields::new(), Value::Null, move |fields: &mut DialogFields| {
        if key == CONTACT_SHEET {
            crate::dialogs::contact_sheet_ui::follow_units(fields);
        }
        ParamDialog::command(key, title.clone(), rows.clone()).values(Bind::bound(fields)).extra_buttons(extra.clone())
    })
}

/// File › Automate › Contact Sheet II.
pub(crate) fn open_contact_sheet(app: &mut PhotocraftApp) -> DialogId {
    crate::dialogs::contact_sheet_ui::opened(app.ctx());
    let rows = crate::dialogs::contact_sheet_ui::rows(app);
    open_form(app, CONTACT_SHEET, tl!("Contact Sheet II"), rows)
}

/// File › Automate › Create Droplet, on the Actions panel's selected action. Refused without one.
pub(crate) fn open_create_droplet(app: &mut PhotocraftApp) -> Result<DialogId, String> {
    let dir = droplet_default_dir(app);
    let Some(action) = crate::actions::selected_action(app) else {
        return Err("record an action in the Actions panel first".into());
    };
    let (name, set) = (action.name.clone(), action.set.clone());
    let (action_names, set_names) = crate::actions::action_form_choices(app);
    let mut rows = vec![
        Param::new("path", tl!("Path"), ParamKind::text(format!("{dir}/{name}.pcdroplet"))),
        Param::new("name", tl!("Name"), ParamKind::text(name.clone())),
    ];
    // The Set choice picks between same-named actions; an action outside any set has none.
    if let Some(set) = set {
        rows.push(Param::new("set", tl!("Set"), ParamKind::choice(names(&set_names), Some(set))));
    }
    rows.push(Param::new("action", tl!("Action"), ParamKind::choice(names(&action_names), Some(name))));
    // The Play group (#13709): four checkboxes under the Set and Action choices, all off. The droplet saves them and
    // hands them to each run.
    rows.extend([
        Param::new("overrideOpen", tl!("Override Action \"Open\" Commands"), ParamKind::bool(false)),
        Param::new("includeSubfolders", tl!("Include All Subfolders"), ParamKind::bool(false)),
        Param::new("suppressOpenOptions", tl!("Suppress File Open Options Dialogs"), ParamKind::bool(false)),
        Param::new("suppressWarnings", tl!("Suppress Color Profile Warnings"), ParamKind::bool(false)),
    ]);
    // Destination (#13711), worded as the reference application words its three choices, opening on
    // None; the values stay the command's own words (`none`, `saveAndClose`, `folder`). Only a
    // folder run names a folder and its Override "Save As" tick, so both rows take input only with
    // Folder; the box rides into the droplet either way (the run not acting on it is what #13711
    // measures). The reference measured greyed with None and live with Folder; the unmeasured middle
    // choice keeps both rows off, so no unmeasured state gains an input.
    rows.push(Param::new(
        "destination",
        tl!("Destination"),
        ParamKind::choice(
            vec![
                ("none".to_owned(), Label::from(tl!("None").to_string())),
                ("saveAndClose".to_owned(), Label::from(tl!("Save and Close").to_string())),
                ("folder".to_owned(), Label::from(tl!("Folder").to_string())),
            ],
            Some("none".to_owned()),
        ),
    ));
    rows.push(Param::new("overrideSaveAs", tl!("Override Action \"Save As\" Commands"), ParamKind::bool(false)).enabled_when("destination", "folder"));
    rows.push(
        Param::new("output", tl!("Output"), ParamKind::text(format!("{dir}/droplet-output"))).browse(PathKind::Folder).enabled_when("destination", "folder"),
    );
    rows.push(Param::new("format", tl!("Format"), ParamKind::choice(ids(&["same", "png", "jpg", "psd", "tiff"]), Some("same".into()))));
    Ok(open_form(app, CREATE_DROPLET, tl!("Create Droplet"), rows))
}

/// File › Scripts › Script Events Manager.
pub(crate) fn open_script_events(app: &mut PhotocraftApp) -> DialogId {
    let enabled = app.session.prefs().script_events.enabled;
    let events: Vec<&str> = photocraft_engine::automate_cmds::EVENTS.iter().map(|e| e.0).collect();
    let rows = vec![
        Param::new("enabled", tl!("Enabled"), ParamKind::bool(enabled)),
        Param::new("event", tl!("Event"), ParamKind::choice(ids(&events), Some("openDocument".into()))),
        Param::new("script", tl!("Script"), ParamKind::text("")),
        Param::new("name", tl!("Name"), ParamKind::text("")),
    ];
    open_form(app, SCRIPT_EVENTS, tl!("Script Events Manager"), rows)
}

/// File › Package.
pub(crate) fn open_package(app: &mut PhotocraftApp) -> DialogId {
    let rows = vec![Param::new("dir", tl!("Dir"), ParamKind::text(default_dir(app))).browse(PathKind::Folder)];
    open_form(app, PACKAGE, tl!("Package"), rows)
}

/// File › Export › Paths to Illustrator.
pub(crate) fn open_paths_to_file(app: &mut PhotocraftApp) -> DialogId {
    let rows = paths_to_file_rows(app);
    open_form(app, PATHS_TO_FILE, tl!("Export Paths to File"), rows)
}

/// The Paths to Illustrator form's rows: only the Paths choice; OK then asks where to save the `.ai` file (#13778).
pub(crate) fn paths_to_file_rows(app: &PhotocraftApp) -> Vec<Param> {
    let (entries, groups) = paths_export_entries(app);
    let fallback = if entries.len() > 1 { "all" } else { "documentBounds" };
    // Opens on the Paths panel's selected row, as the reference application does (#13777): its layer row is the
    // layer path's entry, a saved path its entry's value. A row the document no longer has falls back to All Paths
    // (Document Bounds without paths).
    let layer = app.session.active().and_then(|d| photocraft_engine::print_cmds::active_layer_path(&d.doc, d.active_layer).map(|(n, _)| n));
    // The Paths panel keeps the raw name of the selected row, so `layer` and `work` are the layer row or the Work Path
    // and also a saved path of that name. With such a path in the document the panel's selection says nothing about
    // which: open on All Paths rather than export the wrong geometry.
    let ambiguous = |s: &str| matches!(s, "layer" | "work") && app.session.active().is_some_and(|d| d.doc.paths.iter().any(|p| p.name == s));
    let selected = app.ui.selected_path.as_deref().filter(|s| !ambiguous(s)).map(|s| match s {
        "layer" => layer.as_ref().map(|_| "layer".to_string()).unwrap_or_default(),
        "work" => "work".to_string(),
        name => saved_path_value(name),
    });
    let selected = selected.filter(|s| entries.iter().any(|(v, _)| v == s)).unwrap_or_else(|| fallback.to_string());
    let separators: Vec<usize> = entries.iter().enumerate().filter(|(_, (v, _))| groups.contains(v)).map(|(i, _)| i).collect();
    // Literal labels: the reserved entries are already translated, and a saved path's own name must not be.
    let options = entries.into_iter().map(|(value, label)| (value, Label::from(label))).collect();
    // The choice is not remembered between openings (#13777).
    let row = Param::new("paths", tl!("Paths"), ParamKind::choice(options, Some(selected))).not_remembered();
    vec![separators.into_iter().fold(row, Param::separated_at)]
}

/// The Paths to Illustrator entries as the reference application lists them (#13776): Document Bounds, a separator,
/// All Paths, a separator, then the paths as the Paths panel lists them: the saved paths, the Work Path and the active
/// layer's path (#13774). A document without paths offers Document Bounds alone. Returns the `(value, label)` entries
/// and the values a separator goes above.
pub(crate) fn paths_export_entries(app: &PhotocraftApp) -> (Vec<(String, String)>, Vec<String>) {
    let mut entries = vec![("documentBounds".to_string(), tl!("Document Bounds").to_string())];
    let Some(d) = app.session.active() else { return (entries, Vec::new()) };
    let layer = photocraft_engine::print_cmds::active_layer_path(&d.doc, d.active_layer).map(|(n, _)| n);
    let mut paths: Vec<(String, String)> = d.doc.paths.iter().map(|p| (saved_path_value(&p.name), p.name.clone())).collect();
    if d.doc.work_path.is_some() {
        paths.push(("work".into(), tl!("Work Path").to_string()));
    }
    // The active layer's path has its own selector, so a saved path of the same name stays distinct.
    paths.extend(layer.map(|n| ("layer".to_string(), n)));
    let Some((first, _)) = paths.first() else { return (entries, Vec::new()) };
    let groups = vec!["all".to_string(), first.clone()];
    entries.push(("all".into(), tl!("All Paths").to_string()));
    entries.extend(paths);
    (entries, groups)
}

/// The command params of the Paths to Illustrator dialog's choice. A saved path goes as `savedPath`, its exact name,
/// apart from `paths`, which keeps its older reading for scripts (a `paths` of `path:all` still means a path literally
/// named so when it exists). The reserved choices stay `paths`.
pub(crate) fn paths_export_params(choice: &str) -> Value {
    if matches!(choice, "documentBounds" | "all" | "work" | "layer") {
        json!({"paths": choice})
    } else {
        json!({"savedPath": choice.strip_prefix("path:").unwrap_or(choice)})
    }
}

/// The value a saved path is exported by: its name, or `path:<name>` when the name is one of the reserved values
/// (`all`, `work`, `layer`, `documentBounds`) or itself starts with `path:` (#13776).
fn saved_path_value(name: &str) -> String {
    if matches!(name, "all" | "work" | "layer" | "documentBounds") || name.starts_with("path:") { format!("path:{name}") } else { name.to_string() }
}

/// The `ParamFamily::run` of these forms: Paths to Illustrator's OK asks for the file first (#13778); the others run
/// their command through the generic filter family.
pub(crate) fn run(app: &mut PhotocraftApp, ctx: &egui::Context, result: ParamResult) {
    if result.key != PATHS_TO_FILE {
        crate::dialogs::filter_dialog::run(app, ctx, result);
    } else if let Err(error) = export_paths(app, &result) {
        crate::notices::error(app, error);
    }
}

/// Paths to Illustrator's OK: the save dialog for the `.ai` file, suggesting the document name with its last extension
/// replaced (`My Doc.v2.psd` → `My Doc.v2.ai`). The file service adds a missing `.ai` and asks before replacing a file;
/// the dialog starts where the last export went, and Cancel writes nothing. The web downloads the file under the
/// chosen name. A playing action's step goes on once the file is written and ends when it is not.
fn export_paths(app: &mut PhotocraftApp, result: &ParamResult) -> Result<Value, String> {
    let params = paths_export_params(result.fields.text("paths").unwrap_or("all"));
    let suggested = format!("{}.ai", doc_stem(app));
    // The file dialog answers on a later frame, when another document may be active: the export is of the document
    // that asked, as the other deferred exports are.
    let doc = app.active_doc_id()?;
    let (dialog, token) = (result.id, crate::actions::token_of(app, result.id));
    let outcome = app.pick_export(&suggested, move |app, path| {
        app.refocus(doc)?;
        let mut params = params;
        if cfg!(target_arch = "wasm32") {
            let r = crate::actions::run_step_dialog(app, dialog, PATHS_TO_FILE, params)?;
            let text = r["ai"].as_str().unwrap_or_default().to_string();
            let write = app.services.write.as_mut().ok_or("no writer configured")?;
            write(&path, text.as_bytes())?;
            return Ok(json!({"path": path, "paths": r["paths"]}));
        }
        params["path"] = json!(path);
        crate::actions::run_step_dialog(app, dialog, PATHS_TO_FILE, params)
    });
    if let Some(token) = token {
        if outcome.is_err() {
            crate::actions::abandoned(app, token);
        } else {
            // Cancel and a failed export end the step; a written file lets the action go on.
            app.after_file_dialog(move |app, outcome| {
                match &outcome {
                    Ok(_) => crate::actions::resume(app, token)?,
                    Err(_) => crate::actions::abandoned(app, token),
                }
                outcome
            });
        }
    }
    outcome
}

#[cfg(test)]
#[path = "paths_export_entries_tests.rs"]
mod paths_export_entries_tests;

#[cfg(test)]
#[path = "paths_export_save_dialog_tests.rs"]
mod paths_export_save_dialog_tests;

#[cfg(test)]
mod tests;
