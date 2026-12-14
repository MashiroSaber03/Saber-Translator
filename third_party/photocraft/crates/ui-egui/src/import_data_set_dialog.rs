//! The session-only Import Data Set form. Import options not supported by the typed command
//! are retained for the dialog but refused explicitly on OK instead of being silently ignored.

use std::path::Path;
use std::sync::Arc;

use craft::host::{PickRequest, Picked};
use craft::ui::buttons::Button;
use craft::ui::contract::{Bind, Props as _, Show as _, ShowContainer as _, Sizing, clicked};
use craft::ui::dialog::DialogId;
use craft::ui::display::{Elide, Text};
use craft::ui::layout_components::Row;
use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::Label;
use photocraft_doc::DocId;
use serde_json::{Value, json};

use crate::{PhotocraftApp, dialogs::params};

pub(crate) const COMMAND: &str = "file.import.variableDataSets";
const SELECT: &str = "selectDataSetFile";

#[derive(Clone, Debug, Default, PartialEq)]
struct Input {
    path: String,
    contents: Option<Arc<Vec<u8>>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Settings {
    file: Input,
    encoding: String,
    first_column: bool,
    replace: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { file: Input::default(), encoding: "automatic".into(), first_column: false, replace: true }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Open {
    id: DialogId,
    generation: u64,
    document: DocId,
    file: Input,
}

/// The dialog's last OK and its current opening. UiState skips it when saving settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    remembered: Settings,
    open: Option<Open>,
    generation: u64,
}

pub(crate) fn owns(key: &str) -> bool {
    key == COMMAND
}

pub(crate) fn document(captured: &Value) -> Option<DocId> {
    captured.get("document").and_then(Value::as_u64).map(DocId)
}

fn set_path(fields: &mut DialogFields, key: &str, value: Value) -> Result<(), String> {
    let path = value.as_str().ok_or_else(|| tl!("The selected file must be a path or file name.").to_string())?;
    fields.set(key, path);
    Ok(())
}

fn rows() -> Vec<Param> {
    vec![
        Param::section(tl!("Import Options")),
        Param::custom("path", Label::Empty, |ui, fields, cx| {
            let path = fields.text("path").unwrap_or_default();
            let label = if path.is_empty() { tl!("No file has been selected").to_string() } else { path.to_string() };
            Row::new()
                .sizing(Sizing::FillWidth)
                .show(ui, |ui, _| {
                    if clicked(&Button::new(tl!("Select File…")).show(ui)) {
                        cx.request_action(SELECT);
                    }
                    Text::new(label.clone()).elide(Elide::Middle).sizing(Sizing::FillWidth).show(ui);
                })
                .output
        })
        .opens_with("")
        .on_set(set_path),
        // The command currently reads UTF-8 as before. Additional encoding choices belong to
        // the encoding item; exposing a choice here must not imply it has been implemented.
        Param::new("encoding", tl!("Encoding:"), ParamKind::choice(vec![("automatic".into(), Label::from(tl!("Automatic")))], Some("automatic".into()))),
        Param::new("useFirstColumn", tl!("Use First Column For Data Set Names"), ParamKind::bool(false)),
        Param::new("replaceExisting", tl!("Replace Existing Data Sets"), ParamKind::bool(true)),
    ]
}

pub(crate) fn open(app: &mut PhotocraftApp) -> Result<DialogId, String> {
    if let Some(why) = app.session.disabled_reason(COMMAND) {
        return Err(why);
    }
    let doc = app.active_doc_id()?;
    let last = app.ui.import_data_set_dialog.remembered.clone();
    let mut fields = DialogFields::new();
    fields.set("path", last.file.path.clone());
    fields.set("encoding", last.encoding);
    fields.set("useFirstColumn", last.first_column);
    fields.set("replaceExisting", last.replace);
    let rows = rows();
    let id = params::open_param_unsaved(app, COMMAND, fields, json!({"document": doc.0}), move |fields| {
        let ready = fields.text("path").is_some_and(|path| !path.trim().is_empty());
        ParamDialog::command(COMMAND, tl!("Import Data Set"), rows.clone()).ok_enabled(ready).values(Bind::bound(fields))
    });
    let state = &mut app.ui.import_data_set_dialog;
    // Dialog ids are reused on reopen. A picker answer must belong to this opening too.
    state.generation = state.generation.wrapping_add(1);
    state.open = Some(Open { id, generation: state.generation, document: doc, file: last.file });
    Ok(id)
}

pub(crate) fn cancel(app: &mut PhotocraftApp, _ctx: &egui::Context, id: DialogId) {
    if app.ui.import_data_set_dialog.open.as_ref().is_some_and(|open| open.id == id) {
        app.ui.import_data_set_dialog.open = None;
    }
}

pub(crate) fn footer(app: &mut PhotocraftApp, ctx: &egui::Context, id: DialogId, action: &str) {
    if action != SELECT {
        return;
    }
    if let Err(error) = choose(app, ctx, id) {
        crate::dialogs::alerts::alert(app, error);
    }
}

fn choose(app: &mut PhotocraftApp, ctx: &egui::Context, id: DialogId) -> Result<Value, String> {
    let generation = app
        .ui
        .import_data_set_dialog
        .open
        .as_ref()
        .filter(|open| open.id == id)
        .map(|open| open.generation)
        .ok_or_else(|| tl!("Import Data Set is not open.").to_string())?;
    let path = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).and_then(|dialog| dialog.fields().text("path")).unwrap_or_default();
    let mut request = PickRequest::open("data-set-import").title(tl!("Load")).filter(tl!("Text File (*.TXT)"), &["txt"]).filter(tl!("CSV (*.CSV)"), &["csv"]);
    if let Some(parent) = Path::new(path).parent().filter(|parent| !parent.as_os_str().is_empty()) {
        request = request.directory(parent.to_path_buf());
    }
    let ctx = ctx.clone();
    app.ask_file(request, move |app, picked| {
        let current = app.ui.import_data_set_dialog.open.as_ref().is_some_and(|open| open.id == id && open.generation == generation);
        if !current || app.framework.dialogs.get_by_id::<HostedParamDialog>(id).is_none() {
            return Ok(Value::Null);
        }
        let input = match picked {
            Picked::Paths(paths) => {
                let path = paths.into_iter().next().ok_or_else(|| tl!("No file has been selected").to_string())?;
                let path = path.into_os_string().into_string().map_err(|_| tl!("The selected path is not valid Unicode.").to_string())?;
                Input { path, contents: None }
            }
            Picked::Contents(files) => {
                let (path, bytes) = files.into_iter().next().ok_or_else(|| tl!("No file has been selected").to_string())?;
                Input { path, contents: Some(Arc::new(bytes)) }
            }
            _ => return Err(tl!("The picker did not return a data file.").to_string()),
        };
        app.framework.dialogs.set_json_field(&ctx, id, "path", json!(input.path))?;
        if let Some(open) = app.ui.import_data_set_dialog.open.as_mut() {
            open.file = input;
        }
        ctx.request_repaint();
        Ok(Value::Null)
    })
}

fn unsupported(settings: &Settings) -> Option<String> {
    if settings.encoding != "automatic" {
        Some(tl!("This data set encoding is not supported yet.").to_string())
    } else if settings.first_column {
        Some(tl!("Using the first column for data set names is not supported yet.").to_string())
    } else if !settings.replace {
        Some(tl!("Keeping existing data sets during import is not supported yet.").to_string())
    } else {
        None
    }
}

pub(crate) fn run(app: &mut PhotocraftApp, _ctx: &egui::Context, result: ParamResult) {
    let Some(open) = app.ui.import_data_set_dialog.open.take().filter(|open| open.id == result.id) else { return };
    let path = result.fields.text("path").unwrap_or_default().to_string();
    let file = if path == open.file.path { open.file } else { Input { path, contents: None } };
    let settings = Settings {
        file,
        encoding: result.fields.text("encoding").unwrap_or("automatic").to_string(),
        first_column: result.fields.bool("useFirstColumn").unwrap_or(false),
        replace: result.fields.bool("replaceExisting").unwrap_or(true),
    };
    // Remember an attempted OK before parsing or dispatch, including a failed import. Cancel
    // never writes this state, and the state is intentionally absent from persisted UiState.
    app.ui.import_data_set_dialog.remembered = settings.clone();
    let outcome = match unsupported(&settings) {
        Some(error) => Err(error),
        None => app.with_document(open.document, |app| {
            if let Some(bytes) = &settings.file.contents {
                if let Some(why) = app.session.disabled_reason(COMMAND) {
                    return Err(why);
                }
                let text = std::str::from_utf8(bytes.as_slice()).map_err(|error| format!("{}: {error}", tl!("The data set file is not valid UTF-8")))?;
                let reply = photocraft_engine::import_data_sets_text(&mut app.session, text, &json!({})).map_err(|error| error.to_string())?;
                app.sync_views();
                Ok(reply)
            } else {
                app.run(COMMAND, json!({"path": settings.file.path}))
            }
        }),
    };
    if let Err(error) = outcome {
        crate::dialogs::alerts::alert(app, error);
    }
}

#[cfg(test)]
#[path = "import_data_set_dialog_tests.rs"]
mod tests;
