//! The Edit-menu front end (`invoke`) and the Preferences window as a dialog on the framework's host.
//!
//! The window is a [`SettingsDocument`] over the engine's preferences, shown by `PreferencesWindow` once per pass
//! while its [`PrefsDialog`] is open. Apply and OK leave the keys they changed in the document and the dialog files
//! them; `take` writes just those through `prefs.set` and `prefs.reset`, so a value changed elsewhere while the
//! window is open survives. The dialog runs inside the host and has no app: `feed` hands it the app's facts before
//! each pass, and `take` carries its requests (edits, a colour to pick) out after it.

use std::sync::Arc;

use craft::host::Host;
use craft::i18n::Lang;
use craft::theme::variant::Tone;
use craft::ui::contract::Bind;
use craft::ui::dialog::{Alert, DialogId, DialogResult, DialogStack, StackDialog, dialog_id};
#[cfg(test)]
use craft::ui::patterns::preferences::PrefValue;
use craft::ui::patterns::preferences::{
    Closed, PageInfo, PreferencesDraft, PreferencesLayout, PreferencesModel, PreferencesState, PreferencesWindow, RowKind, SettingsDocument, SettingsDraft,
    StandardPage,
};
use craft::ui::runtime::env::{Label, Words, WordsOverride, with_env};
use craft::ui::runtime::memory::SaveKey;
use craft::ui::runtime::requests::ColorRequest;
use photocraft_engine::prefs::{GuidesGridAndSlices, SECTIONS};
use serde_json::{Value, json};

use super::custom_rows::{PrefsCustom, RangeNotice};
use super::fields::{PrefPages, rules};
use crate::PhotocraftApp;
use crate::color_picker_ui::PickWindow;

/// The document the window edits between passes. The custom rows borrow the app, so each pass attaches `PrefsCustom`
/// for its own duration and takes it off again before the app is used mutably.
type Doc = SettingsDocument<PrefPages, ()>;

// ------------------------------------------------------------------ menu routing

/// Shell front ends for Edit-menu commands invoked without parameters (dialogs, pickers).
/// `None` when `id` isn't handled here.
pub fn invoke(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str, params: &Value) -> Option<Result<Value, String>> {
    let empty = params.as_object().is_none_or(|o| o.is_empty());
    if !empty {
        return None;
    }
    if let Some(section) = id.strip_prefix("edit.preferences.") {
        open_preferences(app, section);
        // The id `ui.inspect` lists the window under, as every hosted dialog replies (#15544); the status says why it
        // did not open.
        let opened = app.framework.dialogs.get::<PrefsDialog>().map(|d| json!({"dialog": d.id().value().to_string()}));
        return Some(opened.ok_or_else(|| app.ui.status.clone()));
    }
    let dialog = |d: Result<DialogId, String>| Some(d.map(|d| json!({"dialog": d.value().to_string()})));
    match id {
        "edit.keyboardShortcuts" => {
            super::shortcuts::open(app, 0);
            Some(Ok(super::shortcuts::control_reply()))
        }
        "edit.menus" => {
            super::shortcuts::open(app, 1);
            Some(Ok(super::shortcuts::control_reply()))
        }
        photocraft_engine::prefs::save_formats::COMMAND => dialog(Ok(crate::dialogs::save_formats_customize::open(app))),
        // Its own dialog, Customize Toolbar (#14616), as in the reference application; the rail's "…" button opens it too.
        "edit.toolbar" => Some(Ok(json!({"dialog": super::customize_toolbar::open(app).value().to_string()}))),
        "edit.colorSettings" => {
            // What Monitor Profile resolves to, so a fallback to sRGB is visible (#569): read the displays again now. The
            // dialog draws the line from the note's cell, which `read_now` fills before the dialog's first frame.
            crate::monitor_status::read_now(app);
            dialog(crate::filter_dialog::open(app, "edit.colorSettings"))
        }
        "edit.findAndReplaceText"
            if app
                .session
                .active()
                .is_some_and(|st| st.doc.walk().iter().all(|(_, _, layer)| !matches!(layer.content, photocraft_doc::LayerContent::Text(_)))) =>
        {
            Some(Ok(Value::Null))
        }
        crate::dialogs::find_replace_ui::COMMAND => Some(crate::dialogs::find_replace_ui::open(app)),
        "edit.fade" | "edit.defineBrushPreset" | "edit.defineCustomShape" | "edit.autoAlignLayers" | "edit.autoBlendLayers" => {
            if !app.session.is_enabled(id) {
                return Some(Err(photocraft_engine::commands::find(id)
                    .map_or("not available".into(), |c| format!("{} is not available right now", c.label.trim_end_matches('…')))));
            }
            dialog(crate::filter_dialog::open(app, id))
        }
        // Photoshop's Content-Aware Fill workspace (caf_ui); the engine command with params
        // still runs directly.
        "edit.contentAwareFill" => Some(crate::caf_ui::open(app).map(|_| json!({"contentAwareFill": crate::caf_ui::describe(app)}))),
        // Photoshop has no dialog: the menu opens the scale box (with params: the engine).
        crate::cas_transform::COMMAND => Some(crate::cas_transform::begin(app, ctx)),
        "edit.presets.presetManager" => Some(Ok(json!({"dialog": super::presets::open_manager(app).value().to_string()}))),
        "edit.presets.exportImportPresets" => Some(Ok(json!({"dialog": super::presets::open_io(app).value().to_string()}))),
        _ => None,
    }
}

// ------------------------------------------------------------------ the window

/// The edits Apply or OK made, as the `values` of `prefs.set` and the paths `prefs.reset` takes.
type Edits = (Value, Vec<String>);

/// What OK answers with: the edits the window made that no pass has handed on yet, and the range alert of a value
/// clamped in the pass that closed it (Enter in a field is also the window's OK).
pub(crate) struct PrefsAnswer(Vec<Edits>, Option<RangeNotice>);

/// The open Preferences window, a dialog on the framework's host under the key `preferences`.
pub(crate) struct PrefsDialog {
    /// The saved values, the draft and the rows' rules. Taken out while a pass runs, because the custom rows attach to
    /// it by value.
    doc: Option<Doc>,
    /// The page, search text and Apply error the window keeps.
    state: PreferencesState,
    /// The engine's preferences revision the document was last based on.
    saved_rev: u64,
    /// The language the document's labels are in: the draft's language, which previews before Apply.
    labels: Lang,
    /// Cached framework words for that same draft language, including the footer and window title.
    words: Arc<Words>,
    /// What the custom rows read from the app, as of the last `feed`.
    custom: PrefsCustom,
    /// The colour row whose swatch was pressed, until `take` opens the picker for it.
    pick: Option<ColorRequest>,
    /// A typed value a custom row could not keep, until `take` opens its alert.
    range_alert: Option<RangeNotice>,
    /// The edits Apply or OK made, until `take` writes them.
    edits: Vec<Edits>,
}

impl PrefsDialog {
    /// Moves the keys the document's last Apply changed into `edits`.
    fn file_edits(&mut self) {
        if let Some(edits) = self.doc.as_mut().and_then(Doc::take_applied_edits) {
            self.edits.push(PrefPages::edits_to_values(edits));
        }
    }

    /// Applies the draft as the Apply button does. `Err` when a colour picker the window opened is still open or the
    /// draft doesn't fit the settings; the message also shows in the window's footer.
    fn apply(&mut self) -> Result<(), String> {
        let Some(doc) = self.doc.take() else { return Err("Preferences is not open".into()) };
        let mut with_custom = doc.custom(self.custom.clone());
        let applied = if with_custom.nested_open() { Err(tl!("Close the Color Picker first.").to_string()) } else { with_custom.apply() };
        self.doc = Some(with_custom.custom(()));
        self.file_edits();
        self.state.error = applied.as_ref().err().cloned();
        applied
    }

    /// Updates what the window reads of the app before a pass: the custom rows' facts, the saved values (an unedited row
    /// follows them; `Err` from the rebase keeps the document as it was) and the labels' language.
    fn feed(&mut self, custom: PrefsCustom, saved: Option<(u64, PrefPages)>, host: &Host) {
        self.custom = custom;
        let Some(doc) = self.doc.as_mut() else { return };
        if let Some((rev, pages)) = saved {
            let _ = doc.rebase(pages);
            self.saved_rev = rev;
        }
        // The draft's language previews inside the window; the main window keeps the committed one.
        let wanted = draft_language(doc).map_or_else(|| host.lang(), |code| language_of(host, &code));
        if wanted != self.labels {
            doc.relabel(&host.with_lang(wanted));
            self.labels = wanted;
            self.words = Arc::new(Words::from_i18n(Arc::clone(crate::i18n::framework_i18n()), wanted));
        }
    }
}

impl StackDialog for PrefsDialog {
    type Result = PrefsAnswer;

    fn id(&self) -> DialogId {
        dialog_id("photocraft.preferences")
    }

    fn key(&self) -> Option<&str> {
        Some("preferences")
    }

    /// A pass applies only its own output: `pick_color`, `closed` and the applied edits are each filed once, so a second
    /// pass in the same frame, which gets no input, files nothing again.
    fn show(&mut self, ui: &mut egui::Ui, _stack: &DialogStack) -> Option<DialogResult<PrefsAnswer>> {
        let doc = self.doc.take()?;
        let overlay_before = draft_overlay_key(doc.draft());
        let mut with_custom = doc.custom(self.custom.clone());
        // Relabeling the document covers its rows, but the framework draws its footer/title from Env.
        // Scope those words to the draft as well, without changing the main window's language.
        let words = Arc::clone(&self.words);
        let out = with_env(
            ui,
            |set| set.words = Some(WordsOverride::Replace(words)),
            |ui| {
                PreferencesWindow::new(Bind::bound(&mut self.state))
                    // The reference application's layout: framed page list and groups, OK, Cancel, Prev and Next
                    // in a column at the right (#17014).
                    .layout(PreferencesLayout::Classic)
                    .remember(SaveKey::new("photocraft.preferences"))
                    .show(ui, &mut with_custom)
            },
        );
        if out.closed.is_some() || draft_overlay_key(with_custom.draft()) != overlay_before {
            ui.ctx().request_repaint();
        }
        self.doc = Some(with_custom.custom(()));
        if let Some(request) = out.pick_color.or_else(|| self.custom.take_pending_color()) {
            self.pick = Some(request);
        }
        if let Some(notice) = ui.data_mut(|data| data.remove_temp::<RangeNotice>(super::custom_rows::range_alert_id())) {
            self.range_alert = Some(notice);
        }
        self.file_edits();
        out.closed.map(|closed| match closed {
            Closed::Ok => DialogResult::Ok(PrefsAnswer(std::mem::take(&mut self.edits), self.range_alert.take())),
            _ => DialogResult::Cancel,
        })
    }

    fn cancelled(&mut self, ctx: &egui::Context) {
        ctx.request_repaint();
    }

    fn confirm(&mut self, ctx: &egui::Context) -> Option<PrefsAnswer> {
        self.apply().ok()?;
        ctx.request_repaint();
        Some(PrefsAnswer(std::mem::take(&mut self.edits), self.range_alert.take()))
    }

    fn json_fields(&self) -> Option<Value> {
        let mut values = self.doc.as_ref()?.draft().to::<Value>()?;
        if let Some(general) = values.get_mut("general").and_then(Value::as_object_mut) {
            general.remove("resetWarningDialogs");
        }
        Some(json!({"values": values, "page": self.state.selected}))
    }

    fn set_json_field(&mut self, _ctx: &egui::Context, field: &str, mut value: Value) -> Result<(), String> {
        match field {
            "values" => {
                if let Some(general) = value.get_mut("general").and_then(Value::as_object_mut) {
                    general.insert("resetWarningDialogs".into(), json!(false));
                }
                self.doc.as_mut().ok_or("Preferences is not open")?.draft_mut().replace(&value).map_err(|e| format!("`values` is not valid: {e}"))
            }
            "page" => {
                self.state.selected = value.as_str().ok_or("`page` is not valid: not text")?.to_string();
                Ok(())
            }
            _ => Err(format!("the Preferences window has no field `{field}`")),
        }
    }
}

/// Whether the Preferences window is open.
pub fn window_open(app: &PhotocraftApp) -> bool {
    app.framework.dialogs.is_open::<PrefsDialog>()
}

/// The open draft the canvas reads for grid and slice display. Guides stay tied to the saved settings.
pub(crate) fn overlay_preview(app: &PhotocraftApp) -> Option<GuidesGridAndSlices> {
    app.framework.dialogs.get::<PrefsDialog>()?.doc.as_ref()?.draft().get("guidesGridAndSlices")
}

/// The grid and slice values a memoized canvas shows while Preferences is open.
pub(crate) fn overlay_preview_key(app: &PhotocraftApp) -> Option<u128> {
    app.framework.dialogs.get::<PrefsDialog>().and_then(|dialog| draft_overlay_key(dialog.doc.as_ref()?.draft()))
}

fn draft_overlay_key(draft: &SettingsDraft) -> Option<u128> {
    let g: GuidesGridAndSlices = draft.get("guidesGridAndSlices")?;
    Some(craft::ui::contract::MemoKey::of(&(
        g.grid_color,
        g.grid_style.name(),
        g.gridline_every.to_bits(),
        g.grid_unit.name(),
        g.subdivisions,
        g.slice_color,
        g.show_slice_numbers,
    )))
}

/// Opens Edit › Preferences on `section` (`general` for an unknown one). With the window open only its page changes.
pub fn open_preferences(app: &mut PhotocraftApp, section: &str) {
    let section = if SECTIONS.iter().any(|(id, _)| *id == section) { section } else { "general" };
    if let Some(open) = app.framework.dialogs.get_mut::<PrefsDialog>() {
        open.state.selected = section.to_string();
        return;
    }
    super::fields::raw_workflow_presets::forget_prompt(app.ctx());
    let doc = match SettingsDocument::new(PrefPages::of(app.session.prefs())) {
        Ok(doc) => doc,
        Err(error) => {
            app.ui.status = error.to_string();
            return;
        }
    };
    let pages: Vec<PageInfo> = StandardPage::ALL.into_iter().map(StandardPage::info).collect();
    let doc = doc.pages(pages).rules(rules(app.ctx())).custom_page("cursors");
    // Agents reach the desktop app only; the web build shows the settings it had before as rows.
    #[cfg(not(target_arch = "wasm32"))]
    let doc = doc.custom_page(super::custom_rows::AGENTS_PAGE);
    let mut doc = doc;
    let host = Arc::clone(app.framework.host());
    doc.relabel(&host);
    let mut state = PreferencesState::default();
    state.selected = section.to_string();
    let custom = PrefsCustom::new(app, false);
    let saved_rev = app.session.prefs.rev();
    let words = Arc::new(Words::from_i18n(Arc::clone(crate::i18n::framework_i18n()), host.lang()));
    let dialog = PrefsDialog { doc: Some(doc), state, saved_rev, labels: host.lang(), words, custom, pick: None, range_alert: None, edits: Vec::new() };
    app.framework.dialogs.open(dialog);
}

/// The language the draft's `interface.language` names, as the code stored in the draft.
fn draft_language(doc: &Doc) -> Option<String> {
    doc.pages().iter().filter(|page| page.id == "interface").flat_map(|page| page.groups.iter()).flat_map(|group| group.rows.iter()).find_map(|row| match &row
        .kind
    {
        RowKind::Choice { value, .. } if row.key == "interface.language" => Some((*value).to_string()),
        _ => None,
    })
}

/// The language `code` stands for, `host`'s own where it names none.
fn language_of(host: &Host, code: &str) -> Lang {
    let Some(i18n) = host.i18n_shared() else { return host.lang() };
    if code == "auto" { i18n.system_lang() } else { i18n.from_code(code).unwrap_or_else(|| host.lang()) }
}

/// Writes the keys Apply or OK changed through the engine, and returns the `prefs.set` reply. Only these keys go,
/// so a setting changed elsewhere while the window is open is not overwritten. Keys Reset Section removed go through
/// `prefs.reset`.
fn write_edits(app: &mut PhotocraftApp, (values, resets): Edits) -> Result<Value, String> {
    let mut reply = json!({});
    if values.as_object().is_some_and(|map| !map.is_empty()) {
        reply = app.run("prefs.set", json!({"values": values}))?;
    }
    for path in resets {
        app.run("prefs.reset", json!({"path": path}))?;
    }
    Ok(reply)
}

/// Writes every batch of edits; the reply of the last `prefs.set`. The first refusal stops the rest.
fn write_all(app: &mut PhotocraftApp, batches: Vec<Edits>) -> Result<Value, String> {
    let mut reply = json!({});
    for edits in batches {
        reply = write_edits(app, edits)?;
    }
    Ok(reply)
}

/// Hands the open window what it reads of the app, before the host runs it.
pub(crate) fn feed(app: &mut PhotocraftApp) {
    let Some(shown_rev) = app.framework.dialogs.get::<PrefsDialog>().map(|d| d.saved_rev) else { return };
    let custom = PrefsCustom::new(&*app, crate::color_picker_ui::window_picker_open(app, PickWindow::Preferences));
    let rev = app.session.prefs.rev();
    let saved = (rev != shown_rev).then(|| (rev, PrefPages::of(app.session.prefs())));
    let host = Arc::clone(app.framework.host());
    if saved.is_some() {
        app.ctx().request_repaint();
    }
    if let Some(dialog) = app.framework.dialogs.get_mut::<PrefsDialog>() {
        dialog.feed(custom, saved, &host);
    }
}

/// Carries the window's requests out after a host pass: the answer it ended with, the edits Apply filed, the colour
/// picker its swatch asked for and the picker's answer. A window that is gone takes its picker with it.
pub(crate) fn take(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let (mut batches, mut range_alert) = match app.framework.dialogs.take::<PrefsDialog>() {
        Some(DialogResult::Ok(PrefsAnswer(edits, range_alert))) => (edits, range_alert),
        _ => (Vec::new(), None),
    };
    let mut picked = None;
    if let Some(dialog) = app.framework.dialogs.get_mut::<PrefsDialog>() {
        batches.append(&mut dialog.edits);
        picked = dialog.pick.take();
        range_alert = dialog.range_alert.take().or(range_alert);
    } else {
        crate::color_picker_ui::cancel_window_picker(app, ctx, PickWindow::Preferences);
    }
    if let Some(request) = picked {
        crate::color_picker_ui::open_for_window(app, PickWindow::Preferences, request);
    }
    if let Some(notice) = range_alert {
        let alert =
            if notice.error_icon { Alert::new(notice.title, Label::Empty).tone(Tone::Bad, notice.message) } else { Alert::new(notice.title, notice.message) };
        let _ = crate::dialogs::alerts::show(app, alert);
    }
    // The reset button requests its own confirmation, even when Preferences closes in this pass.
    if ctx.data_mut(|data| data.remove_temp::<bool>(super::custom_rows::reset_warning_dialogs_id())).unwrap_or(false) {
        crate::dialogs::alerts::ask_reset_warning_dialogs(app);
    }
    if let Some((key, color)) = crate::color_picker_ui::answer_for_window(app, PickWindow::Preferences)
        && let Some(doc) = app.framework.dialogs.get_mut::<PrefsDialog>().and_then(|d| d.doc.as_mut())
    {
        doc.set_color(&key, color);
        ctx.request_repaint();
    }
    if let Err(error) = write_all(app, batches)
        && let Some(dialog) = app.framework.dialogs.get_mut::<PrefsDialog>()
    {
        dialog.state.error = Some(error);
    }
}

#[cfg(test)]
#[path = "../reset_warning_dialogs_tests.rs"]
mod reset_warning_dialogs_tests;

/// Applies the open window's draft as its Apply button does and keeps the window open. `Err` when it is closed, a
/// colour picker it opened is still open, or the engine refuses a value.
pub fn apply_window(app: &mut PhotocraftApp) -> Result<Value, String> {
    // The window judges Apply on what it reads of the app (an open picker among it), as its button does after a feed.
    feed(app);
    let Some(dialog) = app.framework.dialogs.get_mut::<PrefsDialog>() else { return Err("Preferences is not open".into()) };
    let applied = dialog.apply().map(|()| std::mem::take(&mut dialog.edits));
    let result = applied.and_then(|batches| write_all(app, batches));
    if let Err(error) = &result
        && let Some(dialog) = app.framework.dialogs.get_mut::<PrefsDialog>()
    {
        dialog.state.error = Some(error.clone());
    }
    result
}

/// Sets a row of the open window's draft as the user editing it would (type and range checks included).
/// `false` when the window is closed.
#[cfg(test)]
pub(crate) fn set_draft(app: &mut PhotocraftApp, key: &str, value: PrefValue) -> bool {
    match app.framework.dialogs.get_mut::<PrefsDialog>().and_then(|d| d.doc.as_mut()) {
        Some(doc) => {
            doc.set(key, value);
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod find_replace_empty_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn find_replace_empty_menu_invocation_is_silent() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let ctx = app.ctx().clone();
        let command = "edit.findAndReplaceText";
        assert!(!crate::menus::is_enabled(&app, command));
        assert!(crate::menus::invoke(&mut app, &ctx, command, json!({})).is_err());

        app.run("file.new", json!({"width": 8, "height": 8})).unwrap();
        assert!(crate::menus::is_enabled(&app, command));
        let before = app.session.active().unwrap().doc.clone();
        let history = app.session.active().unwrap().history.entries();
        let status = (app.ui.status.clone(), app.ui.status_error);
        assert_eq!(crate::menus::invoke(&mut app, &ctx, command, json!({})).unwrap(), Value::Null);
        assert!(!app.dialog_open() && crate::dialogs::find_replace_ui::inspect(&app).is_none());
        assert_eq!((app.ui.status.clone(), app.ui.status_error), status);
        assert!(Arc::ptr_eq(&before, &app.session.active().unwrap().doc));
        assert_eq!(app.session.active().unwrap().history.entries(), history);

        app.run("type.create", json!({"text": "word", "size": 8})).unwrap();
        app.run("layer.setProps", json!({"locked": true})).unwrap();
        assert!(!crate::menus::is_enabled(&app, command));
        assert!(crate::menus::invoke(&mut app, &ctx, command, json!({})).is_err());
        assert!(!app.dialog_open() && crate::dialogs::find_replace_ui::inspect(&app).is_none());
        app.run("layer.setProps", json!({"locked": false})).unwrap();
        assert!(crate::menus::is_enabled(&app, command));
        let result = crate::menus::invoke(&mut app, &ctx, command, json!({})).unwrap();
        assert!(result.get("dialog").is_some(), "{result}");
        // The modeless window (#14656) lives outside the modal dialog stack.
        assert!(crate::dialogs::find_replace_ui::inspect(&app).is_some());
    }
}

#[cfg(test)]
#[path = "grid_live_preview_tests.rs"]
mod grid_live_preview_tests;
