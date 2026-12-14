//! Modeless Edit › Find and Replace Text. The engine owns matching and replacements.

use craft::behavior::DocKey;
use craft::ui::buttons::Button;
use craft::ui::contract::{Bind, EditResponse, LeastWidth, Props as _, Show as _, clicked};
use craft::ui::runtime::focus::{self, FocusTarget};
use craft::ui::runtime::memory::{SaveKey, saved_value, set_saved_value};
use craft::ui::runtime::overlay::{self, OpenFilter};
use craft::ui::text::TextField;
use photocraft_doc::{DocId, LayerContent, LayerId};
use photocraft_engine::edit_menu_cmds::{BlockedTextLayer, FIND_REPLACE_MAX_CHARS, FindCursor, FindReplaceWarning, find_replace_warning};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{PhotocraftApp, theme::Tokens};

pub(crate) const COMMAND: &str = "edit.findAndReplaceText";
pub(crate) const CONTROL_ID: &str = "findAndReplaceText";
const TITLE: &str = "Find And Replace Text";
const SIZE: egui::Vec2 = egui::vec2(446.0, 230.0);
/// The text fields' document keys, the targets of the focus requests the window makes.
const FIND_FIELD: DocKey = DocKey::new("photocraft.find-replace.find");
const REPLACE_FIELD: DocKey = DocKey::new("photocraft.find-replace.replace");
/// Every field and checkbox is kept for the next opening, also after a restart (#18271).
const REMEMBER_KEY: SaveKey = SaveKey::new("photocraft.find-replace.fields");

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Fields {
    find: String,
    replace: String,
    all_layers: bool,
    forward: bool,
    case_sensitive: bool,
    #[serde(rename = "wholeWord")]
    whole_word: bool,
    ignore_accents: bool,
}

impl Default for Fields {
    fn default() -> Self {
        Self { find: String::new(), replace: String::new(), all_layers: true, forward: true, case_sensitive: false, whole_word: false, ignore_accents: false }
    }
}

impl Fields {
    /// The fields kept from the last opening, the two texts cut to the fields' length.
    fn remembered(ctx: &egui::Context) -> Self {
        let mut fields: Self = saved_value(ctx, &REMEMBER_KEY);
        for text in [&mut fields.find, &mut fields.replace] {
            if let Some((cut, _)) = text.char_indices().nth(FIND_REPLACE_MAX_CHARS) {
                text.truncate(cut);
            }
        }
        fields
    }

    fn same_search(&self, other: &Self) -> bool {
        self.find == other.find
            && self.all_layers == other.all_layers
            && self.forward == other.forward
            && self.case_sensitive == other.case_sensitive
            && self.whole_word == other.whole_word
            && self.ignore_accents == other.ignore_accents
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Done,
    Find,
    /// Enter in Find What or Change To: the first match of the next type layer (#18261).
    NextLayer,
    Change,
    ChangeAll,
    ChangeFind,
}

impl Action {
    fn command(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Find => "find",
            Self::NextLayer => "nextLayer",
            Self::Change => "change",
            Self::ChangeAll => "changeAll",
            Self::ChangeFind => "changeFind",
        }
    }

    fn needs_match(self) -> bool {
        matches!(self, Self::Change | Self::ChangeFind)
    }
}

/// An end of the window's Tab order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum TabEnd {
    First,
    Last,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FocusField {
    Find,
    Replace,
}

#[derive(Clone, Debug, PartialEq)]
struct CanvasMatch {
    revision: u64,
    session: String,
    anchor: usize,
    caret: usize,
    /// The match is selected inside the user's own type edit (#14670), which the window must not end.
    in_edit: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Skips {
    layers: Vec<LayerId>,
    kinds: SkippedKinds,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SkippedKinds {
    hidden: bool,
    locked: bool,
}

impl SkippedKinds {
    fn skip_kind(&mut self, reason: BlockedTextLayer) {
        match reason {
            BlockedTextLayer::Hidden => self.hidden = true,
            BlockedTextLayer::Locked => self.locked = true,
        }
    }
}

impl Skips {
    fn contains(&self, id: LayerId, reason: BlockedTextLayer) -> bool {
        self.layers.contains(&id)
            || match reason {
                BlockedTextLayer::Hidden => self.kinds.hidden,
                BlockedTextLayer::Locked => self.kinds.locked,
            }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WarningChoice {
    Skip,
    Cancel,
    SkipAll,
}

#[derive(Clone, Debug, PartialEq)]
struct PendingSearch {
    action: Action,
    warning: FindReplaceWarning,
    skips: Skips,
    revision: u64,
    dont_show_again: bool,
    from_control: bool,
}

fn warning_pref(reason: BlockedTextLayer) -> &'static str {
    match reason {
        BlockedTextLayer::Hidden => "findReplaceHidden",
        BlockedTextLayer::Locked => "findReplaceLocked",
    }
}

/// The stored "Don't show again" of the end-of-search message (#18264).
const END_PREF: &str = "findReplaceEnd";

/// The message at the end of a search, open over the window (#14665).
#[derive(Clone, Debug, PartialEq)]
struct EndMessage {
    message: String,
    dont_show_again: bool,
}

/// The end-of-search text for the replacements made since the window opened.
fn end_message(replacements: usize) -> String {
    match replacements {
        0 => tl!("None found, no replacements made.").to_owned(),
        1 => tl!("No more found, one replacement made.").to_owned(),
        n => crate::i18n::fmt(tl!("No more found, {count} replacements made."), &[("count", &n.to_string())]),
    }
}

fn warning_message(warning: &FindReplaceWarning) -> String {
    let message = match warning.reason {
        BlockedTextLayer::Hidden => tl!("The text layer “{name}” is hidden and cannot be searched.  Skip hidden layer and continue searching?"),
        BlockedTextLayer::Locked => tl!("The text layer “{name}” is locked and cannot be searched.  Skip locked layer and continue searching?"),
    };
    crate::i18n::fmt(message, &[("name", &warning.name)])
}

#[derive(Clone, Debug, PartialEq)]
struct Open {
    doc: DocId,
    /// The session's active-document generation when the window opened: a switch away and back between two passes
    /// changes it, and closes the window as a switch seen in a pass does.
    generation: u64,
    /// The text of the cursor's layer when the window stored its cursor: an outside edit of that text makes the
    /// cursor's byte offsets meaningless, and the next search starts a new round.
    cursor_text: Option<String>,
    /// History states the window's replacements started: one while nothing else came between them.
    states: usize,
    layer: Option<LayerId>,
    selected: Vec<LayerId>,
    anchor: Option<LayerId>,
    cursor: Option<FindCursor>,
    start: Option<LayerId>,
    round_skips: SkippedKinds,
    canvas_match: Option<CanvasMatch>,
    focus: Option<FocusField>,
    /// The field Enter was pressed in keeps the focus.
    refocus: Option<FocusField>,
    /// The end of the Tab order that held the focus after the last pass. Tab and Shift+Tab wrap between the ends,
    /// so the focus stays in the window and never lands on the title-bar X (#18267).
    tab_end: Option<TabEnd>,
    pending: Option<PendingSearch>,
    /// The end-of-search message, until OK.
    end: Option<EndMessage>,
    /// Replacements made since the window opened (Change, Change/Find and Change All), for the end message.
    replacements: usize,
    /// The `coalesce` key of this opening: every replacement of the session is one history state.
    history_key: String,
    /// Find What or Change To had the keyboard focus in the last pass.
    field_focused: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FindReplaceUi {
    fields: Fields,
    open: Option<Open>,
    /// Openings so far, for each session's history key.
    sessions: u64,
}

pub(crate) fn open(app: &mut PhotocraftApp) -> Result<Value, String> {
    sync(app);
    if !app.session.is_enabled(COMMAND) {
        return Err(tl!("Find and Replace Text is not available right now").into());
    }
    if let Some(window) = app.ui.find_replace.open.as_mut() {
        window.focus = Some(FocusField::Find);
    } else {
        // A type edit left in another document commits by switching to it and back; settle it before the window
        // records the active document's generation, so that commit does not count as a switch after opening.
        crate::type_tool::end_if_left(app);
        let st = app.session.active().ok_or("no document open")?;
        app.ui.find_replace.fields = Fields::remembered(app.ctx());
        app.ui.find_replace.sessions += 1;
        app.ui.find_replace.open = Some(Open {
            doc: st.doc.id,
            generation: app.session.active_generation(),
            cursor_text: None,
            states: 0,
            layer: st.active_layer,
            selected: st.selected_layers.clone(),
            anchor: st.layer_anchor,
            cursor: None,
            start: None,
            round_skips: SkippedKinds::default(),
            canvas_match: None,
            focus: Some(FocusField::Find),
            refocus: None,
            tab_end: None,
            pending: None,
            end: None,
            replacements: 0,
            history_key: format!("findReplace:{}", app.ui.find_replace.sessions),
            field_focused: false,
        });
    }
    Ok(json!({"dialog": CONTROL_ID}))
}

fn owns_edit(app: &PhotocraftApp, window: &Open) -> bool {
    window.canvas_match.as_ref().zip(app.ui.text_edit.as_ref()).is_some_and(|(m, edit)| m.session == edit.session && !m.in_edit)
}

/// Text-edit mode (#14670): a type layer of the window's document is being edited, and not by the window showing a
/// match. The search then covers that layer alone, starts at its caret and joins its session. A Type Mask session
/// is not measured and keeps today's search.
fn type_edit(app: &PhotocraftApp, window: &Open) -> Option<crate::state::TextEdit> {
    let edit = app.ui.text_edit.as_ref().filter(|edit| !edit.mask && !owns_edit(app, window))?;
    let active = app.session.active().filter(|st| st.doc.id == window.doc)?;
    edit.document.is_none_or(|doc| doc == active.doc.id.0).then(|| edit.clone())
}

fn has_match(app: &PhotocraftApp, window: &Open) -> bool {
    window.canvas_match.as_ref().zip(app.ui.text_edit.as_ref()).is_some_and(|(m, edit)| {
        m.session == edit.session
            && m.anchor == edit.anchor
            && m.caret == edit.caret
            && app.session.active().is_some_and(|st| st.doc.id == window.doc && st.revision == m.revision && st.active_layer == Some(LayerId(edit.layer)))
    })
}

pub(crate) fn close(app: &mut PhotocraftApp) -> Result<Value, String> {
    let window = app.ui.find_replace.open.take().ok_or("Find and Replace Text is closed")?;
    if owns_edit(app, &window) {
        crate::type_tool::end_find_match(app);
    }
    let current = app.session.active_index();
    if let Some(home) = app.session.documents().iter().position(|st| st.doc.id == window.doc) {
        app.session.set_active(home);
        if app.session.active().is_some_and(|st| (st.active_layer, &st.selected_layers, st.layer_anchor) != (window.layer, &window.selected, window.anchor)) {
            let _ = app.session.restore_layer_selection(window.layer, &window.selected, window.anchor);
        }
        if let Some(current) = current.filter(|&index| index != home) {
            app.session.set_active(current);
        }
    }
    Ok(Value::Null)
}

/// The window belongs to the active document and no switch away and back came since it opened.
fn current(app: &PhotocraftApp, window: &Open) -> bool {
    window.generation == app.session.active_generation() && app.session.active().is_some_and(|st| st.doc.id == window.doc)
}

fn layer_text(app: &PhotocraftApp, layer: LayerId) -> Option<&str> {
    match &app.session.active()?.doc.layer(layer)?.content {
        LayerContent::Text(text) => Some(&text.text),
        _ => None,
    }
}

fn sync(app: &mut PhotocraftApp) {
    if app.ui.find_replace.open.as_ref().is_some_and(|window| !current(app, window)) {
        let _ = close(app);
    }
}

fn update_fields(app: &mut PhotocraftApp, fields: Fields) {
    if !app.ui.find_replace.fields.same_search(&fields)
        && let Some(mut window) = app.ui.find_replace.open.take()
    {
        if owns_edit(app, &window) {
            crate::type_tool::end_find_match(app);
        }
        window.cursor = None;
        window.start = None;
        window.round_skips = SkippedKinds::default();
        window.canvas_match = None;
        app.ui.find_replace.open = Some(window);
    }
    if fields != app.ui.find_replace.fields {
        if let Some(window) = app.ui.find_replace.open.as_mut() {
            window.pending = None;
        }
        set_saved_value(app.ctx(), &REMEMBER_KEY, fields.clone());
    }
    app.ui.find_replace.fields = fields;
}

fn apply(app: &mut PhotocraftApp, action: Action, mut skips: Skips, from_control: bool) -> Result<Value, String> {
    if action == Action::Done {
        return close(app);
    }
    sync(app);
    let window = app.ui.find_replace.open.as_ref().ok_or("Find and Replace Text is closed")?;
    if window.pending.is_some() {
        return Err(tl!("Answer the layer warning to continue").into());
    }
    if window.end.is_some() {
        return Err(tl!("Close the end-of-search message to continue").into());
    }
    let fields = &app.ui.find_replace.fields;
    if fields.find.is_empty() {
        return Err(tl!("Enter text to find").into());
    }
    if action.needs_match() && !has_match(app, window) {
        return Err(tl!("Find a match before changing it").into());
    }
    let mut params = serde_json::to_value(fields).map_err(|err| err.to_string())?;
    params["action"] = json!(action.command());
    params["coalesce"] = json!(window.history_key);
    let editing = type_edit(app, window);
    if let Some(edit) = &editing {
        params["allLayers"] = json!(false);
        params["layer"] = json!(edit.layer);
        params["caret"] = json!(edit.caret);
        params["anchor"] = json!(edit.anchor);
        params["coalesce"] = json!(edit.session);
    } else if !fields.all_layers && window.selected.len() > 1 {
        // Several selected layers: every selected type layer, from the lowest up (#18272). A match selects only its
        // layer; closing the window brings the selection back.
        params["layers"] = json!(window.selected.iter().map(|id| id.0).collect::<Vec<_>>());
    } else if !fields.all_layers {
        params["layer"] = json!(window.layer.ok_or("no layer was selected when Find and Replace Text opened")?.0);
    }
    if from_control && let Some(authorize) = app.services.automation_command.as_ref() {
        authorize(COMMAND, &params)?;
    }
    // An outside edit of the cursor's text ends the window's round.
    let stale = window.cursor.as_ref().is_some_and(|c| layer_text(app, c.layer) != window.cursor_text.as_deref());
    let (cursor, start) = if stale { (None, None) } else { (window.cursor.clone(), window.start) };
    let joins = app.session.active().is_some_and(|st| st.coalesce.as_deref() == Some(window.history_key.as_str()));
    // Enter starts a new round at the layer it leaves; Find Next goes on with the current one.
    if action == Action::Find && !stale {
        skips.kinds.hidden |= window.round_skips.hidden;
        skips.kinds.locked |= window.round_skips.locked;
    }
    if matches!(action, Action::Find | Action::NextLayer | Action::ChangeAll) {
        let warning = find_replace_warning(&app.session, &params, cursor.as_ref(), start, |id, reason| {
            skips.contains(id, reason) || super::alerts::dismissed(app, warning_pref(reason))
        })
        .map_err(|err| err.to_string())?;
        if let Some(warning) = warning {
            let revision = app.session.active().ok_or("no document open")?.revision;
            let reply = json!({"warning": warning_message(&warning)});
            let from_control = from_control || app.automation_input;
            let dont_show_again = super::alerts::take_restored(app, warning_pref(warning.reason));
            let window = app.ui.find_replace.open.as_mut().ok_or("Find and Replace Text is closed")?;
            window.pending = Some(PendingSearch { action, warning, skips, revision, dont_show_again, from_control });
            return Ok(reply);
        }
    }
    // The dialog has its own search position. A document edit can invalidate an outside match.
    // Finding a match advances the view's revision when it selects a layer, while
    // a text edit replaces the document snapshot.
    let before = app.session.active().map(|st| st.doc.clone());
    let outside_cursor = std::mem::replace(&mut app.session.edit_state.find_cursor, cursor);
    let outside_start = std::mem::replace(&mut app.session.edit_state.find_start, start);
    // A headless round's saved multi-selection goes with its cursor: both come back or neither does.
    let outside_selection = app.session.edit_state.find_selection.take();
    let result = app.run(COMMAND, params);
    let unchanged = before.as_ref().zip(app.session.active()).is_some_and(|(before, after)| std::sync::Arc::ptr_eq(before, &after.doc));
    let restore = if unchanged { outside_cursor } else { None };
    let cursor = std::mem::replace(&mut app.session.edit_state.find_cursor, restore);
    let start = std::mem::replace(&mut app.session.edit_state.find_start, if unchanged { outside_start } else { None });
    app.session.edit_state.find_selection = if unchanged { outside_selection } else { None };
    let mut reply = result?;
    let mut window = app.ui.find_replace.open.take().ok_or("Find and Replace Text is closed")?;
    if owns_edit(app, &window) {
        crate::type_tool::end_find_match(app);
    }
    window.cursor_text = cursor.as_ref().and_then(|c| layer_text(app, c.layer)).map(str::to_owned);
    window.cursor = cursor;
    window.start = start;
    if window.cursor.is_none() {
        window.round_skips = SkippedKinds::default();
    } else if matches!(action, Action::Find | Action::NextLayer) {
        window.round_skips = skips.kinds;
    }
    window.canvas_match = match &editing {
        Some(edit) => show_in_edit(app, edit, &reply),
        None => show_match(app, &reply["found"]),
    };
    if window.canvas_match.is_some() && action != Action::NextLayer {
        window.focus = Some(FocusField::Replace);
    }
    let replaced = match action {
        Action::Change | Action::ChangeFind => usize::from(reply["changed"].is_object()),
        Action::ChangeAll => reply["count"].as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or(0),
        _ => 0,
    };
    window.replacements += replaced;
    if replaced > 0 && !joins {
        window.states += 1;
    }
    // Find Next and Change/Find running past the round's last match, and every Change All, end the search with a
    // message (#14665). Enter's step to the next layer is not measured and goes on without one.
    let ended = matches!(action, Action::Find | Action::ChangeFind | Action::ChangeAll) && reply["searchEnded"] == true;
    let message = ended.then(|| end_message(window.replacements));
    let replacements = window.replacements;
    let silenced = super::alerts::dismissed(app, END_PREF);
    if let Some(message) = &message
        && !silenced
    {
        window.end = Some(EndMessage { message: message.clone(), dont_show_again: super::alerts::take_restored(app, END_PREF) });
    }
    app.ui.find_replace.open = Some(window);
    if let Some(message) = message {
        reply["endMessage"] = json!({"message": message, "replacements": replacements, "shown": !silenced});
        // Silenced (#18264): the search ends as OK ends it, without the message.
        if silenced {
            close(app)?;
        }
    }
    Ok(reply)
}

/// OK on the end-of-search message: closes the message and the window, which makes the opening layer active
/// again. A ticked "Don't show again" is stored (#18264).
fn end_ok(app: &mut PhotocraftApp) -> Result<Value, String> {
    sync(app);
    let window = app.ui.find_replace.open.as_mut().ok_or("Find and Replace Text is closed")?;
    let end = window.end.take().ok_or("there is no end-of-search message")?;
    close(app)?;
    if end.dont_show_again {
        super::alerts::remember_skip(app, END_PREF);
    }
    Ok(json!({"closed": true}))
}

fn end_open(app: &PhotocraftApp) -> bool {
    app.ui.find_replace.open.as_ref().is_some_and(|window| window.end.is_some())
}

fn answer(app: &mut PhotocraftApp, choice: WarningChoice, from_control: bool) -> Result<Value, String> {
    sync(app);
    let window = app.ui.find_replace.open.as_mut().ok_or("Find and Replace Text is closed")?;
    let mut pending = window.pending.take().ok_or("there is no layer warning")?;
    if choice == WarningChoice::Cancel {
        return cancel_session(app);
    }
    let from_control = from_control || pending.from_control;
    if app.session.active().is_none_or(|st| st.revision != pending.revision) {
        return apply(app, pending.action, Skips::default(), from_control);
    }
    match choice {
        WarningChoice::Skip => pending.skips.layers.push(pending.warning.layer),
        WarningChoice::SkipAll => pending.skips.kinds.skip_kind(pending.warning.reason),
        WarningChoice::Cancel => {}
    }
    if pending.dont_show_again {
        pending.skips.kinds.skip_kind(pending.warning.reason);
    }
    let result = apply(app, pending.action, pending.skips, from_control)?;
    if pending.dont_show_again {
        super::alerts::remember_skip(app, warning_pref(pending.warning.reason));
    }
    Ok(result)
}

/// Cancel on a layer warning closes the window and takes back every replacement of the session (#18263): its one
/// history state goes, as if the window had never changed anything. Done and Escape keep the changes.
fn cancel_session(app: &mut PhotocraftApp) -> Result<Value, String> {
    let window = app.ui.find_replace.open.as_ref().ok_or("Find and Replace Text is closed")?;
    let (doc, key, states) = (window.doc, window.history_key.clone(), window.states);
    if owns_edit(app, window) {
        crate::type_tool::end_find_match(app);
    }
    // The session's replacements are one state, and the last one, only while no other edit, undo or redo came after
    // or between them. Otherwise they all stay (taking back only the last part would leave the rest), and the reply
    // and the status bar say so instead of reporting them taken back.
    let rolled_back = states == 1 && app.session.active().is_some_and(|st| st.doc.id == doc && st.coalesce.as_deref() == Some(key.as_str()));
    if rolled_back {
        app.session.rollback();
    }
    let replaced = app.ui.find_replace.open.as_ref().is_some_and(|window| window.replacements > 0);
    close(app)?;
    if !rolled_back && replaced {
        app.ui.status = tl!("Cancel could not take back the replacements: other changes came after them.").into();
    }
    Ok(json!({"cancelled": true, "rolledBack": rolled_back || !replaced}))
}

pub(crate) fn warning_open(app: &PhotocraftApp) -> bool {
    app.ui.find_replace.open.as_ref().is_some_and(|window| window.pending.is_some())
}

fn show_match(app: &mut PhotocraftApp, found: &Value) -> Option<CanvasMatch> {
    let layer = LayerId(found.get("layer")?.as_u64()?);
    let start = usize::try_from(found.get("start")?.as_u64()?).ok()?;
    let end = usize::try_from(found.get("end")?.as_u64()?).ok()?;
    let (session, anchor, caret) = crate::type_tool::select_find_match(app, layer, start..end)?;
    Some(CanvasMatch { session, anchor, caret, revision: app.session.active()?.revision, in_edit: false })
}

/// [`show_match`] in text-edit mode (#14670): the match becomes the selection of the user's own edit, which stays
/// open. With no match the selection stays where it was, inside the text the replacements left.
fn show_in_edit(app: &mut PhotocraftApp, edit: &crate::state::TextEdit, reply: &Value) -> Option<CanvasMatch> {
    let st = app.session.active()?;
    let LayerContent::Text(text) = &st.doc.layer(LayerId(edit.layer))?.content else { return None };
    let chars = |bytes: &Value| Some(text.text.get(..usize::try_from(bytes.as_u64()?).ok()?)?.chars().count());
    let len = text.text.chars().count();
    let (revision, found) = (st.revision, reply.get("found").filter(|found| !found.is_null()));
    let selection = match found {
        Some(found) => Some((chars(&found["start"])?, chars(&found["end"])?)),
        // Change: the caret goes after the replacement.
        None => reply.get("changed").and_then(|changed| chars(&changed["end"])).map(|end| (end, end)),
    };
    let current = app.ui.text_edit.as_mut().filter(|current| current.session == edit.session)?;
    let (anchor, caret) = selection.unwrap_or((current.anchor.min(len), current.caret.min(len)));
    (current.anchor, current.caret) = (anchor, caret);
    app.ui.type_insertion_style = None;
    found.map(|_| CanvasMatch { session: edit.session.clone(), anchor, caret, revision, in_edit: true })
}

/// Whether one of the window's text fields has the keyboard focus. The edit commands (Undo, Cut, Paste, ...) are
/// then that field's: one the field cannot take never reaches the document (#18268).
pub(crate) fn field_focused(app: &PhotocraftApp) -> bool {
    app.ui.find_replace.open.as_ref().is_some_and(|window| window.field_focused)
}

pub(crate) fn inspect(app: &PhotocraftApp) -> Option<Value> {
    // A window the next pass closes (its document is no longer active) is not reported.
    let window = app.ui.find_replace.open.as_ref().filter(|window| current(app, window))?;
    let warning = window
        .pending
        .as_ref()
        .map(|pending| json!({"layer": pending.warning.layer.0, "message": warning_message(&pending.warning), "dontShowAgain": pending.dont_show_again}));
    let end = window.end.as_ref().map(|end| json!({"message": end.message, "dontShowAgain": end.dont_show_again}));
    Some(json!({
        "id": CONTROL_ID,
        "kind": CONTROL_ID,
        "title": TITLE,
        "fields": app.ui.find_replace.fields,
        "hasMatch": has_match(app, window),
        "warning": warning,
        "endMessage": end,
        "typeEditMode": type_edit(app, window).is_some(),
    }))
}

pub(crate) fn set_field(app: &mut PhotocraftApp, key: &str, value: Value) -> Result<Value, String> {
    sync(app);
    if key == "dontShowAgain" {
        let value = value.as_bool().ok_or("`dontShowAgain` must be a boolean")?;
        let window = app.ui.find_replace.open.as_mut().ok_or("Find and Replace Text is closed")?;
        if let Some(pending) = window.pending.as_mut() {
            pending.dont_show_again = value;
        } else {
            window.end.as_mut().ok_or("there is no layer warning or end-of-search message")?.dont_show_again = value;
        }
        return Ok(Value::Null);
    }
    let window = inspect(app).ok_or("Find and Replace Text is closed")?;
    if key == "allLayers" && window["typeEditMode"] == true {
        return Err(tl!("Search All Layers is not available while editing type").into());
    }
    let mut fields = window["fields"].clone();
    let previous = fields.get_mut(key).ok_or_else(|| format!("unknown field `{key}`"))?;
    if matches!(key, "find" | "replace") && value.as_str().is_some_and(|text| text.chars().count() > FIND_REPLACE_MAX_CHARS) {
        return Err(format!("`{key}` is longer than {FIND_REPLACE_MAX_CHARS} characters"));
    }
    *previous = value;
    update_fields(app, serde_json::from_value(fields).map_err(|err| err.to_string())?);
    Ok(Value::Null)
}

pub(crate) fn command(app: &mut PhotocraftApp, action: &str) -> Result<Value, String> {
    let action = match action {
        "done" => Action::Done,
        "skip" => return answer(app, WarningChoice::Skip, true),
        "skipAll" => return answer(app, WarningChoice::SkipAll, true),
        "cancelSearch" => return answer(app, WarningChoice::Cancel, true),
        "ok" => return end_ok(app),
        "find" => Action::Find,
        "nextLayer" => Action::NextLayer,
        "change" => Action::Change,
        "changeAll" => Action::ChangeAll,
        "changeFind" => Action::ChangeFind,
        _ => return Err(format!("unknown Find and Replace Text action `{action}`")),
    };
    apply(app, action, Skips::default(), true)
}

/// A labelled text field of at most 255 characters with the edit menu on right-click (#18268, #18269). `focus` moves the focus to it with its whole
/// text selected, so typing replaces it, as does reaching it by Tab or Shift+Tab (#18267); `refocus` moves the focus
/// back to it with its text as it is. Enter submits; Escape keeps the text and goes on to close the window.
fn field(ui: &mut egui::Ui, label: &'static str, key: DocKey, buffer: &mut String, focus: bool, refocus: bool) -> EditResponse<String> {
    ui.label(label);
    let sizing = ui.is_sizing_pass();
    let focus = focus && !sizing;
    let shown = TextField::new(label, Bind::bound(buffer))
        .doc_key(key)
        .limit(FIND_REPLACE_MAX_CHARS)
        .keeps_on_escape()
        .submits()
        .select_on_focus()
        .select_all(focus)
        .show(ui);
    if focus || (refocus && !sizing) {
        let _ = focus::request(ui.ctx(), FocusTarget::Doc(key));
    }
    shown
}

/// A checkbox a click toggles. Space on the focused box leaves it as it is, as in the reference (#18267).
fn checkbox(ui: &mut egui::Ui, value: &mut bool, label: &str) -> egui::Id {
    let before = *value;
    let response = ui.checkbox(value, label);
    let space =
        ui.input(|i| !i.pointer.any_click() && i.raw.events.iter().any(|event| matches!(event, egui::Event::Key { key: egui::Key::Space, pressed: true, .. })));
    if *value != before && response.has_focus() && space {
        *value = before;
    }
    response.id
}

pub(crate) fn escape(app: &mut PhotocraftApp, ctx: &egui::Context) -> bool {
    if app.ui.find_replace.open.is_some()
        && app.discard.is_none()
        && app.framework.dialogs.stack().top().is_none()
        && !crate::prefs_ui::shortcuts_open(app)
        && !egui::Popup::is_any_open(ctx)
        && crate::window_keys::take_escape(ctx)
    {
        if warning_open(app) {
            let _ = answer(app, WarningChoice::Cancel, false);
        } else if end_open(app) {
            // The message has OK alone: Escape answers it.
            let _ = end_ok(app);
        } else {
            let _ = close(app);
        }
        return true;
    }
    false
}

pub(super) fn show(app: &mut PhotocraftApp, ctx: &egui::Context) -> Option<egui::Rect> {
    sync(app);
    let window = app.ui.find_replace.open.as_ref()?;
    let warning_was_open = window.pending.is_some();
    let end_was_open = window.end.is_some();
    let can_change = has_match(app, window);
    let editing = type_edit(app, window).is_some();
    let focus = window.focus;
    // A layer warning keeps the keyboard until it is answered.
    let refocus = window.refocus.filter(|_| !warning_was_open);
    let mut find_focused = false;
    // The checkboxes' and enabled buttons' ids, in Tab order.
    let mut stops = Vec::new();
    let mut fields = app.ui.find_replace.fields.clone();
    let mut action = None;
    let mut focused = false;
    let mut field_focused = false;
    let mut entered = None;
    // The title-bar X closes the window as Done does (#18270).
    let mut keep_open = true;
    let t = Tokens::get(ctx);
    let window = egui::Window::new(tl!(TITLE))
        .id(egui::Id::unique(CONTROL_ID))
        .order(egui::Order::Foreground)
        .collapsible(false)
        .resizable(false)
        .open(&mut keep_open)
        .default_pos(ctx.content_rect().center() - SIZE / 2.0)
        .frame(egui::Frame::window(&ctx.global_style()).fill(t.card).inner_margin(egui::Margin::same(14)));
    let response = window.show(ctx, |ui| {
        let width = (ctx.content_rect().width() - 40.0).clamp(260.0, SIZE.x - 28.0);
        ui.set_min_width(width);
        ui.horizontal_top(|ui| {
            let buttons = [tl!("Done"), tl!("Find Next"), tl!("Change"), tl!("Change All"), tl!("Change/Find")];
            let button_width = buttons.iter().map(|label| label.chars().count() as f32 * 8.0 + 16.0).fold(96.0, f32::max);
            ui.vertical(|ui| {
                ui.set_width((width - button_width - 22.0).max(155.0));
                let find = field(ui, tl!("Find What:"), FIND_FIELD, &mut fields.find, focus == Some(FocusField::Find), refocus == Some(FocusField::Find));
                let replace =
                    field(ui, tl!("Change To:"), REPLACE_FIELD, &mut fields.replace, focus == Some(FocusField::Replace), refocus == Some(FocusField::Replace));
                focused = !ui.is_sizing_pass();
                find_focused = focus::has(ui.ctx(), find.response.id);
                field_focused = [&find, &replace].iter().any(|f| focus::has(ui.ctx(), f.response.id));
                // A field keeps its text on Escape and takes that Escape; it closes the window too.
                let escaped = find.escaped || replace.escaped;
                // Enter in either field steps to the next type layer and keeps the window open; with Search All
                // Layers off it closes the window (#18261). In text-edit mode, not measured, Enter in Find What finds
                // and Enter in Change To closes, as before.
                let submitted = if find.submitted {
                    Some(FocusField::Find)
                } else if replace.submitted {
                    Some(FocusField::Replace)
                } else {
                    None
                };
                if editing && submitted == Some(FocusField::Find) && !fields.find.is_empty() {
                    action = Some(Action::Find);
                } else if escaped || (submitted.is_some() && (editing || !fields.all_layers)) {
                    action = Some(Action::Done);
                } else if submitted.is_some() && !fields.find.is_empty() {
                    action = Some(Action::NextLayer);
                    entered = submitted;
                }
                ui.add_space(8.0);
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        if editing {
                            // Text-edit mode searches the edited layer alone: greyed and unticked (#14670).
                            ui.add_enabled(false, egui::Checkbox::new(&mut false, tl!("Search All Layers")));
                        } else {
                            stops.push(checkbox(ui, &mut fields.all_layers, tl!("Search All Layers")));
                        }
                        stops.push(checkbox(ui, &mut fields.forward, tl!("Forward")));
                    });
                    ui.vertical(|ui| {
                        stops.push(checkbox(ui, &mut fields.case_sensitive, tl!("Case Sensitive")));
                        stops.push(checkbox(ui, &mut fields.whole_word, tl!("Whole Word Only")));
                        stops.push(checkbox(ui, &mut fields.ignore_accents, tl!("Ignore Accents")));
                    });
                });
            });
            ui.add_space(12.0);
            ui.vertical(|ui| {
                // The framework's buttons: Enter and Space press a focused one (#18267).
                let done = Button::new(buttons[0]).least_width(LeastWidth::DialogSideButton).show(ui);
                if clicked(&done) {
                    action = Some(Action::Done);
                }
                stops.push(done.id);
                ui.add_space(8.0);
                for (button, label) in [Action::Find, Action::Change, Action::ChangeAll, Action::ChangeFind].into_iter().zip(buttons.into_iter().skip(1)) {
                    let enabled = !fields.find.is_empty() && (!button.needs_match() || (can_change && app.ui.find_replace.fields.same_search(&fields)));
                    let response = Button::new(label).least_width(LeastWidth::DialogSideButton).enabled(enabled).show(ui);
                    if enabled {
                        stops.push(response.id);
                    }
                    if clicked(&response) {
                        action = Some(button);
                    }
                }
            });
        });
    });
    if !keep_open && action.is_none() {
        action = Some(Action::Done);
    }
    if let Some(window) = app.ui.find_replace.open.as_mut() {
        if focused {
            window.focus = None;
            if refocus.is_some() {
                window.refocus = None;
            }
        }
        window.field_focused = field_focused;
        if !warning_was_open && !stops.is_empty() {
            wrap_tab(ctx, window, &stops, field_focused, find_focused);
        }
    }
    update_fields(app, fields);
    if let Some(action) = action
        && let Err(error) = apply(app, action, Skips::default(), false)
    {
        app.ui.status = error;
        app.ui.status_error = true;
    }
    if let Some(field) = entered
        && let Some(window) = app.ui.find_replace.open.as_mut()
    {
        window.refocus = Some(field);
        ctx.request_repaint();
    }
    show_warning(app, ctx, warning_was_open).or_else(|| show_end(app, ctx, end_was_open)).or_else(|| response.map(|r| r.response.rect))
}

/// Tab on the last stop and Shift+Tab on the first move egui's focus out of the window's stops, onto the title-bar X
/// or another panel. The text fields take the Tab key itself, so the move is seen after it happened: the focus goes
/// on to the other end instead, Find What with its text selected as a Tab gives it (#18267). A click that moves the
/// focus elsewhere is left alone.
fn wrap_tab(ctx: &egui::Context, window: &mut Open, stops: &[egui::Id], field_focused: bool, find_focused: bool) {
    let now = ctx.memory(|memory| memory.focused());
    let last = stops.last().copied();
    // Focus that went into a popup over the window (a field's edit menu, #18268) is no Tab out: the popup gives it back
    // to the field when a pick or Escape closes it. `any_open` reads last pass's layers; `focus_came_with_open` covers
    // the pass a menu first shows with its row focused.
    let in_popup = overlay::any_open(ctx, OpenFilter::Keys) || focus::focus_came_with_open(ctx);
    let left = !field_focused && !in_popup && now.is_some_and(|id| !stops.contains(&id)) && !ctx.input(|i| i.pointer.any_pressed() || i.pointer.any_click());
    let mut now_end = if find_focused {
        Some(TabEnd::First)
    } else if now.is_some() && now == last {
        Some(TabEnd::Last)
    } else {
        None
    };
    if left {
        match window.tab_end {
            Some(TabEnd::Last) => {
                window.focus = Some(FocusField::Find);
                ctx.request_repaint();
            }
            Some(TabEnd::First) => {
                if let Some(last) = last {
                    ctx.memory_mut(|memory| memory.request_focus(last));
                    now_end = Some(TabEnd::Last);
                }
            }
            None => {}
        }
    }
    window.tab_end = now_end;
}

fn show_warning(app: &mut PhotocraftApp, ctx: &egui::Context, accepts_submit: bool) -> Option<egui::Rect> {
    let pending = app.ui.find_replace.open.as_mut()?.pending.as_mut()?;
    let message = warning_message(&pending.warning);
    let id = egui::Id::unique((CONTROL_ID, "layer-warning"));
    let t = Tokens::get(ctx);
    let mut choice = None;
    let frame = egui::Frame::popup(&ctx.global_style()).fill(t.card).inner_margin(egui::Margin::same(14));
    let warning = egui::Modal::new(id).frame(frame).show(ctx, |ui| {
        ui.set_width((ctx.content_rect().width() - 40.0).clamp(260.0, 388.0));
        ui.horizontal_top(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::hover());
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "⚠", egui::FontId::proportional(20.0), t.warning);
            ui.add(egui::Label::new(message).wrap());
        });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui.add_sized([82.0, 24.0], egui::Button::new(tl!("Skip"))).clicked() {
                choice = Some(WarningChoice::Skip);
            }
            if ui.add_sized([82.0, 24.0], egui::Button::new(tl!("Cancel"))).clicked() {
                choice = Some(WarningChoice::Cancel);
            }
            if ui.add_sized([82.0, 24.0], egui::Button::new(tl!("Skip All"))).clicked() {
                choice = Some(WarningChoice::SkipAll);
            }
        });
        ui.add_space(8.0);
        ui.checkbox(&mut pending.dont_show_again, tl!("Don't show again"));
    });
    if accepts_submit && choice.is_none() && warning.is_top_modal && !warning.any_popup_open {
        use craft::ui::runtime::keys::{Intent, with_window_intents};
        let rtl = crate::i18n::current().dir() == crate::i18n::Dir::Rtl;
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) || with_window_intents(ctx, rtl, |intents| intents.take(Intent::Submit)) {
            choice = Some(WarningChoice::Skip);
        }
    }
    if let Some(choice) = choice
        && let Err(error) = answer(app, choice, false)
    {
        app.ui.status = error;
        app.ui.status_error = true;
    }
    Some(warning.response.rect)
}

/// The end-of-search message (#14665): an info icon and the text, "Don't show again" at the bottom left, OK.
fn show_end(app: &mut PhotocraftApp, ctx: &egui::Context, accepts_submit: bool) -> Option<egui::Rect> {
    let end = app.ui.find_replace.open.as_mut()?.end.as_mut()?;
    let id = egui::Id::unique((CONTROL_ID, "end-message"));
    let t = Tokens::get(ctx);
    let mut ok = false;
    let frame = egui::Frame::popup(&ctx.global_style()).fill(t.card).inner_margin(egui::Margin::same(14));
    let shown = egui::Modal::new(id).frame(frame).show(ctx, |ui| {
        ui.set_width((ctx.content_rect().width() - 40.0).clamp(220.0, 255.0));
        ui.horizontal_top(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::hover());
            ui.painter().circle_stroke(rect.center(), 11.0, egui::Stroke::new(2.0, t.accent));
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "i", egui::FontId::proportional(16.0), t.accent);
            ui.add(egui::Label::new(end.message.as_str()).wrap());
        });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.checkbox(&mut end.dont_show_again, tl!("Don't show again"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ok = ui.add_sized([82.0, 24.0], egui::Button::new(tl!("OK"))).clicked();
            });
        });
    });
    if accepts_submit && !ok && shown.is_top_modal && !shown.any_popup_open {
        use craft::ui::runtime::keys::{Intent, with_window_intents};
        let rtl = crate::i18n::current().dir() == crate::i18n::Dir::Rtl;
        ok = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) || with_window_intents(ctx, rtl, |intents| intents.take(Intent::Submit));
    }
    let rect = shown.response.rect;
    if ok && let Err(error) = end_ok(app) {
        app.ui.status = error;
        app.ui.status_error = true;
    }
    Some(rect)
}

#[cfg(test)]
#[path = "find_replace_end_prompt_tests.rs"]
mod end_prompt_tests;

#[cfg(test)]
#[path = "find_replace_dont_show_again_tests.rs"]
mod dont_show_again_tests;

#[cfg(test)]
#[path = "find_replace_dialog_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "find_replace_cancel_session_tests.rs"]
mod cancel_session_tests;

#[cfg(test)]
#[path = "find_replace_edit_mode_tests.rs"]
mod edit_mode_tests;

#[cfg(test)]
#[path = "find_replace_enter_key_tests.rs"]
mod enter_key_tests;

#[cfg(test)]
#[path = "find_replace_tab_order_tests.rs"]
mod tab_order_tests;

#[cfg(test)]
#[path = "find_replace_title_bar_x_tests.rs"]
mod title_bar_x_tests;

#[cfg(test)]
#[path = "find_replace_multi_selection_tests.rs"]
mod multi_selection_tests;

#[cfg(test)]
#[path = "find_replace_remember_tests.rs"]
mod remember_tests;

#[cfg(test)]
#[path = "find_replace_field_length_tests.rs"]
mod field_length_tests;
