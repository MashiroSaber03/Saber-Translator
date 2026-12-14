//! Painting symmetry on the framework: the menu, the Radial and Mandala Segment Count dialogs, the guides, the
//! transform session and its tool.
use crate::{PhotocraftApp, state::Tool};
use craft::behavior::kurbo::{Point, Size};
use craft::draw::ui::symmetry::{
    Symmetry, SymmetryChoice, SymmetryCommand, SymmetryEvent, SymmetryHandles, SymmetryMenu, SymmetryMode as FwMode, SymmetryOverlay, SymmetryPathRow,
    SymmetryTool, SymmetryTransform, SymmetryWords,
};
use craft::ui::contract::{Bind, Show as _};
use craft::ui::dialog::DialogId;
use craft::ui::display::{Divider, Shade, Text};
use craft::ui::patterns::form_dialogs::{DialogFields, Param, ParamDialog, ParamKind, ParamLayout, ParamResult};
use craft::ui::runtime::env::Env;
use craft::ui::value_drag::SliderScale;
use photocraft_doc::Document;
use photocraft_paint::symmetry::{PresetSymmetry, SymmetryMode};
use serde::{Serialize, Serializer, ser::SerializeStruct};
use serde_json::json;
use std::sync::Arc;

/// An open Transform Symmetry: the framework session, and what ties it to the document and tool it began on.
#[derive(Clone, Debug)]
pub struct Transform {
    session: SymmetryTransform,
    document: usize,
    tool: Tool,
    source: Arc<Document>,
}

impl PartialEq for Transform {
    fn eq(&self, other: &Self) -> bool {
        self.session.original() == other.session.original()
            && self.session.preview() == other.session.preview()
            && self.document == other.document
            && self.tool == other.tool
            && Arc::ptr_eq(&self.source, &other.source)
    }
}

impl Serialize for Transform {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut s = serializer.serialize_struct("Transform", 4)?;
        s.serialize_field("original", &from_framework(self.session.original()))?;
        s.serialize_field("preview", &from_framework(self.session.preview()))?;
        s.serialize_field("document", &self.document)?;
        s.serialize_field("tool", &self.tool)?;
        s.end()
    }
}

fn mode_to_framework(mode: SymmetryMode) -> FwMode {
    match mode {
        SymmetryMode::Vertical => FwMode::Vertical,
        SymmetryMode::Horizontal => FwMode::Horizontal,
        SymmetryMode::Dual => FwMode::Dual,
        SymmetryMode::Diagonal => FwMode::Diagonal,
        SymmetryMode::Radial => FwMode::Radial,
        SymmetryMode::Mandala => FwMode::Mandala,
    }
}

fn mode_from_framework(mode: FwMode) -> Option<SymmetryMode> {
    match mode {
        FwMode::Vertical => Some(SymmetryMode::Vertical),
        FwMode::Horizontal => Some(SymmetryMode::Horizontal),
        FwMode::Dual => Some(SymmetryMode::Dual),
        FwMode::Diagonal => Some(SymmetryMode::Diagonal),
        FwMode::Radial => Some(SymmetryMode::Radial),
        FwMode::Mandala => Some(SymmetryMode::Mandala),
        _ => None,
    }
}

fn to_framework(p: PresetSymmetry) -> Option<Symmetry> {
    Symmetry::new(mode_to_framework(p.mode), Point::new(p.center[0], p.center[1]), p.rotation)?.with_count(p.axes)
}

fn from_framework(s: Symmetry) -> Option<PresetSymmetry> {
    PresetSymmetry::new(mode_from_framework(s.mode)?, [s.center.x, s.center.y], s.rotation)?.with_axes(s.count)
}

/// `paint.setSymmetry` params that recreate `p` exactly, with Radial's and Mandala's segment count.
fn params(p: PresetSymmetry) -> serde_json::Value {
    let mut v = json!({"mode": p.mode.id(), "center": p.center, "rotation": p.rotation});
    if p.has_axes() {
        v["axes"] = json!(p.axes);
    }
    v
}

fn preset(app: &PhotocraftApp) -> Option<PresetSymmetry> {
    app.session.active()?.symmetry.as_ref()?.preset()
}

/// Whether Transform Symmetry can open: a painting tool with a symmetry (straight or a path) and nothing else editing.
pub fn can_transform(app: &PhotocraftApp) -> bool {
    matches!(app.ui.tool, Tool::Brush | Tool::Pencil | Tool::Eraser)
        && !crate::canvas::tools::in_gesture(app)
        && app.session.active().is_some_and(|st| st.symmetry.is_some())
        && app.ui.transform.is_none()
        && app.ui.text_edit.is_none()
        && !app.dialog_open()
        && app.distort.puppet.is_none()
        && app.distort.perspective.is_none()
        && crate::jobs_ui::job_in_view(app).is_none()
}

/// The reference application's alert on the first stroke of a tool that paints without symmetry (#17385).
pub(crate) const UNSUPPORTED_TOOL_ALERT: &str = "Symmetry and Pattern Preview are not supported with this tool. The symmetry path is hidden with unsupported tools. Pattern Preview mode does not perform wrap-around with unsupported tools.";
/// Where that alert's "Don't show again" is kept, with the app's other dialog preferences.
pub(crate) const UNSUPPORTED_TOOL_PREF: &str = "symmetry.unsupportedTool";

/// Whether a stroke of `tool` warns that symmetry is not applied. Only the Mixer Brush was measured; the other tools
/// that paint without symmetry stay silent.
fn warns_unsupported(tool: Tool) -> bool {
    tool == Tool::MixerBrush
}

/// The first stroke press of a tool that cannot paint with the active symmetry, once per session: opens
/// [`UNSUPPORTED_TOOL_ALERT`] with OK and "Don't show again" and returns true, so that press paints nothing (the
/// reference's first stroke shows no paint). Later presses, or a box ticked before, paint without symmetry and say
/// nothing. An Alt press that loads the Mixer Brush is not a stroke. Reset All Warning Dialogs after a ticked box brings
/// it back in the same session.
pub(crate) fn unsupported_tool_alert(app: &mut PhotocraftApp, tool: Tool, mods: craft::keymap::Mods) -> bool {
    if !warns_unsupported(tool)
        || crate::canvas::cursor_policy::alt_loads_mixer(tool, mods)
        || (app.ui.symmetry_unsupported_warned && !crate::dialogs::alerts::restored(app, UNSUPPORTED_TOOL_PREF))
        || app.session.active().is_none_or(|st| st.symmetry.is_none())
    {
        return false;
    }
    app.ui.symmetry_unsupported_warned = true;
    crate::dialogs::alerts::alert_once(app, tl!(UNSUPPORTED_TOOL_ALERT), UNSUPPORTED_TOOL_PREF).is_some()
}

/// Opens Transform Symmetry: the Free Transform box over the active document's symmetry, with the
/// transform options bar; OK commits it as one Transform Path state (#17381).
pub fn begin(app: &mut PhotocraftApp) -> Result<(), String> {
    if !can_transform(app) {
        return Err("no painting symmetry available to transform".into());
    }
    crate::transform_tool::begin_symmetry(app)
}

/// Whether the open Free Transform box is Transform Symmetry's.
pub fn in_box(app: &PhotocraftApp) -> bool {
    app.ui.transform.as_ref().and_then(|t| t.path.as_ref()).is_some_and(|p| p.get("symmetry").is_some())
}

/// Opens the centre and rotation handles on the active document's straight symmetry, without the box.
pub fn begin_handles(app: &mut PhotocraftApp) -> Result<(), String> {
    if !can_transform(app) || preset(app).is_none() {
        return Err("no preset symmetry available to transform".into());
    }
    let original = preset(app).and_then(to_framework).ok_or("no preset symmetry")?;
    let document = app.session.active_index().ok_or("no document")?;
    let source = app.session.active().ok_or("no document")?.doc.clone();
    app.ui.symmetry_transform = Some(Transform { session: SymmetryTransform::begin(original), document, tool: app.ui.tool, source });
    Ok(())
}

/// Whether the document or its symmetry changed under the open handles (an Image Size, a stroke,
/// an Undo): their centre and turn were taken before it and would put an old symmetry back.
fn outdated(app: &PhotocraftApp, t: &Transform) -> bool {
    preset(app) != from_framework(t.session.original()) || app.session.active().is_none_or(|s| !Arc::ptr_eq(&s.doc, &t.source))
}

/// Stores the previewed symmetry as one command and closes the session. Handles the document or its
/// symmetry changed under close without storing anything.
pub fn commit(app: &mut PhotocraftApp) {
    if let Some(t) = app.ui.symmetry_transform.take()
        && !outdated(app, &t)
        && let Some(p) = from_framework(t.session.preview())
    {
        let _ = app.run("paint.setSymmetry", params(p));
    }
}

/// Drops the session; the stored symmetry stays as it was.
pub fn cancel(app: &mut PhotocraftApp) {
    app.ui.symmetry_transform = None;
}

/// Whether Transform Symmetry is open (the options bar shows its commit and cancel buttons).
pub fn is_open(app: &PhotocraftApp) -> bool {
    app.ui.symmetry_transform.is_some()
}

/// The options bar's members while the transform is open, before the bar's commit and cancel buttons.
pub fn bar_members(ui: &mut egui::Ui) {
    let words = Env::of(ui).words::<SymmetryWords>();
    Text::new(words.transform.clone()).shade(Shade::Muted).show(ui);
    Divider::vertical().show(ui);
}

fn valid(app: &PhotocraftApp, t: &Transform) -> bool {
    app.session.active_index() == Some(t.document)
        && app.ui.tool == t.tool
        && can_transform(app)
        && preset(app) == from_framework(t.session.original())
        && app.session.active().is_some_and(|s| Arc::ptr_eq(&s.doc, &t.source))
}

/// What the painting symmetry button and its menu show: the current symmetry, the paths it can follow (for the
/// button's description), whether a path is targeted in the Paths panel, whether the axis is hidden and which commands
/// are open.
#[derive(Clone, Debug, PartialEq, craft::ui::contract::MemoProps)]
pub(crate) struct MenuInput {
    current: SymmetryChoice,
    rows: Vec<SymmetryPathRow>,
    targeted: bool,
    last_used: bool,
    hidden: bool,
    can_transform: bool,
    can_set: bool,
}

/// The symmetry menu's input as the app holds it now.
pub(crate) fn menu_input(app: &PhotocraftApp, ui: &egui::Ui) -> MenuInput {
    let words = Env::of(ui).words::<SymmetryWords>();
    let current = match app.session.active().and_then(|s| s.symmetry.as_ref()) {
        None => SymmetryChoice::Off,
        Some(s) => match (s.preset(), s.path_source()) {
            (Some(p), _) => SymmetryChoice::Mode(mode_to_framework(p.mode)),
            (None, Some(key)) => SymmetryChoice::Path(key.to_owned()),
            (None, None) => SymmetryChoice::Off,
        },
    };
    let rows: Vec<SymmetryPathRow> = app
        .session
        .active()
        .map(|st| {
            crate::vector_ui::path_rows(&st.doc, st.active_layer)
                .into_iter()
                .map(|row| match row.kind {
                    crate::vector_ui::PathRow::Saved => SymmetryPathRow::new(row.name.clone(), row.name),
                    crate::vector_ui::PathRow::Work => SymmetryPathRow::new("work", words.work_path.as_str().to_owned()),
                    crate::vector_ui::PathRow::Layer => SymmetryPathRow::new("layer", row.name),
                })
                .collect()
        })
        .unwrap_or_default();
    let targeted = targeted_path(app).is_some_and(|key| rows.iter().any(|row| row.key == key));
    MenuInput {
        current,
        rows,
        targeted,
        last_used: crate::menus::is_enabled(app, "paint.symmetryLastUsed"),
        hidden: axis_hidden(app),
        can_transform: can_transform(app),
        can_set: crate::menus::is_enabled(app, "paint.setSymmetry"),
    }
}

/// The path targeted in the Paths panel, keyed as `paint.symmetryFromPath` names it ("work", "layer" or a saved
/// path's name): what Selected Path makes the symmetry.
fn targeted_path(app: &PhotocraftApp) -> Option<&str> {
    app.ui.selected_path.as_deref()
}

/// Whether the canvas leaves the active document's symmetry axis out (Hide Symmetry).
fn axis_hidden(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|st| st.symmetry_hidden)
}

/// The painting symmetry button and its menu over `input`, shown in the options bar of the painting tools. Returns
/// what the menu picked; [`pick`] runs it.
pub(crate) fn show_menu(input: &MenuInput, ui: &mut egui::Ui) -> Option<SymmetryCommand> {
    let words = Env::of(ui).words::<SymmetryWords>();
    // The reference layout: no marks, Last Used after Off, one Selected Path entry in place of a row per path, Hide
    // Symmetry last (#17378, #17379, #17380).
    SymmetryMenu::new(words.group.clone(), &input.current)
        .paths(&input.rows)
        .selection_marks(false)
        .last_used(input.last_used)
        .selected_path(input.targeted)
        .hidden(input.hidden)
        .can_transform(input.can_transform)
        .can_set(input.can_set)
        .show(ui)
        .command
}

/// Runs what the menu picked. The one place a symmetry command is mapped to the app's commands.
pub(crate) fn pick(app: &mut PhotocraftApp, ctx: &egui::Context, command: SymmetryCommand) {
    // A box still over the symmetry being replaced frames what is no longer there.
    if in_box(app) && command != SymmetryCommand::Transform {
        crate::transform_tool::cancel(app);
    }
    let result = match command {
        SymmetryCommand::Off => app.run("paint.symmetryDisable", json!({})),
        // A chosen type is placed as a New Symmetry Path state and opens in the transform box at once; Enter and
        // Escape both leave it where it was placed (#17381).
        SymmetryCommand::Mode(m) => match mode_from_framework(m) {
            Some(mode) if mode.axes_range().is_some() => {
                open_segments(app, mode);
                return;
            }
            Some(mode) => place(app, json!({"mode": mode.id()})),
            None => return,
        },
        SymmetryCommand::FromPath(key) => app.run("paint.symmetryFromPath", json!({"name": key})),
        SymmetryCommand::SelectedPath => match targeted_path(app).map(str::to_owned) {
            Some(key) => app.run("paint.symmetryFromPath", json!({"name": key})),
            None => Err("no path is targeted in the Paths panel".into()),
        },
        SymmetryCommand::LastUsed => app.run("paint.symmetryLastUsed", json!({})),
        SymmetryCommand::ToggleHidden => app.run("paint.symmetryHide", json!({})),
        SymmetryCommand::Transform => crate::menus::invoke(app, ctx, "ui.symmetryTransform", json!({})),
        _ => return,
    };
    if let Err(e) = result {
        app.ui.status = e;
    }
}

/// Places a chosen type (`paint.setSymmetry` params without `history`) as a New Symmetry Path state and opens it in
/// the transform box.
fn place(app: &mut PhotocraftApp, mut params: serde_json::Value) -> Result<serde_json::Value, String> {
    params["history"] = json!(true);
    app.run("paint.setSymmetry", params).and_then(|v| {
        if can_transform(app) {
            begin(app)?;
        }
        Ok(v)
    })
}

/// The Radial Symmetry dialog's key.
pub(crate) const RADIAL_DIALOG: &str = "paint.symmetryRadial";
/// The Mandala Symmetry dialog's key.
pub(crate) const MANDALA_DIALOG: &str = "paint.symmetryMandala";
/// The Segment Count row's key.
const SEGMENTS: &str = "segments";

/// Whether the hosted dialog with `key` is the Radial or Mandala Symmetry dialog.
pub(crate) fn owns_segments(key: &str) -> bool {
    matches!(key, RADIAL_DIALOG | MANDALA_DIALOG)
}

/// Opens the Radial Symmetry or Mandala Symmetry dialog: one "Segment Count:" row, a whole-number field over a
/// slider, Radial 2 to 12 and Mandala 3 to 10. It opens at the mode's default every time (Radial 5, Mandala 3), as
/// the reference application does: the count is not remembered. A typed count past the range becomes the closest end
/// with the range alert. OK sets the symmetry with that count; Cancel and Escape change nothing. `None` for a straight
/// mode, which has no count.
pub(crate) fn open_segments(app: &mut PhotocraftApp, mode: SymmetryMode) -> Option<DialogId> {
    let range = mode.axes_range()?;
    let (key, title) = match mode {
        SymmetryMode::Radial => (RADIAL_DIALOG, tl!("Radial Symmetry")),
        _ => (MANDALA_DIALOG, tl!("Mandala Symmetry")),
    };
    let (low, high, default) = (f64::from(*range.start()), f64::from(*range.end()), f64::from(mode.default_axes()));
    Some(crate::dialogs::params::open_param_unsaved(app, key, DialogFields::new(), json!({"mode": mode.id()}), move |fields: &mut DialogFields| {
        let row = Param::new(SEGMENTS, tl!("Segment Count:"), ParamKind::range(low, high, default, SliderScale::Linear)).decimals(0).opens_with(default);
        ParamDialog::command(key, title, vec![row]).values(Bind::bound(fields)).layout(ParamLayout::Stacked)
    }))
}

/// OK in a Segment Count dialog: places the dialog's mode with the count, as a chosen straight type is placed; an
/// engine refusal goes to the status line.
pub(crate) fn run_segments(app: &mut PhotocraftApp, _ctx: &egui::Context, result: ParamResult) {
    let mode = crate::dialogs::params::captured(app, &result.key).get("mode").cloned().unwrap_or(serde_json::Value::Null);
    let count = result.fields.int(SEGMENTS);
    let outcome = place(app, json!({"mode": mode, "axes": count}));
    crate::dialogs::alerts::report(app, outcome);
}

/// The guides and, in a session, the handles, inside the canvas body at `at`. A session whose window lost focus is
/// dropped; a second pass in the frame repeats that and applies only its own input.
pub fn canvas_controls(ui: &mut egui::Ui, app: &mut PhotocraftApp, at: egui::Rect) {
    if !ui.ctx().input(|i| i.focused) {
        cancel(app);
    }
    let words = Env::of(ui).words::<SymmetryWords>();
    let Some(st) = app.session.active() else {
        return;
    };
    let page = Size::new(f64::from(st.doc.size.width), f64::from(st.doc.size.height));
    if app.ui.symmetry_transform.as_ref().is_some_and(|t| app.session.active_index() == Some(t.document) && outdated(app, t)) {
        cancel(app);
    }
    let session = app.ui.symmetry_transform.as_ref().filter(|t| app.session.active_index() == Some(t.document)).map(|t| t.session.preview());
    if let Some(mut preview) = session {
        // An open session shows its axis and handles even while Hide Symmetry is on: the overlay draws the handles the
        // drag moves. Once it ends, the hidden axis stays hidden.
        SymmetryOverlay::new(words.group.clone(), &preview, page).editing(true).show_at(ui, at);
        let out = SymmetryHandles::new(words.center.clone(), Bind::bound(&mut preview), page).session().show_at(ui, at);
        if let Some(t) = &mut app.ui.symmetry_transform {
            for event in out.edit.events.iter() {
                t.session.apply(event);
            }
        }
        if out.apply {
            commit(app);
        } else if out.discard {
            cancel(app);
        }
    } else if let Some(symmetry) = shown_guides(app) {
        SymmetryOverlay::new(words.group.clone(), &symmetry, page).show_at(ui, at);
    }
}

/// The symmetry whose guides the canvas shows outside a Transform Symmetry session: the active document's preset while
/// a painting tool is picked and no Transform Symmetry box frames it, unless Hide Symmetry hid them (strokes still
/// mirror).
pub(crate) fn shown_guides(app: &PhotocraftApp) -> Option<Symmetry> {
    if !matches!(app.ui.tool, Tool::Brush | Tool::Pencil | Tool::Eraser) || in_box(app) || axis_hidden(app) {
        return None;
    }
    preset(app).and_then(to_framework)
}

/// The canvas tool over a session taken out of the app for the pass, while it belongs to the active document. The
/// canvas runs it ahead of the painting tool, so a press away from the handles never paints. The tool borrows the
/// session only, so the pass can take the app.
pub fn session_tool<'a>(app: &PhotocraftApp, t: &'a Transform) -> Option<SymmetryTool<'a>> {
    (app.session.active_index() == Some(t.document)).then(|| SymmetryTool::new(&t.session, valid(app, t)))
}

/// Applies what the session's tool reported: `Apply` stores the symmetry, `Discard` drops the session.
pub fn finish_tool(app: &mut PhotocraftApp, events: Vec<SymmetryEvent>) {
    for event in events {
        match event {
            SymmetryEvent::Apply(_) => commit(app),
            _ => cancel(app),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "symmetry_segment_dialog_tests.rs"]
mod segment_dialog_tests;

#[cfg(test)]
#[path = "symmetry_transform_box_tests.rs"]
mod transform_box_tests;

#[cfg(test)]
#[path = "symmetry_menu_layout_tests.rs"]
mod menu_layout_tests;

#[cfg(test)]
#[path = "symmetry_hide_tests.rs"]
mod hide_tests;
