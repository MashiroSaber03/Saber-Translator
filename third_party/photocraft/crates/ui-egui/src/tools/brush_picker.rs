//! Photoshop's Brush Preset picker host. The framework's `BrushPresetPicker` draws the popover and the closed field;
//! this file gives it the app's rows, brush values and gear rows and maps what it reports back to the engine.
//!
//! Two places show the same picker through one build path ([`PickerInput`]): the canvas, where a right-click opens
//! it at a point ([`show_at`], opened by [`open`]), and the options bar, where the closed field opens it
//! ([`show_field`]). Every brush edit is a journaled `tools.setBrush` command, one per gesture.

use std::sync::Arc;

use craft::behavior::EditEvents;
use craft::draw::ui::brush_presets::{
    BrushCardPart, BrushCardParts, BrushPick, BrushPickerSettings, BrushPickerState, BrushPickerValues, BrushPresetPicker, BrushPresetPickerOutput, GearSection,
};
use craft::draw::ui::brush_settings::TipAngle;
use craft::ui::buttons::{Button, ToggleButton};
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, MemoProps, MemoView, Outbox, Props as _, SaveKey, Show as _, TooltipSpec, Tracked, bind_tracked, tooltip};
use craft::ui::patterns::presets::PresetSource;
use craft::ui::runtime::env::Env;
use craft::ui::text::RangeAlert;
use photocraft_engine::BrushSettings;
use photocraft_engine::paint::{BrushPreset, MAX_BRUSH_SIZE, TipShape};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::brush_panel::brushes::{BrushKey, brush_source, current_key, run_picks, tip_paint};
use crate::brush_panel::commit_keyed;
use crate::state::{Tool, ToolOptions};

/// Everything one pass of the picker reads from the app, built once so the canvas popup and the bar field show the same
/// thing.
pub(crate) struct PickerInput<'a> {
    source: PresetSource<'a, BrushKey>,
    /// The presets showing the tip alone: the recent row's tiles.
    recent: PresetSource<'a, BrushKey>,
    current: Option<BrushKey>,
    values: BrushPickerValues,
    tip: &'a TipShape,
    face: BrushFace,
}

/// What the picker shows of the brush besides its tip: the head's values and the tip picture's shape.
#[derive(Clone, Copy, MemoProps)]
struct BrushFace {
    size: f32,
    hardness: f32,
    angle: f32,
    roundness: f32,
}

impl BrushFace {
    fn of(brush: &BrushSettings) -> Self {
        Self { size: brush.size, hardness: brush.hardness, angle: brush.angle, roundness: brush.roundness }
    }
}

impl<'a> PickerInput<'a> {
    /// The presets of `presets` with the card `parts`, `current` picked, and the brush's `tip` and `face`.
    fn new(presets: &'a Tracked<Arc<Vec<BrushPreset>>>, tip: &'a TipShape, face: BrushFace, current: Option<BrushKey>, parts: BrushCardParts) -> Self {
        let round = *tip == TipShape::Round;
        let values = BrushPickerValues::new(f64::from(face.size), round.then_some(f64::from(face.hardness)))
            .with_tip(TipAngle::new(f64::from(face.angle), f64::from(face.roundness)));
        Self { source: brush_source(presets, parts), recent: brush_source(presets, tip_only()), current, values, tip, face }
    }

    /// The Selection Brush's input (#16848): its head is Size and Hardness alone, with no tip widget (no angle or
    /// roundness), whatever tip the brush holds. Its field opens the compact form, without the presets.
    fn size_and_hardness(mut self) -> Self {
        self.values = BrushPickerValues::new(f64::from(self.face.size), Some(f64::from(self.face.hardness)));
        self
    }

    /// Every row's key, in list order, in the scope of `ui`.
    fn keys(&self, ui: &egui::Ui) -> Vec<BrushKey> {
        self.source.rows(ui.ctx(), &Env::of(ui)).iter().map(|r| r.key.clone()).collect()
    }

    /// The framework picker over this input and the picker's view `state`.
    pub(crate) fn picker<'p>(&'p mut self, state: Bind<'p, BrushPickerState<BrushKey>>) -> BrushPresetPicker<'p, BrushKey> {
        BrushPresetPicker::new(tl!("Brush Preset"), Bind::bound(&mut self.current), &self.source, state, self.values)
            .max_diameter(f64::from(MAX_BRUSH_SIZE))
            .import()
            .gear_rows(gear_rows)
            .resizable(SaveKey::new("photocraft.brush_picker"))
            .tip(tip_paint(self.tip, (self.face.hardness, self.face.angle, self.face.roundness)))
            .recent_source(&self.recent)
    }
}

/// The card parts of the recent row's tiles: the tip alone, whatever the presets below show.
fn tip_only() -> BrushCardParts {
    BrushCardParts::ALL.set(BrushCardPart::Name, false).set(BrushCardPart::Stroke, false)
}

/// Notes the current preset in the picker's recent row, once per frame, so a preset chosen anywhere (the picker, the
/// Brushes panel, a key, the control channel) joins it; a deleted preset leaves it. The state is written only when it
/// changes, so the picker's views replay at rest.
pub(crate) fn note_recent(app: &mut PhotocraftApp) {
    let tools = &app.session.tools;
    let current = current_key(tools);
    let exists = |key: &BrushKey| matches!(key, BrushKey::Preset(name) if tools.presets.iter().any(|p| &p.name == name));
    let mut state = (*app.ui.brush_picker_state).clone();
    if state.note_recent(current.as_ref(), exists) {
        *app.ui.brush_picker_state = state;
    }
}

/// The compact form's own rows under the picker's head, for the Background Eraser (#11910), the Color Replacement
/// tool (#11931) and Quick Selection (#12928): the brush and the tool's "Tolerance:" control (Quick Selection has none)
/// they edit, the brush as it was before the pass, the
/// coalesce key of an edit and a value typed out of range.
struct CompactRows {
    tool: Tool,
    before: BrushSettings,
    brush: BrushSettings,
    tolerance: Option<String>,
    key: Option<String>,
    out_of_range: Option<RangeAlert>,
}

impl CompactRows {
    fn new(tool: Tool, brush: &BrushSettings, tolerance: Option<&String>) -> Self {
        Self { tool, before: brush.clone(), brush: brush.clone(), tolerance: tolerance.cloned(), key: None, out_of_range: None }
    }

    /// Draws the tool's rows.
    fn show(&mut self, ui: &mut egui::Ui) {
        match (self.tool, &mut self.tolerance) {
            (Tool::ColorReplacement, Some(tolerance)) => {
                let out = crate::bg_eraser_popup::color_replacement_rows(ui, &mut self.brush, tolerance);
                (self.key, self.out_of_range) = (out.key, out.out_of_range);
            }
            (_, Some(tolerance)) => self.key = crate::bg_eraser_popup::rows(ui, &mut self.brush, tolerance),
            (_, None) => {
                let out = crate::bg_eraser_popup::quick_selection_rows(ui, &mut self.brush);
                (self.key, self.out_of_range) = (out.key, out.out_of_range);
            }
        }
    }

    /// Commits what the rows edited: the brush as one `tools.setBrush` per gesture, the tool's "Tolerance:" control,
    /// and the range alert of a value typed out of range.
    fn apply(self, app: &mut PhotocraftApp, ui: &egui::Ui) {
        commit_keyed(app, &self.before, &self.brush, self.key);
        if let (Some(stored), Some(tolerance)) = (tolerance_control(app, self.tool), self.tolerance)
            && *stored != tolerance
        {
            *stored = tolerance;
        }
        if let Some(alert) = &self.out_of_range {
            crate::tools::option_cells::range_alert(app, ui, alert);
        }
    }
}

/// The "Tolerance:" pen control of `tool`'s compact popup, a tool option; `None` for a tool without the compact form.
fn tolerance_control(app: &mut PhotocraftApp, tool: Tool) -> Option<&mut String> {
    match tool {
        Tool::BackgroundEraser => Some(&mut app.ui.tool_options.bg_tolerance_control),
        Tool::ColorReplacement => Some(&mut app.ui.tool_options.cr_tolerance_control),
        _ => None,
    }
}

/// The inputs of `tool`'s compact rows (the tool, its `brush` and its "Tolerance:" control in `options`, which Quick
/// Selection has none of); `None` for a tool without the compact form.
fn compact_input<'a>(tool: Tool, brush: &'a Tracked<BrushSettings>, options: &'a ToolOptions) -> Option<CompactInput<'a>> {
    let tolerance = match tool {
        Tool::BackgroundEraser => Some(&options.bg_tolerance_control),
        Tool::ColorReplacement => Some(&options.cr_tolerance_control),
        Tool::QuickSelection => None,
        _ => return None,
    };
    Some((tool, brush, tolerance))
}

/// What [`compact_input`] gives a compact form's rows: the tool, its brush and its "Tolerance:" control, if it has one.
type CompactInput<'a> = (Tool, &'a Tracked<BrushSettings>, Option<&'a String>);

/// Sends each event of a head edit as a `tools.setBrush`; the events of one gesture share the coalesce key, so the
/// gesture is one command.
fn commit_edits<T>(app: &mut PhotocraftApp, events: &EditEvents<T>, set: impl Fn(&mut BrushSettings, &T)) {
    for event in events.iter() {
        let Some(value) = event.landed() else { continue };
        let before = (*app.session.tools.brush).clone();
        let mut after = before.clone();
        set(&mut after, value);
        // A `Set` has no key and is its own command.
        commit_keyed(app, &before, &after, crate::history_keys::coalesce("brush", event));
    }
}

/// Runs what the picker reported: the head's edits, Escape's revert, the range alert for a Size or Hardness typed out
/// of range (the picker stays open under it, #11817), the saved view and the picks. `keys` are every row's key in list
/// order (a reorder pick is placed by them); `ui` words the alert's range.
pub(crate) fn apply(app: &mut PhotocraftApp, ui: &egui::Ui, keys: &[BrushKey], out: BrushPresetPickerOutput<BrushKey>) {
    commit_edits(app, &out.diameter, |b, v| b.size = *v as f32);
    commit_edits(app, &out.hardness, |b, v| b.hardness = *v as f32);
    commit_edits(app, &out.tip, |b, v| {
        b.angle = v.degrees as f32;
        b.roundness = v.roundness as f32;
    });
    if let Some(back) = out.reverted {
        let now = (*app.session.tools.brush).clone();
        let mut after = now.clone();
        after.size = back.diameter as f32;
        if let Some(h) = back.hardness {
            after.hardness = h as f32;
        }
        if let Some(tip) = back.tip {
            after.angle = tip.degrees as f32;
            after.roundness = tip.roundness as f32;
        }
        // One command and no history step: `tools.setBrush` without a coalesce key is a tool setting.
        commit_keyed(app, &now, &after, None);
    }
    if let Some(alert) = &out.out_of_range {
        crate::tools::option_cells::range_alert(app, ui, alert);
    }
    if let Some(settings) = &out.settings {
        save(app, settings);
    }
    for pick in out.picks {
        match pick {
            BrushPick::OpenSettings => open_settings(app, ui.ctx()),
            other => run_picks(app, vec![other], keys),
        }
    }
}

/// The picker at the point `app.ui.brush_picker` holds (a right-click on the canvas), while it is open. A tool without
/// a picker closes it. The Background Eraser, the Color Replacement tool and Quick Selection show the compact form with
/// their own rows under the head. A memoized view: it runs when the presets, the brush's tip or face, the current
/// preset, the picker's state or the compact rows' inputs change, or when input reaches its popover.
pub(crate) fn show_at(ui: &mut egui::Ui, app: &mut PhotocraftApp) {
    let Some(at) = app.ui.brush_picker else { return };
    if !crate::paint_mouse::has_brush_picker(app.ui.tool) {
        close(app);
        return;
    }
    let mut sent = Vec::new();
    let tools = &app.session.tools;
    let props = CanvasProps {
        presets: &tools.presets,
        tip: &tools.brush.tip,
        face: BrushFace::of(&tools.brush),
        current: current_key(tools),
        state: &mut app.ui.brush_picker_state,
        at,
        compact: compact_input(app.ui.tool, &tools.brush, &app.ui.tool_options),
        out: Outbox::new(&mut sent),
    };
    let _ = MemoView::new("brush-preset-canvas", props, canvas_view).show(ui);
    for CanvasEvent { out, keys, compact, closed } in sent {
        apply(app, ui, &keys, out);
        if let Some(rows) = compact {
            rows.apply(app, ui);
        }
        if closed {
            close(app);
        }
    }
}

/// Every input of the canvas picker: the presets, what it shows of the brush, the picker's view state, the point it
/// opens at and, for a tool with the compact form, the tool and the brush and tolerance its rows edit.
#[derive(MemoProps)]
struct CanvasProps<'a> {
    presets: &'a Tracked<Arc<Vec<BrushPreset>>>,
    tip: &'a Tracked<TipShape>,
    face: BrushFace,
    current: Option<BrushKey>,
    state: &'a mut Tracked<BrushPickerState<BrushKey>>,
    at: [f32; 2],
    compact: Option<CompactInput<'a>>,
    out: Outbox<'a, CanvasEvent>,
}

/// What a run of the canvas picker reports: the picker's output with every row's key when it holds picks, the
/// compact rows as the run left them, and whether the picker closed.
struct CanvasEvent {
    out: BrushPresetPickerOutput<BrushKey>,
    keys: Vec<BrushKey>,
    compact: Option<CompactRows>,
    closed: bool,
}

/// The canvas picker's view.
fn canvas_view(props: &mut CanvasProps<'_>, ui: &mut egui::Ui) {
    let mut open = true;
    let mut compact = props.compact.map(|(tool, brush, tolerance)| CompactRows::new(tool, brush, tolerance));
    let mut input = PickerInput::new(props.presets, props.tip, props.face, props.current.clone(), props.state.parts);
    let picker = input.picker(bind_tracked!(props.state)).open_at(egui::pos2(props.at[0], props.at[1]), Bind::bound(&mut open));
    let out = with_rows(picker, compact.as_mut()).show(ui);
    let keys = if out.picks.is_empty() { Vec::new() } else { input.keys(ui) };
    // The popover writes its binding when it closes. Its output reports it closed in a run that shows no layer (the
    // view's measuring run) too, so that is no close.
    let closed = !open;
    props.out.send(CanvasEvent { out, keys, compact, closed });
}

/// `picker` in its compact form with `rows` under the head, or as it is without them.
fn with_rows<'p>(picker: BrushPresetPicker<'p, BrushKey>, rows: Option<&'p mut CompactRows>) -> BrushPresetPicker<'p, BrushKey> {
    match rows {
        Some(rows) => picker.compact(true).rows(|ui| rows.show(ui)),
        None => picker,
    }
}

/// Every input of the options bar's picker field: the presets, what it shows of the brush (its tip and face), the
/// picker's view state and, for the Color Replacement tool and Quick Selection, the tool and the brush and tolerance its compact rows edit.
#[derive(MemoProps)]
struct FieldProps<'a> {
    presets: &'a Tracked<Arc<Vec<BrushPreset>>>,
    tip: &'a Tracked<TipShape>,
    face: BrushFace,
    current: Option<BrushKey>,
    enabled: bool,
    clone_stamp: bool,
    /// The Selection Brush's field: the compact form with Size and Hardness only (#16848).
    size_and_hardness: bool,
    state: &'a mut Tracked<BrushPickerState<BrushKey>>,
    compact: Option<CompactInput<'a>>,
    out: Outbox<'a, FieldEvent>,
}

/// What a run of the picker field reports: the picker's output, with every row's key when it holds picks, and the
/// compact rows as the run left them.
struct FieldEvent(BrushPresetPickerOutput<BrushKey>, Vec<BrushKey>, Option<CompactRows>);

/// The closed picker field of the options bar, which opens the popover. `enabled` is false for the Eraser in Block
/// mode, which paints with no brush. The Color Replacement tool's field opens the compact form, the same popup as its
/// canvas right-click (#11931), and so does Quick Selection's (#12928); the Selection Brush's opens it with Size and
/// Hardness alone (#16848). A memoized view: it runs when the presets, the brush's tip or face, the current preset,
/// the picker's state or the compact rows' inputs change, while its popover is open, or when input reaches it.
pub(crate) fn show_field(ui: &mut egui::Ui, app: &mut PhotocraftApp, enabled: bool) {
    let mut sent = Vec::new();
    let tools = &app.session.tools;
    let props = FieldProps {
        presets: &tools.presets,
        tip: &tools.brush.tip,
        face: BrushFace::of(&tools.brush),
        current: current_key(tools),
        enabled,
        clone_stamp: app.ui.tool == Tool::CloneStamp,
        size_and_hardness: app.ui.tool == Tool::SelectionBrush,
        state: &mut app.ui.brush_picker_state,
        compact: compact_input(app.ui.tool, &tools.brush, &app.ui.tool_options),
        out: Outbox::new(&mut sent),
    };
    let _ = MemoView::new("brush-preset-field", props, field_view).show(ui);
    for FieldEvent(out, keys, compact) in sent {
        apply(app, ui, &keys, out);
        if let Some(rows) = compact {
            rows.apply(app, ui);
        }
    }
}

/// The picker field's view.
fn field_view(props: &mut FieldProps<'_>, ui: &mut egui::Ui) {
    let mut compact = props.compact.map(|(tool, brush, tolerance)| CompactRows::new(tool, brush, tolerance));
    let mut input = PickerInput::new(props.presets, props.tip, props.face, props.current.clone(), props.state.parts);
    if props.size_and_hardness {
        input = input.size_and_hardness();
    }
    let picker = input.picker(bind_tracked!(props.state)).enabled(props.enabled);
    let picker = if props.size_and_hardness { picker.compact(true) } else { picker };
    let out = with_rows(picker, compact.as_mut()).show(ui);
    if props.clone_stamp && !out.open {
        let face = &out.response;
        let at = face.hover_pos().or_else(|| face.has_focus().then(|| face.rect.center()));
        // The picker already owns a tooltip stage for its response id.
        let tip_id = face.id.with("clone-stamp-tip");
        tooltip::at_pointer(ui, tip_id, Some(&TooltipSpec::new(tl!("Open the Brush Preset picker")).into()), at, face.is_pointer_button_down_on());
    }
    let keys = if out.picks.is_empty() { Vec::new() } else { input.keys(ui) };
    props.out.send(FieldEvent(out, keys, compact));
}

#[cfg(test)]
/// Where the canvas picker is open, in screen points; `None` while it is closed.
pub(crate) fn opened_at(app: &PhotocraftApp) -> Option<egui::Pos2> {
    app.ui.brush_picker.map(|at| egui::pos2(at[0], at[1]))
}

/// Opens the canvas picker at `at`. The framework popover closes itself on an outside press and keeps its own opening
/// baseline for Escape.
pub(crate) fn open(app: &mut PhotocraftApp, at: [f32; 2]) {
    app.ui.brush_picker = Some(at);
}

/// Closes the canvas picker. A hold of its recent row ends, so a brush picked there takes its place in the row.
pub(crate) fn close(app: &mut PhotocraftApp) {
    app.ui.brush_picker = None;
    let mut state = (*app.ui.brush_picker_state).clone();
    if state.release_recent() {
        *app.ui.brush_picker_state = state;
    }
}

/// PhotoCraft's view before the user changes it: name and stroke shown, tip hidden, search bar on, scale 1.
fn default_settings() -> BrushPickerSettings {
    BrushPickerSettings::new(BrushCardParts::ALL.set(BrushCardPart::Tip, false), 1.0)
}

/// Restores the picker's remembered view at launch. A missing or malformed key keeps PhotoCraft's default; the
/// framework clamps the scale and turns the parts on when none is.
pub fn restore(app: &mut PhotocraftApp) {
    let mut saved = app.session.prefs().brush_picker.clone();
    if saved.is_null() {
        app.ui.brush_picker_state.restore(&default_settings());
        return;
    }
    crate::tool_memory::upgrade_picker_view(&mut saved);
    let mut merged = serde_json::to_value(default_settings()).unwrap_or(Value::Null);
    if let (Some(base), Some(over)) = (merged.as_object_mut(), saved.as_object()) {
        for (k, v) in over {
            base.insert(k.clone(), v.clone());
        }
    }
    let settings = serde_json::from_value::<BrushPickerSettings>(merged).unwrap_or_else(|_| default_settings());
    app.ui.brush_picker_state.restore(&settings);
}

/// Remembers the picker's view in the preferences when it differs from what is stored.
fn save(app: &mut PhotocraftApp, settings: &BrushPickerSettings) {
    let Ok(now) = serde_json::to_value(settings) else { return };
    if app.session.prefs().brush_picker != now {
        app.session.prefs.edit(|p| p.brush_picker = now);
    }
}

/// A row of the gear menu whose function the app does not have yet: disabled, with the reason as its tooltip. `checked`
/// makes it a check box.
fn pending_row(ui: &mut egui::Ui, label: &str, checked: Option<bool>) {
    let reason = tl!("Not available yet");
    match checked {
        Some(on) => {
            Checkbox::new(Bind::given(on)).label(tl!(label).to_owned()).enabled(false).tooltip(reason).show(ui);
        }
        None => {
            Button::new(tl!(label).to_owned()).enabled(false).tooltip(reason).show(ui);
        }
    }
}

/// The app's rows of the picker's gear menu, by section.
fn gear_rows(ui: &mut egui::Ui, section: GearSection) {
    match section {
        GearSection::Create => pending_row(ui, "New Brush Group…", None),
        GearSection::Parts => pending_row(ui, "Show Additional Preset Info", Some(true)),
        GearSection::Library => {
            pending_row(ui, "Append Default Brushes…", None);
            pending_row(ui, "Export Selected Brushes…", None);
        }
        GearSection::End => {
            pending_row(ui, "Get More Brushes…", None);
            pending_row(ui, "Converted Legacy Tool Presets", None);
            pending_row(ui, "Legacy Brushes", None);
        }
        _ => {}
    }
}

/// Shows the Brush Settings panel on its settings tab (what F5 does when it is hidden).
pub fn open_settings(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if crate::panel_docking::is_shown(app, "brushSettings") {
        // The panel is already showing; there is no tab to switch.
        return;
    }
    if let Err(e) = crate::menus::invoke(app, ctx, "window.panel.brushSettings", json!({})) {
        app.ui.status = e;
    }
}

/// The options-bar button beside the brush field that shows and hides Brush Settings (F5).
pub(crate) fn settings_toggle(ui: &mut egui::Ui, app: &mut PhotocraftApp) {
    panel_toggle(ui, app, PanelToggle::BrushSettings);
}

/// Healing's button beside the brush field runs the existing Window > Clone Source command.
pub(crate) fn clone_source_toggle(ui: &mut egui::Ui, app: &mut PhotocraftApp) {
    panel_toggle(ui, app, PanelToggle::CloneSource);
}

/// Which existing panel the options-bar button controls.
#[derive(Clone, Copy)]
enum PanelToggle {
    BrushSettings,
    CloneSource,
}

fn panel_toggle(ui: &mut egui::Ui, app: &mut PhotocraftApp, panel: PanelToggle) {
    let (key, id, command) = match panel {
        PanelToggle::BrushSettings => ("brush-settings-toggle", "brushSettings", "window.panel.brushSettings"),
        PanelToggle::CloneSource => ("clone-source-toggle", "cloneSource", "window.panel.cloneSource"),
    };
    let mut toggled = Vec::new();
    let props = ToggleProps {
        clone_source: matches!(panel, PanelToggle::CloneSource),
        shown: crate::panel_docking::is_shown(app, id),
        toggled: Outbox::new(&mut toggled),
    };
    let _ = MemoView::new(key, props, toggle_view).show(ui);
    if !toggled.is_empty()
        && let Err(e) = crate::menus::invoke(app, ui.ctx(), command, json!({}))
    {
        app.ui.status = e;
    }
}

/// Every input of a panel toggle.
#[derive(MemoProps)]
struct ToggleProps<'a> {
    clone_source: bool,
    shown: bool,
    toggled: Outbox<'a, ()>,
}

/// The panel toggle's view; only its panel kind and open state invalidate an idle replay.
fn toggle_view(props: &mut ToggleProps<'_>, ui: &mut egui::Ui) {
    let (label, tip, icon) = if props.clone_source {
        (tl!("Toggle the Clone Source panel"), tl!("Toggle the Clone Source panel"), "sampler")
    } else {
        (tl!("Toggle the Brush Settings panel"), tl!("Toggle the Brush Settings panel  (F5)"), "adjustments")
    };
    let mut on = props.shown;
    ToggleButton::new(label, Bind::bound(&mut on)).icon(craft::behavior::IconId::new(icon)).icon_only().tooltip(tip).show(ui);
    if on != props.shown {
        props.toggled.send(());
    }
}

#[cfg(test)]
#[path = "../brush_picker_gear_menu_tests.rs"]
mod gear_menu_tests;

#[cfg(test)]
#[path = "../brush_picker_recent_tests.rs"]
mod recent_tests;

#[cfg(test)]
#[path = "../brush_picker_range_alert_tests.rs"]
mod range_alert_tests;

#[cfg(test)]
#[path = "../color_replacement_brush_popup_tests.rs"]
mod color_replacement_popup_tests;

#[cfg(test)]
#[path = "../quick_selection_brush_picker_tests.rs"]
mod quick_selection_brush_picker_tests;
