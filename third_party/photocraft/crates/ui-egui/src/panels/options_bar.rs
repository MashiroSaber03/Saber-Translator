//! The options bar: the framework's `Bar` with the Home button, the active tool's icon and the members of the active
//! tool. The tools' own members live with their tools; this file orders them and hosts the bar's commit and cancel
//! buttons.

use std::ops::RangeInclusive;

use craft::behavior::{EditEvents, IconId, NumberCodec};
use craft::ui::bars::{Bar, BarHome, BarKind, BarOutput, BarTool};
use craft::ui::buttons::{IconButton, PopupMark, ToggleButton};
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, Entry, Gap, MemoProps, MemoView, Outbox, PopupKind, Props as _, Show as _, ShowContainer as _, Trigger};
use craft::ui::display::Divider;
use craft::ui::form::Field;
use craft::ui::layout_components::Row;
use craft::ui::menu::Menu;
use craft::ui::runtime::env::{Env, Label, UnitKind, WheelScope, with_env};
use craft::ui::text::{NumberField, RangeAlert};
use photocraft_paint::BrushSettings;

use super::{PhotocraftApp, Tool, Value, icons, json};
use crate::retouch_ui::bar::history::{BrushToggle, brush_angle, brush_toggle};
use paint::PaintMode;

pub(crate) mod fill;
mod navigate;
mod paint;
pub(crate) mod selection;
mod tool_preset_picker;

/// The right-click menu of the tool icon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Reset {
    /// Reset Tool.
    Tool,
    /// Reset All Tools.
    All,
}

impl Reset {
    /// The menu command the row runs.
    fn command(self) -> &'static str {
        match self {
            Reset::Tool => "tool.reset",
            Reset::All => "tool.resetAll",
        }
    }
}

/// What the bar's commit and cancel buttons end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum End {
    /// The Transform Symmetry session.
    Symmetry,
    /// The live crop.
    Crop,
    /// The Perspective Crop's pending crop.
    PerspectiveCrop,
    /// The Remove or Content-Aware Move edit that waits for an answer.
    Retouch,
    /// The text being typed.
    Type,
}

/// The commit and cancel buttons of the bar and what they end.
struct Ending {
    end: End,
    commit: Label,
    cancel: Label,
}

/// Whether `tool` is one of the four type tools.
fn is_type_tool(tool: Tool) -> bool {
    matches!(tool, Tool::Type | Tool::VerticalType | Tool::HorizontalTypeMask | Tool::VerticalTypeMask)
}

/// The edit the bar's commit and cancel buttons belong to, if one is waiting. A bar carries at most one pair.
fn ending(app: &PhotocraftApp, tool: Tool) -> Option<Ending> {
    if app.ui.transform.is_some() {
        return None;
    }
    let pair = |end, commit: &str, cancel: &str| Some(Ending { end, commit: commit.to_owned().into(), cancel: cancel.to_owned().into() });
    if crate::symmetry_ui::is_open(app) {
        return pair(End::Symmetry, tl!("Commit"), tl!("Cancel"));
    }
    match tool {
        Tool::Crop if crate::crop_ui::bar::commits_shown(app) => pair(End::Crop, tl!("Commit current crop operation"), tl!("Cancel current crop operation")),
        Tool::PerspectiveCrop if crate::perspective_crop_ui::commit_shown(app) => pair(End::PerspectiveCrop, tl!("Commit"), tl!("Cancel")),
        tool if is_type_tool(tool) && app.ui.text_edit.is_some() => pair(End::Type, tl!("Commit any current edits"), tl!("Cancel any current edits")),
        tool => crate::retouch_ui::bar::pending(app, tool).map(|p| Ending { end: End::Retouch, commit: p.commit, cancel: p.cancel }),
    }
}

/// A key of the bar's commit and cancel cells and of the open outline its hints follow: the canvas opens and ends these
/// edits (a type session, a crop frame, a removal stroke, a lasso outline) without a command, so the options bar's
/// content version holds this key.
pub(crate) fn edit_key(app: &PhotocraftApp) -> (Option<End>, bool) {
    (ending(app, app.ui.tool).map(|ending| ending.end), app.canvas_tools.selection.outline_open())
}

/// The options bar of the active tool. It is the same arrangement in every theme.
///
/// Each pass applies the commit or cancel its own bar took; a second pass of a frame applies none of the first pass's.
pub fn options_bar(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let tool = app.ui.tool;
    let ending = ending(app, tool);
    // The bar's right end stays for every tool. It reads only copies of the app's state: the body holds the app.
    let searching = app.ui.palette.open;
    let workspaces = (!app.hosted()).then(|| crate::workspace_ui::switcher_entries(&app.workspaces.set)).unwrap_or_default();
    let mut ends = Vec::new();
    let mut bar = Bar::new(tl!("Options").to_owned(), BarKind::Options);
    if let Some(ending) = &ending {
        bar = bar.commit_cancel(ending.commit.clone(), ending.cancel.clone());
    }
    // Share sits in the bar's end group, left of Search and the workspace switcher. The group never touches
    // `app`; it only records the click, which is handled after the bar is shown.
    // Systems where Share can't work don't get the button.
    let share_enabled = app.session.active().is_some();
    let mut share_clicked = false;
    bar = bar.trailing(|ui, _| {
        if crate::export_dialog::share_supported() {
            share_button(ui, share_enabled, &mut share_clicked);
        }
        right_end(ui, searching, &workspaces, &mut ends);
    });
    // The bar's dropdowns take the wheel without a click; its number fields only once clicked into, and then over the
    // bar's body (not its leading or trailing group, which lie outside the scope's area) but not over the canvas
    // (#19747).
    let shown = bar.show(ui, |ui, _| with_env(ui, |set| set.wheel = Some(WheelScope::Bar), |ui| body(app, ui)));
    if share_clicked && let Err(e) = crate::menus::invoke(app, ui.ctx(), "file.export.shareJpg", json!({})) {
        app.ui.status = e;
    }
    if let Some(ending) = ending {
        answer(app, ui, tool, ending.end, &shown.output);
    }
    // The bar may run its right end more than once in a pass (it measures it first); each request runs once.
    for end in ends {
        match end {
            RightEnd::Search => run_menu_command(app, ui.ctx(), "edit.search"),
            RightEnd::Workspace(pick) => run_menu_command(app, ui.ctx(), &pick.command()),
        }
    }
}

/// What the bar's right end asked for this pass.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RightEnd {
    /// The Search button was clicked.
    Search,
    /// A row of the workspace switcher's menu was picked.
    Workspace(crate::workspace_ui::SwitcherPick),
}

/// The bar's right end: the Search button, which opens and closes the search Edit › Search opens, then the workspace
/// switcher, whose menu runs the Window › Workspace commands (`workspaces` are its rows).
fn right_end(ui: &mut egui::Ui, searching: bool, workspaces: &[Entry<crate::workspace_ui::SwitcherPick>], ends: &mut Vec<RightEnd>) {
    let mut send = |end: RightEnd| {
        if !ends.contains(&end) {
            ends.push(end);
        }
    };
    let tip = tl!("Search for tools, help, and more");
    let search = IconButton::new(IconId::new("search")).label(tip.to_owned()).tooltip(tip).selected(searching).show(ui);
    if search.clicked() {
        send(RightEnd::Search);
    }
    if workspaces.is_empty() {
        return;
    }
    // One button with its arrow: a press on either opens the menu.
    let tip = tl!("Choose a Workspace");
    let switcher = IconButton::new(IconId::new("app_window")).label(tip.to_owned()).tooltip(tip).popup(PopupKind::Menu).popup_mark(PopupMark::Menu).show(ui);
    if let Some(pick) = Menu::new(tip.to_owned()).opened_by(&switcher.response, Trigger::Press).pick(ui, workspaces).picked {
        send(RightEnd::Workspace(pick));
    }
}

/// Runs menu command `id` as its menu item does; a refusal shows in the status line.
fn run_menu_command(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str) {
    if let Err(e) = crate::menus::invoke(app, ctx, id, json!({})) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

/// The Share button for the bar's end group: it only records the click.
fn share_button(ui: &mut egui::Ui, enabled: bool, clicked: &mut bool) {
    ui.add_enabled_ui(enabled, |ui| {
        let label = "Share";
        let share = ToggleButton::new(tl!(label), Bind::given(false)).icon(IconId::new("share")).icon_only().tooltip(tl!(label).to_owned()).show(ui);
        if share.value().is_some() {
            *clicked = true;
        }
    });
}

/// Runs the ending the bar's commit or cancel button asked for.
fn answer(app: &mut PhotocraftApp, ui: &egui::Ui, tool: Tool, end: End, out: &BarOutput) {
    match end {
        End::Symmetry => {
            if out.committed {
                crate::symmetry_ui::commit(app);
            } else if out.cancelled {
                crate::symmetry_ui::cancel(app);
            }
        }
        End::Crop => {
            if out.committed || out.cancelled {
                crate::crop_ui::bar::committed(app, out.committed);
            }
        }
        End::PerspectiveCrop => crate::perspective_crop_ui::committed(app, out),
        End::Retouch => crate::retouch_ui::bar::answer(app, tool, out.committed, out.cancelled),
        End::Type => {
            if out.committed {
                let mods = ui.input(|i| i.modifiers);
                crate::type_tool::commit_with(app, mods);
            } else if out.cancelled {
                crate::type_tool::cancel(app);
            }
        }
    }
}

/// The bar's members in order: Home, the tool icon, then the active tool's options.
fn body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    lead(app, ui);
    // A Layer Style page a drag on the image edits says so (#14985).
    if let Some(h) = crate::dialogs::canvas_input::drag_hint(app) {
        crate::option_cells::hint(ui, h);
        return;
    }
    if app.ui.transform.is_some() {
        crate::transform_tool::options_bar(app, ui);
        return;
    }
    if crate::symmetry_ui::is_open(app) {
        crate::symmetry_ui::bar_members(ui);
        return;
    }
    if crate::distort_ui::options_bar(app, ui) {
        return;
    }
    let tool = app.ui.tool;
    // The Edit Toolbar pseudo-tool has no options: its icon in the lead, then a note saying so (#17833).
    if tool == Tool::EditToolbar {
        crate::option_cells::hint(ui, tl!("This tool has no options."));
        return;
    }
    // The bar shows the active tool's brush: switch it in before drawing, so a tool change swaps the brush with it
    // (Photoshop keeps one per tool).
    crate::paint_mouse::sync_tool_brush(app);
    if (tool.is_brushlike() && !matches!(tool, Tool::Brush | Tool::Pencil | Tool::MixerBrush | Tool::Eraser | Tool::AdjustmentBrush))
        || tool == Tool::QuickSelection
    {
        crate::brush_picker::show_field(ui, app, true);
        if tool == Tool::Healing {
            crate::brush_picker::clone_source_toggle(ui, app);
        } else {
            crate::brush_picker::settings_toggle(ui, app);
        }
        Divider::vertical().show(ui);
    }
    if matches!(tool, Tool::CloneStamp | Tool::PatternStamp | Tool::HistoryBrush | Tool::Healing | Tool::ArtHistoryBrush) {
        stamp_members(app, ui, tool);
        Divider::vertical().show(ui);
    }
    if crate::adjustment_brush::options_bar(ui, app, tool)
        || crate::eraser_ui::options_bar(ui, app, tool)
        || crate::retouch_ui::bar::options_bar(ui, app, tool)
        || crate::vector_ui::options_bar(app, ui, tool)
        || crate::analysis::bars::options(app, ui, tool)
        || crate::slice_ui::options_bar(ui, app, tool)
        || crate::frame_tool::options_bar(app, ui, tool)
        || crate::artboard_tool::options_bar(app, ui, tool)
    {
        return;
    }
    match tool {
        Tool::Crop => crate::crop_ui::bar::bar(app, ui),
        Tool::PerspectiveCrop => crate::perspective_crop_ui::options(app, ui),
        Tool::Gradient => crate::gradient_ui::bar(app, ui),
        tool if is_type_tool(tool) => crate::type_tool::options_bar(app, ui),
        _ => {}
    }
    let _ = paint::members(app, ui, tool) || selection::members(app, ui, tool);
    fill::members(app, ui);
    navigate::members(app, ui);
}

/// Every input of the bar's lead: the Home button's state and the active tool.
#[derive(MemoProps)]
struct LeadProps<'a> {
    home_on: Option<bool>,
    home_enabled: bool,
    tool: Tool,
    /// The tool picker is greyed while warping, as in the reference.
    warping: bool,
    /// The tool preset picker the tool icon opens.
    picker: tool_preset_picker::PickerProps,
    out: Outbox<'a, LeadEvent>,
}

/// What a run of the bar's lead reports.
enum LeadEvent {
    /// Home was toggled.
    Home,
    /// A row of the tool icon's menu was picked.
    Reset(Reset),
    /// The tool preset picker reported something.
    Picker(tool_preset_picker::PickerEvent),
}

/// The Home button and the tool's icon with its Reset Tool and Reset All Tools menu and its tool preset picker.
fn lead(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let documents = app.session.documents().len();
    let auto = app.session.prefs().general.auto_show_home_screen;
    let on = app.ui.chrome.shows_home(documents, auto);
    let mut sent = Vec::new();
    let props = LeadProps {
        home_on: (!app.hosted()).then_some(on),
        // Escape can reveal an empty workspace even while auto-show remains on.
        home_enabled: documents > 0 || !on,
        tool: app.ui.tool,
        warping: app.ui.transform.as_ref().is_some_and(|t| t.session.warp().is_some()),
        picker: tool_preset_picker::PickerProps::of(app),
        out: Outbox::new(&mut sent),
    };
    let _ = MemoView::new("bar-lead", props, lead_view).show(ui);
    for event in sent {
        match event {
            LeadEvent::Home => crate::canvas::start_screen::toggle_home(app),
            LeadEvent::Reset(reset) => {
                if let Err(e) = crate::menus::invoke(app, ui.ctx(), reset.command(), json!({})) {
                    app.ui.status = e;
                }
            }
            LeadEvent::Picker(event) => tool_preset_picker::apply(app, event),
        }
    }
}

/// The bar lead's view. Its members sit in a row of their own: a memoized view's children take no slots on the bar's
/// line, so without the row they would stand at the top of the view, the small arrow above the icon's middle (#17946).
fn lead_view(props: &mut LeadProps<'_>, ui: &mut egui::Ui) {
    let _ = Row::new().gap(Gap::Item).show(ui, |ui, _| {
        if let Some(on) = props.home_on {
            let home = BarHome::new(tl!("Home").to_owned(), Bind::given(on)).enabled(props.home_enabled).show(ui);
            if home.events.value().is_some() {
                props.out.send(LeadEvent::Home);
            }
        }
        let tool = BarTool::new(icons::tool_icon(props.tool), tl!(props.tool.label()).to_owned()).enabled(!props.warping).show(ui);
        // Photoshop: right-click the tool icon for Reset Tool / Reset All Tools.
        let rows = [Entry::new(Reset::Tool, tl!("Reset Tool").to_owned()), Entry::new(Reset::All, tl!("Reset All Tools").to_owned())];
        if let Some(reset) = Menu::context(tl!("Tool").to_owned(), &tool.response).pick(ui, &rows).picked {
            props.out.send(LeadEvent::Reset(reset));
        }
        for event in tool_preset_picker::show(ui, &tool.response, &props.picker) {
            props.out.send(LeadEvent::Picker(event));
        }
    });
}

/// The Mode, Opacity and Flow of the stamp tools, Healing and Art History: the tool's own brush's, kept per tool like its
/// size. Art History has no Mode (the engine paints Normal) and no Flow.
fn stamp_members(app: &mut PhotocraftApp, ui: &mut egui::Ui, tool: Tool) {
    let brush = (*app.session.tools.brush).clone();
    let doc_mode = app.session.active().map(|st| st.doc.mode);
    let entries = if tool == Tool::HistoryBrush {
        fill::history_brush_mode_entries(doc_mode)
    } else {
        let threshold = doc_mode == Some(photocraft_doc::ColorMode::Indexed) && matches!(tool, Tool::CloneStamp | Tool::PatternStamp);
        fill::mode_entries(tool, crate::brush_mode_menu::enabled(app, crate::brush_mode_menu::Item::Behind), threshold)
    };
    if !entries.is_empty() {
        let current = if tool == Tool::Healing && app.ui.tool_options.healing_replace {
            PaintMode::HealingReplace
        } else if tool == Tool::PatternStamp && brush.behind {
            PaintMode::Behind
        } else {
            PaintMode::Blend(crate::blend_keys::brush_tool_mode(tool, brush.mode))
        };
        let picked = labelled(ui, tl!("Mode"), |ui| {
            let select = fill::mode_select(Bind::given(current), &entries);
            let select = if tool == Tool::CloneStamp { select.tooltip(tl!("Painting Mode")) } else { select };
            select.show(ui)
        });
        if let Some(mode) = picked.and_then(|shown| shown.events.value().cloned()) {
            if mode == PaintMode::HealingReplace {
                // Replace (#12101): a tool option like the painting tools' Clear, with no brush
                // value to write: the next stroke carries mode:"replace", and picking a Mode adds
                // no History step.
                app.ui.tool_options.healing_replace = true;
            } else {
                if tool == Tool::Healing {
                    // Any of the seven blend modes leaves Replace (#12101).
                    app.ui.tool_options.healing_replace = false;
                }
                let mut after = brush.clone();
                match mode {
                    PaintMode::Blend(blend) => {
                        after.mode = blend;
                        if tool == Tool::PatternStamp {
                            after.behind = false;
                        }
                    }
                    PaintMode::Behind => after.behind = true,
                    PaintMode::Clear | PaintMode::HealingReplace => {}
                }
                // A pick is one step of its own.
                crate::brush_panel::commit_keyed(app, &brush, &after, None);
            }
        }
    }
    // Both stamps use whole percents. Only Clone Stamp alerts on an out-of-range commit (#12607).
    if matches!(tool, Tool::CloneStamp | Tool::PatternStamp) {
        let clone_stamp = tool == Tool::CloneStamp;
        let pattern_stamp = tool == Tool::PatternStamp;
        let (opacity, opacity_alert) = whole_percent_field(ui, tl!("Opacity"), brush.opacity, tl!("Set opacity for stroke"), clone_stamp);
        edit_brush(app, &opacity, |b, v| b.opacity = v);
        // The Pattern Stamp's Pressure for Opacity follows Opacity, its Airbrush follows Flow and its brush Angle
        // follows Airbrush (#12878); Pressure for Size comes last on the bar.
        if pattern_stamp {
            brush_toggle(ui, app, BrushToggle::PressureOpacity);
        }
        let (flow, flow_alert) = whole_percent_field(ui, tl!("Flow"), brush.flow, tl!("Set flow rate for stroke"), clone_stamp);
        edit_brush(app, &flow, |b, v| b.flow = v);
        if pattern_stamp {
            brush_toggle(ui, app, BrushToggle::Airbrush);
            brush_angle(ui, app);
        }
        if clone_stamp && let Some(alert) = opacity_alert.or(flow_alert) {
            crate::option_cells::range_alert(app, ui, &alert);
        }
        return;
    }
    if tool == Tool::HistoryBrush {
        let opacity = percent_field(ui, tl!("Opacity"), brush.opacity, 1.0..=100.0);
        edit_brush(app, &opacity, |b, v| b.opacity = v);
    }
    // The Art History Brush's Opacity carries the reference's tooltip (#12630), and its Pressure
    // for Opacity follows right after it, as measured (#12629).
    if tool == Tool::ArtHistoryBrush {
        let opacity = number_field_with_tip(ui, tl!("Opacity"), brush.opacity * 100.0, 1.0..=100.0, "%", Some(tl!("Set opacity for stroke")))
            .map(|percent| percent / 100.0);
        edit_brush(app, &opacity, |b, v| b.opacity = v);
        let pressure = ToggleButton::new(tl!("Always use pressure for opacity"), Bind::given(brush.pressure_opacity))
            .icon(IconId::new("target"))
            .icon_only()
            .tooltip(tl!("Always use Pressure for Opacity. When off, Brush Preset controls pressure").to_owned())
            .show(ui);
        if let Some(on) = pressure.value().copied() {
            let before = (*app.session.tools.brush).clone();
            let mut after = before.clone();
            after.pressure_opacity = on;
            let key = pressure.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e));
            crate::brush_panel::commit_keyed(app, &before, &after, key);
        }
    }
    if tool == Tool::HistoryBrush {
        let flow = percent_field(ui, tl!("Flow"), brush.flow, 1.0..=100.0);
        edit_brush(app, &flow, |b, v| b.flow = v);
    }
}

/// Sends each event of a brush field to the engine, a scrub as one history step (`history_keys::coalesce`). The value
/// each event carries goes onto the brush as it is now, so events of one pass apply in order.
fn edit_brush(app: &mut PhotocraftApp, events: &EditEvents<f32>, set: impl Fn(&mut BrushSettings, f32)) {
    for event in events.iter() {
        let Some(value) = event.landed() else { continue };
        let before = (*app.session.tools.brush).clone();
        let mut after = before.clone();
        set(&mut after, *value);
        crate::brush_panel::commit_keyed(app, &before, &after, crate::history_keys::coalesce("brush", event));
    }
}

/// `add` captioned with `label` as a field: the label sits beside the control and a drag on it scrubs a number field.
/// `None` when the body did not run. `add` can run twice in a pass (the measuring run, then the real one).
pub(super) fn labelled<R>(ui: &mut egui::Ui, label: &str, mut add: impl FnMut(&mut egui::Ui) -> R) -> Option<R> {
    Field::new(label.to_owned()).show(ui, |ui, _| add(ui)).inner
}

/// A check box named `label` over `value`.
pub(super) fn check(ui: &mut egui::Ui, label: &str, value: Bind<'_, bool>) {
    Checkbox::new(value).label(label.to_owned()).show(ui);
}

/// A number field named `label` over `value` (in `unit` when it is not empty), limited to `range`. The events of this
/// pass carry the edited value; an emptied field gives none.
pub(super) fn number_field(ui: &mut egui::Ui, label: &str, value: f32, range: RangeInclusive<f64>, unit: &'static str) -> EditEvents<f32> {
    number_field_with_tip(ui, label, value, range, unit, None)
}

/// [`number_field`] with `tip` as the field's tooltip when there is one.
fn number_field_with_tip(ui: &mut egui::Ui, label: &str, value: f32, range: RangeInclusive<f64>, unit: &'static str, tip: Option<&str>) -> EditEvents<f32> {
    let events = labelled(ui, label, |ui| {
        let field = NumberField::new(label.to_owned(), Bind::given(Some(f64::from(value)))).range(range.clone()).scrub_by_label();
        let field = if unit.is_empty() { field } else { field.unit(unit) };
        let field = match tip {
            Some(tip) => field.tooltip(tip.to_owned()),
            None => field,
        };
        field.show(ui).events.clone()
    });
    events.unwrap_or_default().filter_map(|v| v.map(|v| v as f32))
}

/// A percent field over a fraction `fraction` (0.5 shows as 50 %); its events carry fractions. `range` is in percent.
pub(super) fn percent_field(ui: &mut egui::Ui, label: &str, fraction: f32, range: RangeInclusive<f64>) -> EditEvents<f32> {
    number_field(ui, label, fraction * 100.0, range, "%").map(|percent| percent / 100.0)
}

/// A whole-percent field 1–100 over a fraction, with a tooltip. Its edits carry fractions and a typed clamp reports
/// the range. When the caller shows that report, use the localized percent symbol next to each bound.
fn whole_percent_field(ui: &mut egui::Ui, label: &str, fraction: f32, tip: &str, show_range_alert: bool) -> (EditEvents<f32>, Option<RangeAlert>) {
    let percent = f64::from((fraction * 100.0).round());
    let (events, alert) = labelled(ui, label, |ui| {
        let codec = NumberCodec::new(Env::of(ui).units().reader(None), 0);
        let field = NumberField::new(label.to_owned(), Bind::given(Some(percent)))
            .range(1.0..=100.0)
            .scrub_by_label()
            .step(1.0)
            .commit_decimals(0)
            .codec(codec)
            .tooltip(tip.to_owned());
        let field = if show_range_alert { field.unit_kind(UnitKind::Percent) } else { field.unit("%") };
        let shown = field.show(ui);
        (shown.edit.events, shown.out_of_range)
    })
    .unwrap_or_default();
    (events.filter_map(|v| v.map(|v| v.round() as f32 / 100.0)), alert)
}

/// The `layer.setProps` edit of a Layers panel Opacity or Fill (`key`) field at `pct` percent. A drag of the pop-up
/// slider carries its history step's `coalesce` key, so it is one step, as in Photoshop.
pub(super) fn pct_action(target: &Value, key: &str, pct: f32, coalesce: Option<String>) -> (String, Value) {
    let mut p = target.clone();
    p[key] = json!(pct / 100.0);
    if let Some(key) = coalesce {
        p["coalesce"] = json!(key);
    }
    ("layer.setProps".into(), p)
}

#[cfg(test)]
#[path = "../pattern_stamp_opacity_flow_tests.rs"]
mod pattern_stamp_opacity_flow_tests;

#[cfg(test)]
#[path = "../clone_stamp_fields_tests.rs"]
mod clone_stamp_fields_tests;

#[cfg(test)]
#[path = "art_history_bar_controls_tests.rs"]
mod art_history_bar_controls_tests;

#[cfg(test)]
#[path = "../healing_mode_menu_tests.rs"]
mod healing_mode_menu_tests;

#[cfg(test)]
#[path = "../options_bar_search_button_tests.rs"]
mod options_bar_search_button_tests;

#[cfg(test)]
#[path = "../options_bar_workspace_switcher_tests.rs"]
mod options_bar_workspace_switcher_tests;

#[cfg(test)]
#[path = "options_bar/history_brush_indexed_mode_menu_tests.rs"]
mod history_brush_indexed_mode_menu_tests;
