//! The tool preset picker (#16796): a click on the options bar's tool icon opens a popover under it that lists the
//! tool presets, the same rows as Window › Tool Presets. A click on a row applies the preset and keeps the picker open;
//! a double click applies it and closes the picker. Current Tool Only is the Tool Presets panel's own setting.
//!
//! The view only draws and reports [`PickerEvent`]s; the options bar applies them through the panel's paths
//! (`tool.presets.select`).

use craft::behavior::Selection;
use craft::behavior::overlay::{Align, Side};
use craft::ui::choice::Checkbox;
use craft::ui::contract::overlay::{Anchor, Place};
use craft::ui::contract::{Bind, MemoProps, Props as _, Show as _, ShowContainer as _, clicked};
use craft::ui::layout_components::Stack;
use craft::ui::patterns::presets::{PresetBrowser, PresetEvent, PresetFns, PresetRowMenu, PresetSource, PresetState, PresetView};
use craft::ui::popover::Popover;
use craft::ui::runtime::overlay::CloseReason;

use crate::PhotocraftApp;
use crate::panels::preset_browser::{PresetKey, tool_preset_rows};
use crate::panels::preset_panels::{current_tool_only, remember_current_tool_only, tool_presets};

/// The rows the list shows before it scrolls.
const ROWS: u16 = 6;

/// What the picker shows: whether it is open, the presets it lists and the Tool Presets panel's settings.
#[derive(Clone, Debug, PartialEq, MemoProps)]
pub(super) struct PickerProps {
    /// The picker is open.
    open: bool,
    /// Current Tool Only, shared with the Tool Presets panel.
    only: bool,
    /// The presets listed, as (name, tool name).
    presets: Vec<(String, String)>,
    /// The selected tool preset, which the list highlights.
    selected: Option<String>,
}

impl PickerProps {
    /// The picker's inputs from `app`.
    pub(super) fn of(app: &PhotocraftApp) -> Self {
        PickerProps {
            open: app.ui.tool_preset_picker,
            only: current_tool_only(app),
            presets: if app.ui.tool_preset_picker { tool_presets::listed(app) } else { Vec::new() },
            selected: app.ui.presets_ui.selected.get("toolPresets").cloned(),
        }
    }
}

/// What a run of the picker reports, in order.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum PickerEvent {
    /// The picker opened (`true`) or closed (`false`).
    Open(bool),
    /// A row was picked: apply the preset of this name.
    Apply(String),
    /// Current Tool Only was turned on or off.
    CurrentToolOnly(bool),
}

/// Shows the picker hanging from `opener`, the tool icon, and returns what the user did. A click on the opener opens
/// and closes it.
pub(super) fn show(ui: &mut egui::Ui, opener: &egui::Response, props: &PickerProps) -> Vec<PickerEvent> {
    let mut events = Vec::new();
    let mut open = props.open;
    if clicked(opener) {
        open = !open;
    }
    if open && !props.open {
        // The props list no presets while the picker is closed: report the opening and draw it once they are listed.
        ui.ctx().request_repaint();
    } else if open {
        let mut only = props.only;
        let source = PresetSource::new(props.presets.as_slice(), PresetFns::new(tool_preset_rows));
        // The list's view state (its open groups, search and zoom) lives with the opener for the session.
        let key = opener.id.with("tool-preset-picker");
        let mut state: PresetState<PresetKey> = ui.ctx().data(|d| d.get_temp(key)).unwrap_or_default();
        let shown = Popover::new(tl!("Tool Preset Picker").to_owned(), Bind::bound(&mut open))
            .opened_by(opener)
            .collection_body()
            .overlay(|overlay| overlay.place(Place::anchored(Anchor::Response, Side::Below, Align::Start)))
            .show(ui, |ui, body| {
                let picked = Stack::new()
                    .show(ui, |ui, _| {
                        let mut browser = PresetBrowser::new(tl!("Tool Presets").to_owned(), Bind::bound(&mut state), &source)
                            .view_lock(PresetView::List)
                            .row_menu(PresetRowMenu::Off)
                            .max_rows(ROWS)
                            .empty(if props.only { tl!("No Tool Presets Defined for Current Tool.") } else { tl!("No tool presets.") }.to_owned());
                        if let Some(name) = &props.selected {
                            browser = browser.selection(Bind::given(Selection::single(PresetKey::Item(name.clone()))));
                        }
                        let out = browser.show(ui);
                        Checkbox::new(Bind::bound(&mut only)).label(tl!("Current Tool Only")).show(ui);
                        out.events
                    })
                    .inner;
                // A double click reports Select and then Activate for the same row: only the last pick applies.
                let mut applied = None;
                for event in picked.into_iter().flatten() {
                    match event {
                        PresetEvent::Select { key: PresetKey::Item(name), .. } => applied = Some(name),
                        PresetEvent::Activate { key: PresetKey::Item(name), .. } => {
                            // The double click's first click, a run earlier, has applied the row already: Activate only
                            // closes. Enter on a row that is not the applied one still applies it.
                            if applied.is_some() || props.selected.as_ref() != Some(&name) {
                                applied = Some(name);
                            }
                            body.request_close_as(CloseReason::Activated);
                        }
                        _ => {}
                    }
                }
                applied
            });
        ui.ctx().data_mut(|d| d.insert_temp(key, state));
        events.extend(shown.inner.flatten().map(PickerEvent::Apply));
        if only != props.only {
            events.push(PickerEvent::CurrentToolOnly(only));
        }
    }
    if open != props.open {
        events.push(PickerEvent::Open(open));
    }
    events
}

/// Applies `event` from a run of the picker.
pub(super) fn apply(app: &mut PhotocraftApp, event: PickerEvent) {
    match event {
        PickerEvent::Open(open) => app.ui.tool_preset_picker = open,
        PickerEvent::Apply(name) => tool_presets::pick(app, &name),
        PickerEvent::CurrentToolOnly(on) => remember_current_tool_only(app, on),
    }
}
