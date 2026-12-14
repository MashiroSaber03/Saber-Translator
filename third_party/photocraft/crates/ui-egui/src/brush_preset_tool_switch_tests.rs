//! #17653: picking a brush preset while a tool that has no brush is active makes the Brush tool
//! current and loads the preset into it - one click, and no new History state. A tool that already
//! has a brush keeps it and takes the preset as it does today. The Brushes panel and the Brush
//! Preset picker go through the same path, so both behave the same.

use craft::draw::ui::brush_presets::BrushPick;
use craft::keymap::Mods;
use craft::ui::patterns::presets::PresetEvent;
use photocraft_engine::paint::{BrushPreset, BrushSettings};
use serde_json::json;

use crate::PhotocraftApp;
use crate::brush_panel::brushes::{BrushKey, apply_events, run_picks};
use crate::state::Tool;

/// A session with one plain preset and `tool` chosen the way the toolbar chooses it.
fn app_with(tool: Tool, document: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    if document {
        app.run("file.new", json!({"width": 16, "height": 16, "background": "white"})).unwrap();
    }
    *app.session.tools.presets = std::sync::Arc::new(vec![BrushPreset {
        name: "Plain".into(),
        brush: BrushSettings { size: 33.0, hardness: 0.25, ..Default::default() },
        builtin: false,
        group: String::new(),
        folder: Vec::new(),
        captures: Default::default(),
    }]);
    crate::tool_memory::select(&mut app, tool);
    crate::paint_mouse::sync_tool_brush(&mut app);
    app
}

fn rows() -> Vec<BrushKey> {
    vec![BrushKey::Preset("Plain".into())]
}

fn preset() -> BrushKey {
    BrushKey::Preset("Plain".into())
}

fn history_len(app: &PhotocraftApp) -> usize {
    app.session.active().map_or(0, |state| state.history.past_len())
}

/// The preset landed in the session brush and is named as the current one.
fn assert_preset_loaded(app: &PhotocraftApp) {
    assert_eq!(app.session.tools.current_preset.as_deref(), Some("Plain"), "the preset is current");
    assert_eq!((app.session.tools.brush.size, app.session.tools.brush.hardness), (33.0, 0.25), "the preset loaded");
}

/// Done when row 1: the Move tool has no brush, so a pick switches to Brush and loads the preset,
/// in one command and with no History state.
#[test]
fn a_preset_pick_with_the_move_tool_active_makes_the_brush_tool_current() {
    let mut app = app_with(Tool::Move, true);
    let (history, commands) = (history_len(&app), app.session.journal.len());
    apply_events(&mut app, vec![PresetEvent::select(preset(), Mods::default())], &rows());
    assert_eq!(app.ui.tool, Tool::Brush, "a tool without a brush switches to Brush");
    assert_eq!(app.ui.brush_tool, Tool::Brush, "the live brush is the Brush's");
    assert_preset_loaded(&app);
    assert_eq!(history_len(&app), history, "no new History state");
    assert_eq!(&app.session.journal[commands..], &[("tools.setBrush".to_string(), json!({"preset": "Plain"}))], "one click, one command");
}

/// Done when row 2: a painting tool keeps its tool and takes the preset as today.
#[test]
fn a_preset_pick_keeps_a_painting_tool_and_loads_the_preset_into_it() {
    for tool in [Tool::Brush, Tool::Pencil, Tool::Eraser, Tool::CloneStamp, Tool::Sponge] {
        let mut app = app_with(tool, true);
        let history = history_len(&app);
        apply_events(&mut app, vec![PresetEvent::select(preset(), Mods::default())], &rows());
        assert_eq!(app.ui.tool, tool, "{tool:?} keeps its tool");
        assert_eq!(app.ui.brush_tool, tool, "{tool:?} keeps the live brush");
        assert_preset_loaded(&app);
        assert_eq!(history_len(&app), history, "{tool:?}: no new History state");
    }
}

/// Done when row 3: the Brush Preset picker route behaves like the panel - it reports a pick and
/// goes through the same mapping.
#[test]
fn the_brush_preset_picker_route_switches_like_the_panel() {
    let mut app = app_with(Tool::Move, true);
    let history = history_len(&app);
    run_picks(&mut app, vec![BrushPick::Select(preset())], &rows());
    assert_eq!(app.ui.tool, Tool::Brush, "the picker switches to Brush as the panel does");
    assert_preset_loaded(&app);
    assert_eq!(history_len(&app), history, "the picker adds no History state either");
}

/// Neighbour: the Quick Selection tool has the options-bar brush chip, so it is not a tool without
/// a brush and keeps its tool.
#[test]
fn the_quick_selection_tool_has_a_brush_and_is_not_switched() {
    let mut app = app_with(Tool::QuickSelection, true);
    let history = history_len(&app);
    run_picks(&mut app, vec![BrushPick::Select(preset())], &rows());
    assert_eq!(app.ui.tool, Tool::QuickSelection, "its brush picker keeps it current");
    assert_preset_loaded(&app);
    assert_eq!(history_len(&app), history, "no new History state");
}

/// Neighbour: a hand tool other than Move follows the same rule (measured case is Move only).
#[test]
fn any_other_tool_without_a_brush_switches_to_brush_too() {
    for tool in [Tool::Hand, Tool::Zoom, Tool::RectMarquee, Tool::Eyedropper, Tool::Crop, Tool::PathSelection] {
        let mut app = app_with(tool, true);
        let history = history_len(&app);
        run_picks(&mut app, vec![BrushPick::Select(preset())], &rows());
        assert_eq!(app.ui.tool, Tool::Brush, "{tool:?} has no brush, so it switches");
        assert_preset_loaded(&app);
        assert_eq!(history_len(&app), history, "{tool:?}: no new History state");
    }
}

/// Neighbour: with no document open the pick switches and loads the same way - there is just no
/// History to add to.
#[test]
fn a_preset_pick_without_a_document_switches_and_loads_the_preset() {
    let mut app = app_with(Tool::Move, false);
    let commands = app.session.journal.len();
    apply_events(&mut app, vec![PresetEvent::select(preset(), Mods::default())], &rows());
    assert_eq!(&app.session.journal[commands..], &[("tools.setBrush".to_string(), json!({"preset": "Plain"}))], "one command, as with a document");
    assert_preset_loaded(&app);
    assert_eq!(app.ui.tool, Tool::Brush, "the tool switch is not bound to a document");
}

/// Neighbour: only a preset pick switches. Renaming, deleting and a folder row leave the tool as
/// it is. (The panel's Size field is not in this path at all: it commits through
/// `set_size`/`commit_keyed`, never through `apply_events`.)
#[test]
fn other_panel_events_never_switch_the_tool() {
    let mut app = app_with(Tool::Move, true);
    apply_events(&mut app, vec![PresetEvent::rename(preset(), "Renamed")], &rows());
    assert_eq!(app.session.journal.last().map(|(id, _)| id.as_str()), Some("brush.presets.rename"), "the rename ran");
    assert_eq!(app.ui.tool, Tool::Move, "a rename keeps the tool");
    apply_events(&mut app, vec![PresetEvent::Delete(BrushKey::Preset("Renamed".into()))], &rows());
    assert_eq!(app.session.journal.last().map(|(id, _)| id.as_str()), Some("brush.presets.delete"), "the delete ran");
    assert_eq!(app.ui.tool, Tool::Move, "a delete keeps the tool");
    run_picks(&mut app, vec![BrushPick::Select(BrushKey::Folder { group: "G".into(), folder: Vec::new() })], &rows());
    assert_eq!(app.ui.tool, Tool::Move, "picking a folder row keeps the tool");
}

/// Neighbour: with the Brush taken off the toolbar there is no Brush to switch to, so the pick
/// loads into the tool that is active, as before (#18237 makes the same allowance for Define Brush
/// Preset).
#[test]
fn a_preset_pick_stays_on_the_tool_when_brush_is_hidden_from_the_toolbar() {
    let mut app = app_with(Tool::Move, true);
    app.session.edit_prefs(|prefs| prefs.toolbar.hidden.push("Brush Tool".to_owned()));
    let history = history_len(&app);
    apply_events(&mut app, vec![PresetEvent::select(preset(), Mods::default())], &rows());
    assert_eq!(app.ui.tool, Tool::Move, "no Brush slot, so no switch");
    assert_preset_loaded(&app);
    assert_eq!(history_len(&app), history, "no new History state");
}

/// Neighbour: the switch waits for a pick that can actually load. `tools.setBrush` promises that a
/// failed pick leaves the current brush state intact, so a preset that is not there must not
/// already have moved the user to Brush with a swapped brush.
#[test]
fn a_pick_of_a_preset_that_is_not_there_never_switches_the_tool() {
    let mut app = app_with(Tool::Move, true);
    let before = (*app.session.tools.brush).clone();
    let missing = BrushKey::Preset("Not there".into());
    apply_events(&mut app, vec![PresetEvent::select(missing.clone(), Mods::default())], &[missing]);
    assert_eq!(app.ui.tool, Tool::Move, "a pick that cannot load never switches");
    assert_eq!(app.session.tools.current_preset, None, "the current preset stays as it was");
    assert_eq!(*app.session.tools.brush, before, "the brush is untouched");
    assert!(app.ui.status.contains("no brush preset named"), "the command still ran and refused: {:?}", app.ui.status);
}

/// The picker's closing double click reports one `Activate`; the panel's `Activate` only runs when
/// the preset is not the current one. Both cases keep the one rule: it switches exactly when the
/// pick is the preset-loading command.
#[test]
fn the_activate_route_follows_the_select_rule() {
    // A preset that is not current: `Activate` runs `tools.setBrush` like a pick does, so it switches.
    let mut app = app_with(Tool::Move, true);
    let history = history_len(&app);
    run_picks(&mut app, vec![BrushPick::Activate(preset())], &rows());
    assert_eq!(app.session.journal.last().map(|(id, _)| id.as_str()), Some("tools.setBrush"), "the Activate pick ran the command");
    assert_eq!(app.ui.tool, Tool::Brush, "a not-current preset switches as Select does");
    assert_preset_loaded(&app);
    assert_eq!(history_len(&app), history, "no new History state");

    // The preset already current: `Activate` runs no command, so nothing switches.
    let mut app = app_with(Tool::Move, true);
    app.run("tools.setBrush", json!({"preset": "Plain"})).unwrap();
    let (commands, history) = (app.session.journal.len(), history_len(&app));
    run_picks(&mut app, vec![BrushPick::Activate(preset())], &rows());
    assert_eq!(app.session.journal.len(), commands, "already current: no command runs");
    assert_eq!(app.ui.tool, Tool::Move, "no pick, so no switch");
    assert_eq!(history_len(&app), history, "no new History state");
}
