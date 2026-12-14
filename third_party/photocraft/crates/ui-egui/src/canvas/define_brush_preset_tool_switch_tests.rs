//! Define Brush Preset routes the sampled tip to the tool that can use it (#18237).

use craft::ui::dialog::DialogId;
use photocraft_engine::paint::TipShape;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

const COMMAND: &str = "edit.defineBrushPreset";

fn app_with_tip() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 32, "height": 24, "background": "white"})).unwrap();
    app.run("select.rect", json!({"x": 4, "y": 5, "width": 8, "height": 7})).unwrap();
    app.run("edit.fill", json!({"color": "#000000"})).unwrap();
    app
}

fn select(app: &mut PhotocraftApp, tool: Tool) {
    crate::tool_memory::select(app, tool);
    super::sync_tool_brush(app);
}

fn frame(app: &mut PhotocraftApp, input: egui::RawInput) {
    let ctx = app.ctx().clone();
    crate::testing::run_ui(&ctx, input, |ui| crate::dialogs::run(app, ui));
}

fn open(app: &mut PhotocraftApp) -> DialogId {
    let dialog = crate::filter_dialog::open(app, COMMAND).expect("Brush Name opens");
    frame(app, Default::default());
    frame(app, Default::default());
    dialog
}

fn confirm(app: &mut PhotocraftApp, dialog: DialogId) {
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, dialog, "name", json!("Sampled tip")).expect("brush name is editable");
    crate::dialogs::confirm(app, &ctx, dialog).expect("OK defines a brush");
    frame(app, Default::default());
}

fn assert_sampled(app: &PhotocraftApp) {
    assert!(matches!(&*app.session.tools.brush.tip, TipShape::Sampled(_)), "the current brush takes the sampled tip");
    let name = app.session.tools.current_preset.as_deref().expect("the new preset is current");
    assert!(app.session.tools.presets.iter().any(|preset| preset.name == name && preset.brush.tip == app.session.tools.brush.tip));
}

#[test]
fn confirming_switches_only_the_measured_fallback_tools_to_brush() {
    for tool in [Tool::Move, Tool::ColorReplacement, Tool::BackgroundEraser, Tool::SpotHealing, Tool::Healing, Tool::QuickSelection] {
        let mut app = app_with_tip();
        let outgoing = if tool == Tool::Move { Tool::Pencil } else { tool };
        select(&mut app, outgoing);
        app.session.tools.brush.size = 37.0;
        let old_brush = (*app.session.tools.brush).clone();
        let old_count = app.session.tools.presets.len();
        select(&mut app, tool);

        let dialog = open(&mut app);
        assert_eq!(app.ui.tool, tool, "opening Brush Name keeps {tool:?}");
        assert_eq!(*app.session.tools.brush, old_brush);
        assert_eq!(app.session.tools.presets.len(), old_count);
        confirm(&mut app, dialog);

        assert_eq!(app.ui.tool, Tool::Brush, "{tool:?} routes to Brush");
        assert_eq!(app.ui.brush_tool, Tool::Brush);
        assert_sampled(&app);
        assert_eq!(app.session.tools.presets.len(), old_count + 1);
        select(&mut app, outgoing);
        assert_eq!(*app.session.tools.brush, old_brush, "{outgoing:?} keeps its old brush");
        select(&mut app, Tool::Brush);
        assert!(matches!(&*app.session.tools.brush.tip, TipShape::Sampled(_)), "Brush keeps the tip after switching away");
    }
}

#[test]
fn confirming_keeps_sample_capable_tools_current() {
    for tool in [
        Tool::Brush,
        Tool::Pencil,
        Tool::MixerBrush,
        Tool::HistoryBrush,
        Tool::ArtHistoryBrush,
        Tool::Eraser,
        Tool::CloneStamp,
        Tool::PatternStamp,
        Tool::Blur,
        Tool::Sharpen,
        Tool::Smudge,
        Tool::Dodge,
        Tool::Burn,
        Tool::Sponge,
    ] {
        let mut app = app_with_tip();
        select(&mut app, Tool::Healing);
        app.session.tools.brush.size = 37.0;
        let healing = (*app.session.tools.brush).clone();
        select(&mut app, tool);
        let dialog = open(&mut app);
        confirm(&mut app, dialog);

        assert_eq!(app.ui.tool, tool);
        assert_eq!(app.ui.brush_tool, tool);
        assert_sampled(&app);
        select(&mut app, Tool::Healing);
        assert_eq!(*app.session.tools.brush, healing);
    }
}

#[test]
fn cancel_and_escape_leave_the_brush_and_preset_list_unchanged() {
    for (tool, escape) in [(Tool::ColorReplacement, false), (Tool::Pencil, true)] {
        let mut app = app_with_tip();
        select(&mut app, tool);
        let old_brush = (*app.session.tools.brush).clone();
        let old_count = app.session.tools.presets.len();
        let dialog = open(&mut app);
        let ctx = app.ctx().clone();
        if escape {
            let event = egui::Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE };
            frame(&mut app, egui::RawInput { events: vec![event], ..Default::default() });
        } else {
            app.framework.dialogs.cancel_by_id(&ctx, dialog);
        }
        frame(&mut app, Default::default());

        assert!(app.framework.dialogs.get_dyn(dialog).is_none());
        assert_eq!(app.ui.tool, tool);
        assert_eq!(*app.session.tools.brush, old_brush);
        assert_eq!(app.session.tools.presets.len(), old_count);
        assert!(app.session.tools.current_preset.is_none());
    }
}

#[test]
fn running_the_command_without_the_dialog_does_not_select_brush() {
    let mut app = app_with_tip();
    select(&mut app, Tool::Healing);
    app.run(COMMAND, json!({"name": "Scripted sample"})).unwrap();
    assert_eq!(app.ui.tool, Tool::Healing);
    assert_sampled(&app);
}

#[test]
fn confirming_keeps_the_active_tool_when_brush_is_hidden() {
    let mut app = app_with_tip();
    select(&mut app, Tool::Healing);
    app.session.edit_prefs(|prefs| prefs.toolbar.hidden.push("Brush Tool".to_owned()));
    let dialog = open(&mut app);
    confirm(&mut app, dialog);

    assert_eq!(app.ui.tool, Tool::Healing);
    assert_eq!(app.ui.brush_tool, Tool::Healing);
    assert_sampled(&app);
}

#[test]
fn confirming_keeps_the_tool_of_the_selected_tool_preset() {
    let mut app = app_with_tip();
    let name = "Healing tool preset";
    app.run("tool.presets.new", json!({"name": name, "tool": Tool::Healing.id(), "options": {}})).unwrap();
    crate::preset_panels::select_tool_preset(&mut app, name);
    app.ui.presets_ui.selected.insert(crate::panels::preset_browser::TOOL_PRESETS.id.to_owned(), name.to_owned());
    let dialog = open(&mut app);
    confirm(&mut app, dialog);

    assert_eq!(app.ui.tool, Tool::Healing);
    assert_eq!(app.ui.brush_tool, Tool::Healing);
    assert_sampled(&app);
}
