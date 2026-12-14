//! #19843: the New Brush dialog is titled "New Brush", suggests "<tip name> <size> <first free
//! number>" ("Hard Round 40 1"), and starts with Capture Brush Size off and Include Tool Settings
//! on. `brush.presets.save` over the automation interface keeps its own defaults (no dialog).

use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::state::Tool;
use crate::{PhotocraftApp, dialogs::brush_preset_dialog};

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 1000.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, crate::theme::AppTheme::pro());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default())
    });
    h.run_steps(6);
    h
}

/// The Brush tool with its Hard Round tip resized to 40 px (the issue's reset Brush), settled.
fn hard_round(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    {
        let app = h.state_mut();
        // `tools.select.brush` is a UI alias, not a session command: the Brush tool is picked directly.
        app.ui.tool = Tool::Brush;
        // The picked preset stays the current brush across later edits, so the tip keeps its name.
        app.run("tools.setBrush", json!({"preset": "Hard Round"})).unwrap();
        app.run("tools.setBrush", json!({"size": 40})).unwrap();
        crate::paint_mouse::sync_tool_brush(app);
        app.sync_views();
    }
    h.run_steps(3);
}

/// The New Brush dialog for the tool's brush, settled.
fn open(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    hard_round(h);
    open_for(h, None);
}

/// The New Brush dialog for `brush` when it is `Some`: the Brush Settings panel opens it with its
/// own working copy. Settled.
fn open_for(h: &mut Harness<'static, Box<PhotocraftApp>>, brush: Option<&photocraft_paint::BrushSettings>) {
    brush_preset_dialog::open(h.state_mut(), brush);
    h.run_steps(6);
}

/// The name the open dialog's Name field shows, its suggestion until the user types.
fn name_field(h: &Harness<'_, Box<PhotocraftApp>>) -> String {
    h.get_by_role_and_label(Role::TextInput, "Name").accesskit_node().value().expect("a name is suggested").to_string()
}

fn checkbox(h: &Harness<'_, Box<PhotocraftApp>>, name: &str) -> Toggled {
    let node = h.get_by_role_and_label(Role::CheckBox, name);
    node.accesskit_node().toggled().expect("a checkbox has a toggle state")
}

#[test]
fn the_dialog_is_titled_new_brush() {
    let mut h = harness();
    open(&mut h);
    assert!(h.query_all_by_label("New Brush").next().is_some(), "titled New Brush");
    assert!(h.query_all_by_label("New Brush Preset").next().is_none(), "not the old title");
}

#[test]
fn the_suggested_name_is_the_tip_the_size_and_a_free_number() {
    let mut h = harness();
    open(&mut h);
    let name = h.get_by_role_and_label(Role::TextInput, "Name").accesskit_node().value().expect("a name is suggested").to_string();
    // The reset Brush is the Hard Round tip at 40 px.
    assert_eq!(name, "Hard Round 40 1", "tip name, size in px, first free number");

    // The number is the first free one: once "Hard Round 40 1" exists, the next is "... 2".
    // Saving makes the new preset the current brush, so the Hard Round tip is picked again first.
    h.state_mut().run("brush.presets.save", json!({"name": "Hard Round 40 1"})).unwrap();
    h.state_mut().run("tools.setBrush", json!({"preset": "Hard Round", "size": 40})).unwrap();
    h.run_steps(2);
    let tools = &h.state().session.tools;
    assert_eq!(tools.current_preset.as_deref(), Some("Hard Round"), "the tip is Hard Round again");
    let suggested = brush_preset_dialog::suggested_name(&tools.presets, tools.current_preset.as_deref(), tools.brush.size);
    assert_eq!(suggested, "Hard Round 40 2", "the first free number after the taken one");
}

#[test]
fn the_size_in_the_name_is_the_shown_brush_s() {
    // The Brush Settings panel opens the dialog with its own copy of the brush, which can be ahead
    // of the tool's by a frame. The name takes the copy's size, the number under the thumbnail and
    // the size the preset keeps, so the name matches what OK saves.
    let mut h = harness();
    hard_round(&mut h);
    let (tool_size, ahead) = {
        let tool_brush: &photocraft_paint::BrushSettings = &h.state().session.tools.brush;
        (tool_brush.size, photocraft_paint::BrushSettings { size: 20.0, ..tool_brush.clone() })
    };
    assert!(ahead.size < tool_size, "the panel's copy is ahead of the tool's brush");
    open_for(&mut h, Some(&ahead));
    let name = name_field(&h);
    assert_eq!(name, "Hard Round 20 1", "the size of the brush the dialog shows, not the tool's");
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    let saved = h.state().session.tools.presets.iter().find(|p| p.name == name).expect("saved under the suggested name");
    assert_eq!(saved.brush.size, ahead.size, "the preset has the size its name says");
}

#[test]
fn the_boxes_start_as_the_reference_leaves_them() {
    let mut h = harness();
    open(&mut h);
    assert_eq!(checkbox(&h, "Capture Brush Size in Preset"), Toggled::False, "Capture Brush Size starts off");
    assert_eq!(checkbox(&h, "Include Tool Settings"), Toggled::True, "Include Tool Settings starts on");
    assert_eq!(checkbox(&h, "Include Color"), Toggled::False, "Include Color starts off");
    // Include Color stays tied to Include Tool Settings: switching that off disables it.
    h.get_by_role_and_label(Role::CheckBox, "Include Tool Settings").click();
    h.run_steps(3);
    assert!(h.get_by_role_and_label(Role::CheckBox, "Include Color").accesskit_node().is_disabled(), "Include Color follows Include Tool Settings");
}

#[test]
fn ok_saves_with_the_boxes_as_shown() {
    // With the defaults, the preset remembers the tool settings and not the size.
    let mut h = harness();
    open(&mut h);
    h.get_by_role_and_label(Role::CheckBox, "Include Color").click();
    h.run_steps(2);
    assert_eq!(checkbox(&h, "Include Color"), Toggled::True, "Include Color can be switched on under the tool settings");
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    let saved = h.state().session.tools.presets.iter().find(|p| p.name == "Hard Round 40 1").expect("the preset is saved").clone();
    assert!(saved.captures.tool_settings, "the tool settings are captured");
    assert!(saved.captures.color, "the colour is captured with them, as chosen");
    assert!(!saved.captures.size, "the size is not captured");
}

#[test]
fn the_automation_command_keeps_its_own_defaults() {
    // `brush.presets.save` has no dialog: its defaults are its own (size and tool settings on,
    // colour off), whatever the dialog starts with.
    let mut s = photocraft_engine::Session::new();
    s.execute("brush.presets.save", json!({"name": "From automation"})).unwrap();
    let saved = s.tools.presets.iter().find(|p| p.name == "From automation").expect("saved").clone();
    assert!(saved.captures.size, "the command captures the size by default");
    assert!(saved.captures.tool_settings, "and the tool settings");
    assert!(!saved.captures.color, "not the colour");
}
