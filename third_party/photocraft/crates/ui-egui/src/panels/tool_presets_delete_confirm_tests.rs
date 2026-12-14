use egui::{Event, Key, Modifiers, PointerButton, Pos2, accesskit::Role, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_engine::presets::PresetsExt;
use serde_json::{Value, json};

use crate::control::{ControlRequest, Reply};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

const PRESET: &str = "Test crop preset";
const EMPTY: &str = "No tool presets are defined for the current tool.";
type H = Harness<'static, Box<PhotocraftApp>>;

fn add_preset(app: &mut PhotocraftApp) {
    app.run("tool.presets.new", json!({"name": PRESET, "tool": "crop", "options": {"toolOptions": {"crop_ratio": "1:1"}}})).unwrap();
}

fn panel() -> H {
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).with_step_dt(1.0 / 60.0).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Services::default());
        app.run("file.new", json!({"width": 200, "height": 120})).unwrap();
        app.ui.tool = Tool::Crop;
        // Keep other tools' defaults while making this the only preset for Crop.
        app.session.presets_mut().tool_presets.retain(|preset| preset.tool != "crop");
        super::remember_current_tool_only(&mut app, true);
        add_preset(&mut app);
        crate::menus::invoke(&mut app, &cc.egui_ctx, "window.panel.toolPresets", json!({})).unwrap();
        crate::menus::invoke(&mut app, &cc.egui_ctx, "window.panel.window", json!({"panel": "toolPresets", "native": false})).unwrap();
        app
    });
    h.run_steps(6);
    h
}

fn click(h: &mut H, pos: Pos2, button: PointerButton, modifiers: Modifiers) {
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerMoved(pos));
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos, button, pressed, modifiers });
        h.run_steps(1);
    }
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

fn check_confirmation(h: &mut H) {
    assert_preset_exists(h.state_mut(), true);
    assert!(h.state().dialog_open(), "deleting a tool preset must open a modal");
    h.get_by_role_and_label(Role::Button, "OK");
    h.get_by_role_and_label(Role::Button, "Cancel");
}

fn assert_preset_exists(app: &mut PhotocraftApp, expected: bool) {
    let result = app.run("tool.presets.list", json!({"tool": "crop"})).unwrap();
    let presets = result["presets"].as_array().unwrap();
    assert_eq!(presets.iter().any(|preset| preset["name"] == PRESET), expected);
}

#[test]
fn the_trash_asks_even_with_alt_and_cancel_keeps_the_preset() {
    let mut h = panel();
    h.get_by_label_contains(PRESET).click();
    h.run_steps(3);
    for modifiers in [Modifiers::NONE, Modifiers::ALT] {
        let trash = h.get_by_role_and_label(Role::Button, "Delete").rect().center();
        click(&mut h, trash, PointerButton::Primary, modifiers);
        check_confirmation(&mut h);
        if modifiers.alt {
            h.key_press(Key::Escape);
        } else {
            h.get_by_role_and_label(Role::Button, "Cancel").click();
        }
        h.run_steps(4);
        assert!(!h.state().dialog_open());
        assert_preset_exists(h.state_mut(), true);
    }
}

#[test]
fn row_menu_delete_waits_for_ok_and_restores_the_filtered_empty_state() {
    let mut h = panel();
    let row = h.get_by_label_contains(PRESET).rect().center();
    click(&mut h, row, PointerButton::Secondary, Modifiers::NONE);
    h.get_by_role_and_label(Role::MenuItem, "Delete").click();
    h.run_steps(4);
    check_confirmation(&mut h);
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    assert!(!h.state().dialog_open());
    assert_preset_exists(h.state_mut(), false);
    assert!(h.state().session.presets().tool_presets.iter().any(|preset| preset.tool != "crop"), "other tools retain their defaults");
    assert!(h.query_by_label_contains(PRESET).is_none());
    assert!(h.query_by_label(EMPTY).is_some());
}

#[test]
fn the_control_channel_deletes_directly_without_opening_a_dialog() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    add_preset(&mut app);
    let (request, _reply) = ControlRequest::new("engine.execute", json!({"command": "tool.presets.edit", "params": {"action": "delete", "preset": PRESET}}));
    let ctx = app.ctx().clone();
    let Reply::Done(reply) = crate::control::handle(&mut app, &ctx, &request) else { panic!("expected an immediate reply") };
    assert_eq!(reply["ok"], Value::Bool(true), "{reply}");
    assert_preset_exists(&mut app, false);
    assert!(!app.dialog_open());
}
