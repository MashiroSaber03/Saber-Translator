use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};
use crate::shortcut_dispatch::{Outcome, take_log, tests::app_harness};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn control(h: &mut AppHarness, method: &str, params: Value) -> Result<Value, String> {
    let (request, _) = ControlRequest::new(method, params);
    let ctx = h.ctx.clone();
    match crate::control::handle(h.state_mut(), &ctx, &request) {
        Reply::Done(reply) => Ok(reply),
        _ => Err(format!("{method} should reply immediately")),
    }
}

fn at_minimum(width: u32, height: u32, zoom: f32) -> Result<AppHarness, String> {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": width, "height": height, "background": "transparent"})).map_err(|error| error.to_string())?;
    // Use the drawn title bar on every host so the View menu appears in the harness's tree.
    let ctx = egui::Context::default();
    let frame = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    PhotocraftApp::setup_window(&ctx, Default::default(), Decision { frame, overridden: None, desktop }, None);
    let mut h = app_harness(PhotocraftApp::with_context(ctx, session, crate::Services::default()));
    assert_eq!(control(&mut h, "ui.set", json!({"zoom": zoom}))?["ok"], true);
    h.run_steps(4);
    assert_eq!(h.state().current_zoom(), zoom);
    Ok(h)
}

fn zoom_out_menu_enabled(h: &mut AppHarness) -> Result<bool, String> {
    let reply = control(h, "ui.menu.list", json!({}))?;
    let items = reply["result"].as_array().ok_or("missing menu rows")?;
    let zoom_out = items.iter().find(|item| item["id"] == "view.zoomOut").ok_or("missing View menu Zoom Out row")?;
    zoom_out["enabled"].as_bool().ok_or_else(|| "missing Zoom Out menu availability".to_string())
}

fn shortcut(h: &mut AppHarness, key: Key) {
    h.key_press_modifiers(Modifiers::COMMAND, key);
    h.run_steps(4);
}

fn assert_zoom_out_in_accessibility_tree(h: &mut AppHarness, disabled: bool) {
    let at = h.get_by_label("View").rect().center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(6);
    assert_eq!(h.get_by_role_and_label(Role::MenuItem, "Zoom Out").accesskit_node().is_disabled(), disabled);
    h.key_press(Key::Escape);
    h.run_steps(4);
}

#[test]
fn zoom_out_is_disabled_at_the_document_minimum_and_reenabled_after_zoom_in() -> Result<(), String> {
    let mut h = at_minimum(10, 10, 0.2)?;
    assert!(!zoom_out_menu_enabled(&mut h)?);
    assert_eq!(control(&mut h, "ui.menu.invoke", json!({"id": "view.zoomOut"}))?["ok"], false);
    assert_zoom_out_in_accessibility_tree(&mut h, true);

    take_log(&h.ctx);
    shortcut(&mut h, Key::Minus);
    assert!(!take_log(&h.ctx).iter().any(|(id, outcome)| id == "view.zoomOut" && *outcome == Outcome::Ran));
    assert_eq!(h.state().current_zoom(), 0.2);

    shortcut(&mut h, Key::Equals);
    assert!(h.state().current_zoom() > 0.2);
    assert!(zoom_out_menu_enabled(&mut h)?);
    assert_zoom_out_in_accessibility_tree(&mut h, false);
    take_log(&h.ctx);
    shortcut(&mut h, Key::Minus);
    assert!(take_log(&h.ctx).iter().any(|(id, outcome)| id == "view.zoomOut" && *outcome == Outcome::Ran));
    assert_eq!(h.state().current_zoom(), 0.2);
    assert!(!zoom_out_menu_enabled(&mut h)?);
    Ok(())
}

#[test]
fn zoom_out_stays_available_at_the_absolute_floor() -> Result<(), String> {
    let mut h = at_minimum(3000, 2000, 0.001)?;
    assert!(zoom_out_menu_enabled(&mut h)?);
    assert_eq!(control(&mut h, "ui.menu.invoke", json!({"id": "view.zoomOut"}))?["ok"], true);
    h.run_steps(4);
    assert_eq!(h.state().current_zoom(), 0.001);
    shortcut(&mut h, Key::Minus);
    assert_eq!(h.state().current_zoom(), 0.001);
    Ok(())
}

#[test]
fn zoom_tool_context_menu_still_offers_zoom_out_at_the_document_minimum() -> Result<(), String> {
    let mut h = at_minimum(10, 10, 0.2)?;
    assert_eq!(control(&mut h, "ui.set", json!({"tool": "zoom"}))?["ok"], true);
    let view = crate::canvas::document_display::active_view(h.state()).ok_or("missing canvas view")?;
    let at = view.rect.center();
    assert!(crate::canvas_tool_menu::open_at(h.state_mut(), crate::state::Tool::Zoom, craft::keymap::Mods::default(), at, [5.0, 5.0], None));
    assert_eq!(control(&mut h, "ui.context.choose", json!({"id": "view.zoomOut"}))?["ok"], true);
    h.run_steps(4);
    assert_eq!(h.state().current_zoom(), 0.2);
    Ok(())
}
