use egui::accesskit::{Role, Toggled};
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_geom::Rect;
use serde_json::json;

use crate::{PhotocraftApp, adjust_dialog, dialogs};

const EXPOSURE: &str = "image.adjustments.exposure";
const PREVIEW: &str = "Preview (Alt+P)";

fn open(command: &str) -> Harness<'static, Box<PhotocraftApp>> {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 24, "height": 24, "mode": "rgb"})).unwrap();
    session.execute("edit.fill", json!({"color": "#404040"})).unwrap();
    let app = PhotocraftApp::new(session, Default::default());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(1000.0, 800.0)).build_ui_state(|ui, app| dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    adjust_dialog::open(h.state_mut(), command).unwrap();
    h.run_steps(5);
    h
}

fn toggle_preview(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.event(Event::ModifiersChanged(Modifiers::ALT));
    for pressed in [true, false] {
        h.event(Event::Key { key: Key::P, physical_key: Some(Key::P), pressed, repeat: false, modifiers: Modifiers::ALT });
        h.run_steps(1);
    }
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

#[test]
fn exposure_places_preview_below_the_side_buttons_and_alt_p_toggles_it() {
    let mut h = open(EXPOSURE);
    let field = h.get_by_role_and_label(Role::SpinButton, "Exposure").rect();
    let ok = h.get_by_role_and_label(Role::Button, "OK").rect();
    let cancel = h.get_by_role_and_label(Role::Button, "Cancel").rect();
    let preview = h.get_by_role_and_label(Role::CheckBox, PREVIEW).rect();
    assert!(ok.min.x >= field.max.x && cancel.min.x >= field.max.x && preview.min.x >= field.max.x);
    assert!(ok.max.y <= cancel.min.y && cancel.max.y <= preview.min.y);

    for (index, toggled) in [Toggled::True, Toggled::False, Toggled::True].into_iter().enumerate() {
        if index != 0 {
            toggle_preview(&mut h);
        }
        assert_eq!(h.get_by_role_and_label(Role::CheckBox, PREVIEW).accesskit_node().toggled(), Some(toggled));
        assert_eq!(adjust_dialog::hosted(h.state(), adjust_dialog::open_value(h.state()).unwrap().id).unwrap().is_previewing(), toggled == Toggled::True,);
    }
}

fn pixel(app: &PhotocraftApp) -> f32 {
    photocraft_compose::render(&app.session.active().unwrap().doc, Rect::new(0, 0, 1, 1)).px[0][0]
}

#[test]
fn initial_exposure_field_replaces_the_value_and_enter_applies_it() {
    let mut h = open(EXPOSURE);
    let before = pixel(h.state());
    h.event(Event::Text("1.25".into()));
    h.run_steps(2);
    h.key_press(Key::Enter);
    h.run_steps(5);
    assert!(adjust_dialog::open_value(h.state()).is_none(), "Enter confirms the typed value");
    let expected = before * 2f32.powf(1.25 / 2.2);
    assert!((pixel(h.state()) - expected).abs() < 1.5 / 255.0, "typing replaced the default value");
}

#[test]
fn alt_reset_keeps_exposure_open_and_escape_cancels() {
    let mut h = open(EXPOSURE);
    let before = pixel(h.state());
    let id = adjust_dialog::open_value(h.state()).unwrap().id;
    assert!(adjust_dialog::apply_params(h.state_mut(), id, &json!({"exposure": 2.0})));
    h.event(Event::ModifiersChanged(Modifiers::ALT));
    h.run_steps(3);
    let reset = h.get_by_role_and_label(Role::Button, "Reset").rect().center();
    h.event(Event::PointerMoved(reset));
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: reset, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::ALT });
        h.run_steps(1);
    }
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
    assert_eq!(adjust_dialog::open_params(h.state()).unwrap()["exposure"], json!(0.0));
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(adjust_dialog::open_value(h.state()).is_none());
    assert_eq!(pixel(h.state()), before);
}

#[test]
fn other_adjustments_keep_their_footer_buttons() {
    let h = open("image.adjustments.vibrance");
    let ok = h.get_by_role_and_label(Role::Button, "OK").rect();
    let cancel = h.get_by_role_and_label(Role::Button, "Cancel").rect();
    assert!((ok.center().y - cancel.center().y).abs() < 1.0);
    h.get_by_role_and_label(Role::CheckBox, "Preview");
}
