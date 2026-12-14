//! #11817: a Size or Hardness typed past its range in the Brush Preset picker takes the closest value and opens the
//! range alert; the picker stays open under it and after OK. A value in range (a typed fraction cut off) and a slider
//! press open none.

use crate::app::framework::BuildApp as _;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 20, "hardness": 0.5}})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).with_step_dt(1.0 / 60.0).with_context(app.ctx().clone()).build_app(
        |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            // The canvas shows the picker itself (`canvas_tool_menu::run`).
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
            crate::dialogs::run(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    let c = h.state().last_canvas_rect.center();
    crate::brush_picker::open(h.state_mut(), [c.x, c.y]);
    h.run_steps(3);
    h
}

/// Type `text` into the picker's `n`th spin field (0 Size, 1 Hardness), then Tab.
fn type_into(h: &mut Harness<'static, Box<PhotocraftApp>>, n: usize, text: &str) {
    h.get_all_by_role(egui::accesskit::Role::SpinButton).nth(n).expect("the field").click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(3);
}

fn alerts(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().framework.dialogs.open_dialogs().len()
}

fn size_and_hardness(h: &Harness<'static, Box<PhotocraftApp>>) -> (f32, f32) {
    let b = &h.state().session.tools.brush;
    (b.size, b.hardness)
}

#[test]
fn size_and_hardness_typed_out_of_range_alert_and_the_picker_stays_open() {
    for (n, typed, want) in [(0, "9999", (5000.0, 0.5)), (0, "0", (1.0, 0.5)), (1, "150", (20.0, 1.0))] {
        let mut h = harness();
        type_into(&mut h, n, typed);
        assert_eq!(size_and_hardness(&h), want, "{typed}: the closest value");
        assert_eq!(alerts(&h), 1, "{typed}: one range alert");
        assert!(h.state().ui.brush_picker.is_some(), "{typed}: the picker stays open under the alert");
        h.get_by_label("OK").click();
        h.run_steps(4);
        assert_eq!(alerts(&h), 0, "{typed}: OK closes the alert");
        assert_eq!(size_and_hardness(&h), want, "{typed}: OK keeps the closest value");
        assert!(h.state().ui.brush_picker.is_some(), "{typed}: the picker stays open after OK");
    }
}

#[test]
fn a_value_in_range_and_a_slider_press_open_no_alert() {
    let mut h = harness();
    type_into(&mut h, 0, "2.5");
    assert_eq!(size_and_hardness(&h).0, 2.0, "a typed fraction is cut off, not rounded");
    type_into(&mut h, 0, "40");
    assert_eq!(size_and_hardness(&h).0, 40.0);
    let slider = h
        .get_all_by_role(egui::accesskit::Role::Slider)
        .find(|n| n.accesskit_node().label().as_deref() == Some("Hardness"))
        .expect("the Hardness slider")
        .rect();
    let at = slider.left_center() + vec2(slider.width() * 0.8, 0.0);
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert!(size_and_hardness(&h).1 > 0.5, "the press moved Hardness");
    assert_eq!(alerts(&h), 0, "nothing was typed out of range");
}

/// Presses the primary button at `at` and lets it go.
fn press_at(h: &mut Harness<'static, Box<PhotocraftApp>>, at: egui::Pos2) {
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// #13064: Size typed out of range, then a press outside closes the picker before the field loses focus. The close
/// commits the value with its one alert; nothing is left pending, so reopening and tabbing out of Size alerts no more.
#[test]
fn a_value_left_typed_when_the_picker_closes_raises_no_alert_after_reopening() {
    let mut h = harness();
    h.get_all_by_role(egui::accesskit::Role::SpinButton).next().expect("the Size field").click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.event(Event::Text("9999".into()));
    h.run_steps(1);
    let canvas = h.state().last_canvas_rect;
    press_at(&mut h, canvas.left_top() + vec2(4.0, 4.0));
    assert!(h.state().ui.brush_picker.is_none(), "the press outside closed the picker");
    assert_eq!(size_and_hardness(&h), (5000.0, 0.5), "the close commits the closest value");
    assert_eq!(alerts(&h), 1, "one range alert for the typed value");
    h.get_by_label("OK").click();
    h.run_steps(4);
    let kept = size_and_hardness(&h);

    let c = canvas.center();
    crate::brush_picker::open(h.state_mut(), [c.x, c.y]);
    h.run_steps(3);
    h.get_all_by_role(egui::accesskit::Role::SpinButton).next().expect("the Size field").click();
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(3);
    assert_eq!(alerts(&h), 0, "tabbing out of an untouched Size raises no alert");
    assert_eq!(size_and_hardness(&h), kept, "the size is unchanged");
}
