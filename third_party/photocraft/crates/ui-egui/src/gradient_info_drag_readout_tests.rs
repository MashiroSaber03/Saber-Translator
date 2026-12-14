//! Classic Gradient measurements and live Gradient press-point readouts (#17535).

use craft::color_ui::ui::{InfoMeasure, InfoReadings};
use craft::ui::runtime::env::Env;
use egui::{Event, Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::to_screen;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::state::Tool;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn harness(classic: bool) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 620, "height": 430, "background": "white"})).unwrap();
    app.run("prefs.set", json!({"path": "unitsAndRulers.rulers", "value": "pixels"})).unwrap();
    app.session
        .edit("Distinct color under the end point", |doc, active| {
            let surface = doc.layer_mut((*active).unwrap()).unwrap().surface_mut().unwrap();
            surface.fill_rect(photocraft_geom::Rect::new(0, 0, 300, 430), &[0.9, 0.2, 0.1, 1.0]);
            surface.fill_rect(photocraft_geom::Rect::new(300, 0, 620, 430), &[0.2, 0.4, 0.8, 1.0]);
            Ok(())
        })
        .unwrap();
    app.sync_views();
    crate::tool_memory::select(&mut app, Tool::Gradient);
    app.ui.tool_options.gradient_classic = classic;
    let mut h = app_harness(app);
    let view = &mut h.state_mut().ui.views[0];
    view.zoom = 1.0;
    view.center = [310.0, 215.0];
    view.clear_pending();
    h.run_steps(4);
    assert_eq!(h.state().current_zoom(), 1.0);
    h
}

fn button(h: &mut AppHarness, at: [f64; 2], pressed: bool, modifiers: Modifiers) {
    let pos = to_screen(h.state(), at);
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerMoved(pos));
    h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers });
    h.run_steps(2);
}

fn move_pointer(h: &mut AppHarness, at: [f64; 2], modifiers: Modifiers) {
    let pos = to_screen(h.state(), at);
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerMoved(pos));
    h.run_steps(2);
}

fn xy<'a>(readings: &'a InfoReadings<'_>) -> [&'a str; 2] {
    let [x, y] = readings.position.as_ref().expect("the Info panel reports a point");
    [x.as_str(), y.as_str()]
}

#[test]
fn info_classic_gradient_reports_forward_reverse_and_snapped_measurements() {
    let mut h = harness(true);
    for (from, to, mods, delta, angle, length, end) in [
        ([99.25, 299.25], [499.25, 399.25], Modifiers::NONE, [400.0, 100.0], -14.0, 412.31, ["499", "399"]),
        ([499.25, 399.25], [99.25, 299.25], Modifiers::NONE, [-400.0, -100.0], 166.0, 412.31, ["99", "299"]),
        ([499.25, 399.25], [102.25, 247.25], Modifiers::SHIFT, [-397.0, 0.0], 180.0, 397.00, ["102", "399"]),
        // The press lands in the canvas area just left of the document.
        ([-15.75, 99.25], [84.25, 99.25], Modifiers::NONE, [100.0, 0.0], 0.0, 100.0, ["84", "99"]),
    ] {
        button(&mut h, from, true, Modifiers::NONE);
        move_pointer(&mut h, to, mods);
        assert!(h.state().canvas_tools.gradient.started, "the canvas starts a Classic Gradient drag at {from:?}");
        let readings = super::readings(h.state_mut(), &[]);
        assert_eq!(xy(&readings), end, "the constrained endpoint");
        assert!(readings.color.is_none(), "the normal color values are hidden");
        let Some(InfoMeasure::Move { delta: offset, angle: shown_angle, length: shown_length, .. }) = readings.measure else {
            panic!("Classic Gradient did not show its measurements");
        };
        let locale = Env::of_root(&h.ctx);
        let format = locale.format();
        assert_eq!(offset.map(|value| value.as_str().to_owned()), delta.map(|value| format.number_ungrouped(value, 0)));
        assert_eq!(shown_angle.as_str(), format!("{}°", format.number_ungrouped(angle, 1)));
        assert_eq!(shown_length.as_str(), format.number_ungrouped(length, 2));
        button(&mut h, to, false, mods);
        let readings = super::readings(h.state_mut(), &[]);
        assert!(readings.measure.is_none());
        assert!(readings.color.is_some());
    }
}

#[test]
fn info_live_gradient_keeps_the_press_color_and_point_until_release() {
    let mut h = harness(false);
    let from = [99.25, 299.25];
    let to = [499.25, 399.25];
    move_pointer(&mut h, from, Modifiers::NONE);
    let press_color = super::readings(h.state_mut(), &[]).color.expect("color at the press point");
    button(&mut h, from, true, Modifiers::NONE);
    move_pointer(&mut h, to, Modifiers::NONE);
    assert!(h.state().canvas_tools.gradient.started);
    let readings = super::readings(h.state_mut(), &[]);
    assert_eq!(xy(&readings), ["99", "299"]);
    assert_eq!(readings.color, Some(press_color));
    assert!(readings.measure.is_none());

    button(&mut h, to, false, Modifiers::NONE);
    let readings = super::readings(h.state_mut(), &[]);
    assert_eq!(xy(&readings), ["499", "399"]);
    assert_ne!(readings.color.expect("color at the end point"), press_color);
    assert!(readings.measure.is_none());
}
