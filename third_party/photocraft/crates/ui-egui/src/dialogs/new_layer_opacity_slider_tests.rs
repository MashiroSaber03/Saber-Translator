//! #17373: the New Layer dialog's Opacity field has the arrow that opens a 0-100 % slider, as in the reference
//! application; the arrow is no Tab stop.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::COMMAND;
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

/// A document with the New Layer dialog open over it.
fn dialog() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, COMMAND, json!({})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .with_max_steps(64)
        .with_context(ctx)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    h.run_steps(4);
    h
}

fn opacity(h: &H) -> f64 {
    h.get_by_role_and_label(Role::SpinButton, "Opacity").accesskit_node().numeric_value().expect("the Opacity field has a number")
}

/// The point `fraction` of the way along the open slider's track, at its middle height.
fn on_track(h: &H, fraction: f32) -> egui::Pos2 {
    let track = h.get_by_role(Role::Slider).rect();
    egui::pos2(track.left() + track.width() * fraction, track.center().y)
}

#[test]
fn the_arrow_opens_a_slider_that_sets_the_field_live_and_ok_uses_its_whole_percent() {
    let mut h = dialog();
    assert_eq!(h.query_all_by_role(Role::Slider).count(), 0, "no slider until the arrow is clicked");
    h.get_by_role_and_label(Role::Button, "Slider").click();
    h.run_steps(4);
    let start = opacity(&h);

    let near_end = on_track(&h, 0.9);
    h.hover_at(near_end);
    h.drag_at(near_end);
    h.run_steps(2);
    let middle = on_track(&h, 0.5);
    h.hover_at(middle);
    h.run_steps(2);
    let pressed = opacity(&h);
    assert!(pressed < start, "dragging to the middle of the track moves the field down from {start} while the button is held, got {pressed}");
    let further = on_track(&h, 0.8);
    h.hover_at(further);
    h.run_steps(2);
    let dragged = opacity(&h);
    assert!(dragged > pressed, "dragging right raises the field live, {pressed} to {dragged}");
    h.drop_at(further);
    h.run_steps(2);
    let value = opacity(&h);
    assert_eq!(value.fract(), 0.0, "whole percents, got {value}");

    // A click outside the popup closes it and keeps the value.
    h.get_by_role_and_label(Role::TextInput, "Name").click();
    h.run_steps(4);
    assert_eq!(h.query_all_by_role(Role::Slider).count(), 0, "a click outside closes the slider");
    assert_eq!(opacity(&h), value);

    let id = super::testing::top(h.state());
    let ctx = h.ctx.clone();
    crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    let layer = h.state().session.active().unwrap().doc.layers.last().unwrap().opacity;
    assert!((f64::from(layer) * 100.0 - value).abs() < 1e-3, "the new layer's opacity {layer} is the field's {value} %");
}

#[test]
fn tab_skips_the_slider_arrow() {
    let mut h = dialog();
    assert!(h.query_by_role_and_label(Role::Button, "Slider").is_some(), "the Opacity field has the arrow");
    h.get_by_role_and_label(Role::SpinButton, "Opacity").click();
    h.run_steps(2);
    assert!(h.get_by_role_and_label(Role::SpinButton, "Opacity").is_focused());
    h.key_press(egui::Key::Tab);
    h.run_steps(2);
    assert!(!h.get_by_role_and_label(Role::SpinButton, "Opacity").is_focused(), "Tab leaves the field");
    assert!(!h.get_by_role_and_label(Role::Button, "Slider").is_focused(), "Tab passes over the arrow");
}
