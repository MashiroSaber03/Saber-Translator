//! #17518: the Gradient bar exposes the settings used when a drag paints a layer mask.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::BlendMode;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120, "background": "white"})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = false;
    app.ui.tool_options.gradient_dither = false;
    app
}

fn bar(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(1800.0, 300.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

fn masked_pixels() -> Box<PhotocraftApp> {
    let mut app = app();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    app
}

fn has_opacity(h: &Harness<'_, Box<PhotocraftApp>>) -> bool {
    h.query_all_by_role(Role::SpinButton).any(|node| node.accesskit_node().label().as_deref().is_some_and(|label| label.trim_end_matches(':') == "Opacity"))
}

fn has_normal_mode(h: &Harness<'_, Box<PhotocraftApp>>) -> bool {
    h.query_all_by_role(Role::ComboBox).any(|node| node.value().as_deref() == Some("Normal"))
}

#[test]
fn the_gradient_bar_shows_mask_paint_controls_only_for_layer_masks() {
    for (command, expected) in
        [("layer.newFillLayer.solidColor", true), ("layer.newAdjustmentLayer.curves", true), ("layer.newFillLayer.gradient", false), ("layer.new.group", false)]
    {
        let mut app = app();
        app.run(command, json!({})).unwrap();
        if command != "layer.new.group" {
            app.run("channel.target", json!({"channel": "mask"})).unwrap();
        }
        let h = bar(app);
        assert_eq!(has_normal_mode(&h), expected, "{command}: Mode");
        assert_eq!(has_opacity(&h), expected, "{command}: Opacity");
    }

    for (command, expected) in [("layer.newFillLayer.solidColor", true), ("layer.newFillLayer.gradient", false)] {
        let mut app = app();
        app.run(command, json!({})).unwrap();
        let layer = app.session.active().unwrap().active_layer.unwrap();
        app.run("layer.hideLayers", json!({"layer": layer.0})).unwrap();
        app.run("channel.target", json!({"channel": "mask"})).unwrap();
        let active = app.session.active().unwrap();
        assert_eq!(active.active_layer, Some(layer));
        assert!(!active.doc.layer(layer).unwrap().visible);
        assert_eq!(crate::canvas::paint_target(&app).as_str(), Some("mask"));
        let h = bar(app);
        assert_eq!(has_normal_mode(&h), expected, "hidden {command}: Mode");
        assert_eq!(has_opacity(&h), expected, "hidden {command}: Opacity");
    }

    let mut vector_mask = app();
    vector_mask.run("layer.newAdjustmentLayer.curves", json!({})).unwrap();
    vector_mask.run("layer.vectorMask.revealAll", json!({})).unwrap();
    vector_mask.run("channel.target", json!({"channel": "vectorMask"})).unwrap();
    let h = bar(vector_mask);
    assert!(!has_normal_mode(&h) && !has_opacity(&h), "the adjustment layer's vector mask");

    let mut h = bar(masked_pixels());
    assert!(has_normal_mode(&h) && has_opacity(&h));
    h.state_mut().run("channel.target", json!({"channel": "composite"})).unwrap();
    h.run_steps(4);
    assert!(!has_normal_mode(&h) && !has_opacity(&h), "the same layer's pixels");
}

#[test]
fn the_mask_drag_uses_the_mode_and_opacity_chosen_on_the_bar() {
    let mut h = bar(masked_pixels());
    h.query_all_by_role(Role::ComboBox).find(|node| node.value().as_deref() == Some("Normal")).unwrap().click();
    h.run_steps(3);
    // The picker renders only its visible rows. Type ahead to reach Difference below them.
    h.event(egui::Event::Text("Difference".into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    h.query_all_by_role(Role::SpinButton)
        .find(|node| node.accesskit_node().label().as_deref().is_some_and(|label| label.trim_end_matches(':') == "Opacity"))
        .unwrap()
        .click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text("40".into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    let app = h.state_mut();
    assert!(!app.ui.tool_options.gradient_classic);
    assert_eq!(app.ui.tool_options.gradient_blend_mode, BlendMode::Difference);
    assert_eq!(app.ui.tool_options.fill_opacity, 40.0);

    let modifiers = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: 20.0, y: 60.0, pressure: 1.0 }, modifiers);
    for x in [100.0, 180.0] {
        tool_event(app, ToolEvent::Move { x, y: 60.0, pressure: 1.0 }, modifiers);
    }
    tool_event(app, ToolEvent::Up { x: 180.0, y: 60.0 }, modifiers);
    assert_eq!(app.session.active().unwrap().doc.layers.len(), 2, "painting leaves the layer stack alone");
    let actual = mask_samples(app);
    assert_eq!(actual, command_samples("difference", 40));
    assert_ne!(actual, command_samples("normal", 40));
    assert_ne!(actual, command_samples("difference", 100));
}

fn mask_samples(app: &PhotocraftApp) -> Vec<f32> {
    let st = app.session.active().unwrap();
    let mask = st.doc.layer(st.active_layer.unwrap()).unwrap().mask.as_ref().unwrap();
    [20, 60, 100, 140, 180].into_iter().map(|x| mask.surface.pixel(x, 60)[0]).collect()
}

fn command_samples(mode: &str, opacity: u32) -> Vec<f32> {
    let mut app = masked_pixels();
    app.run(
        "paint.gradient",
        json!({"from": [20.0, 60.0], "to": [180.0, 60.0], "target": "mask", "classic": false, "mode": mode, "opacity": opacity, "dither": false}),
    )
    .unwrap();
    mask_samples(&app)
}
