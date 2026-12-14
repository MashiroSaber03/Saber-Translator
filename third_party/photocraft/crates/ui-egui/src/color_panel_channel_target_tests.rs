//! #17645: with an alpha channel targeted the Color panel shows one K slider over the Grayscale Ramp, and moving it
//! sets a grey foreground; back on the composite it shows its own mode again. Layer mask and Quick Mask targets keep
//! today's panel.

use craft::color_ui::ui::{ColorPanelMode, ColorPanelRamp};
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::alpha_target;
use crate::PhotocraftApp;

/// An RGB document with a pixel layer "Top", foreground 0,200,0, an alpha channel "Alpha 1", the panel in RGB Sliders.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#00c800"})).unwrap();
    app.run("channel.new", json!({"name": "Alpha 1"})).unwrap();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    app.ui.color_panel.panel.mode = ColorPanelMode::RgbSliders;
    app
}

/// The Color tab for `app` in a 300 x 200 pt group.
fn color_tab(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(300.0, 200.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                crate::panels::color::panel(app, ui);
            }
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::studio());
    h.run_steps(3);
    h
}

/// The channels of the panel's slider rows, by their accessible names (the K row is named "Gray").
fn letters(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<String> {
    ["Red", "Green", "Blue", "Gray", "Cyan", "Magenta", "Yellow", "Black"]
        .into_iter()
        .filter(|l| h.query_all_by_role(Role::Slider).any(|n| n.accesskit_node().label().is_some_and(|label| label == *l)))
        .map(str::to_owned)
        .collect()
}

#[test]
fn an_alpha_target_shows_one_k_slider_and_the_composite_its_own_mode() {
    let mut app = app();
    app.run("channel.target", json!({"channel": {"alpha": 0}})).unwrap();
    assert!(alpha_target(&app));
    let shown = app.ui.color_panel.shown(true);
    assert_eq!((shown.mode, shown.ramp), (ColorPanelMode::GrayscaleSlider, ColorPanelRamp::GrayscaleRamp));
    let mut h = color_tab(app);
    assert_eq!(letters(&h), ["Gray"], "one K slider");
    assert_eq!(h.state().ui.color_panel.panel.mode, ColorPanelMode::RgbSliders, "the stored mode stays");
    assert_eq!(h.state().session.tools.foreground, photocraft_engine::ToolState::MASK_COLORS[0], "Alpha uses the mask foreground");

    // Drag along the K slider: the foreground becomes a grey.
    let rect = h.query_all_by_role(Role::Slider).find(|n| n.accesskit_node().label().is_some_and(|l| l == "Gray")).expect("the K slider").rect();
    let (from, to) = (rect.left_center() + vec2(2.0, 0.0), rect.center());
    h.hover_at(from);
    h.run_steps(1);
    h.drag_at(from);
    h.run_steps(1);
    for i in 1..=6 {
        h.hover_at(from + (to - from) * (i as f32 / 6.0));
        h.run_steps(1);
    }
    h.drop_at(to);
    h.run_steps(3);
    let [r, g, b, _] = h.state().session.tools.foreground;
    assert!((r - g).abs() < 1e-3 && (g - b).abs() < 1e-3, "a grey foreground: {:?}", [r, g, b]);
    assert!(r > 0.05 && r < 0.95, "K moved to a mid grey: {r}");

    h.state_mut().run("channel.target", json!({"channel": "composite"})).unwrap();
    h.run_steps(3);
    assert_eq!(letters(&h), ["Red", "Green", "Blue"], "the composite shows RGB Sliders again");
    assert_eq!(h.state().session.tools.foreground, [0.0, 200.0 / 255.0, 0.0, 1.0], "the composite foreground is restored");
}

#[test]
fn layer_mask_and_quick_mask_targets_keep_the_panel() {
    let mut app = app();
    let top = app.session.active().unwrap().active_layer.unwrap();
    app.run("layer.layerMask.revealAll", json!({"layer": top.0})).unwrap();
    app.run("channel.target", json!({"channel": "mask"})).unwrap();
    assert!(!alpha_target(&app), "a layer mask");
    let mut h = color_tab(app);
    assert_eq!(letters(&h), ["Red", "Green", "Blue"], "a layer mask keeps RGB Sliders");

    let app = h.state_mut();
    app.run("channel.target", json!({"channel": "composite"})).unwrap();
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert!(!alpha_target(app), "Quick Mask");
    h.run_steps(3);
    assert_eq!(letters(&h), ["Red", "Green", "Blue"], "Quick Mask keeps RGB Sliders");
}

#[test]
fn settings_changed_while_forced_keep_the_stored_mode() {
    let mut state = crate::state::ColorPanelState::default();
    state.panel.mode = ColorPanelMode::CmykSliders;
    let mut reported = state.shown(true);
    reported.web_safe_ramp = true;
    state.take(reported, true);
    assert_eq!(state.panel.mode, ColorPanelMode::CmykSliders);
    assert!(state.panel.web_safe_ramp, "other settings are taken");
    let mut reported = state.shown(false);
    reported.mode = ColorPanelMode::LabSliders;
    state.take(reported, false);
    assert_eq!(state.panel.mode, ColorPanelMode::LabSliders);
}
