//! #12011: the Classic gradient's Mode dropdown lists Behind third, after Normal and Dissolve, and
//! no Clear; Behind is greyed on the Background, and a Classic drag in Behind paints only the
//! layer's transparency.

use photocraft_doc::BlendMode;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::ToolEvent;
use crate::options_bar_mode_wheel_tests::{harness, mode_dropdown, wheel};
use crate::state::Tool;

#[test]
fn the_classic_gradient_mode_dropdown_has_behind_after_dissolve_and_no_clear() {
    let mut h = harness(Tool::Gradient);
    h.state_mut().ui.tool_options.gradient_classic = true;
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.run_steps(4);
    let at = mode_dropdown(&h).center();
    wheel(&mut h, at, -1.0);
    assert_eq!(h.state().ui.tool_options.gradient_blend_mode, BlendMode::Dissolve);
    wheel(&mut h, at, -1.0);
    assert!(h.state().ui.tool_options.gradient_behind, "Behind follows Dissolve");
    wheel(&mut h, at, -1.0);
    assert!(!h.state().ui.tool_options.gradient_behind, "the next entry leaves Behind");
    assert_eq!(h.state().ui.tool_options.gradient_blend_mode, BlendMode::Darken, "Darken follows Behind: no Clear between");
}

#[test]
fn behind_is_greyed_on_the_background() {
    let mut h = harness(Tool::Gradient);
    h.state_mut().ui.tool_options.gradient_classic = true;
    h.run_steps(4);
    let at = mode_dropdown(&h).center();
    wheel(&mut h, at, -1.0);
    wheel(&mut h, at, -1.0);
    assert!(!h.state().ui.tool_options.gradient_behind, "the wheel steps past the greyed Behind");
    assert_eq!(h.state().ui.tool_options.gradient_blend_mode, BlendMode::Darken);
}

#[test]
fn a_classic_drag_in_behind_keeps_the_layers_pixels() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120, "background": "transparent"})).unwrap();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 120})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = true;
    app.ui.tool_options.gradient_behind = true;
    let m = egui::Modifiers::NONE;
    crate::canvas::tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 60.0, pressure: 1.0 }, m);
    crate::canvas::tool_event(&mut app, ToolEvent::Move { x: 100.0, y: 60.0, pressure: 1.0 }, m);
    crate::canvas::tool_event(&mut app, ToolEvent::Move { x: 180.0, y: 60.0, pressure: 1.0 }, m);
    crate::canvas::tool_event(&mut app, ToolEvent::Up { x: 180.0, y: 60.0 }, m);
    let st = app.session.active().unwrap();
    let s = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    assert_eq!(s.rgba(40, 60), [1.0, 0.0, 0.0, 1.0], "the red under the gradient's dark end stays");
    assert!(s.rgba(150, 60)[3] > 0.99, "the transparent half takes the gradient");
}

#[test]
fn a_stored_behind_drags_normal_on_quick_mask_and_is_greyed_there() {
    // Behind is pixels-only: on Quick Mask the bar greys it and a stored Behind paints the mask in Normal.
    let mut h = harness(Tool::Gradient);
    h.state_mut().ui.tool_options.gradient_classic = true;
    h.state_mut().ui.tool_options.gradient_behind = true;
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.state_mut().run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    h.run_steps(4);
    let at = mode_dropdown(&h).center();
    wheel(&mut h, at, -1.0);
    wheel(&mut h, at, -1.0);
    assert!(!h.state().ui.tool_options.gradient_behind, "the wheel steps past the greyed Behind");
    let app = h.state_mut();
    app.ui.tool_options.gradient_behind = true;
    let steps = app.session.active().unwrap().history.past_len();
    let m = egui::Modifiers::NONE;
    crate::canvas::tool_event(app, ToolEvent::Down { x: 5.0, y: 5.0, pressure: 1.0 }, m);
    crate::canvas::tool_event(app, ToolEvent::Move { x: 40.0, y: 5.0, pressure: 1.0 }, m);
    crate::canvas::tool_event(app, ToolEvent::Up { x: 80.0, y: 5.0 }, m);
    assert_eq!(app.session.active().unwrap().history.past_len(), steps + 1, "the drag painted the Quick Mask");
}
