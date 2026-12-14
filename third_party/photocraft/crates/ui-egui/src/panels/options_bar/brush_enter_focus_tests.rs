//! #17611: with the Brush, Enter on the canvas puts the keyboard in the options bar's Opacity field
//! with its whole text selected, as in the reference application: typing 37 and Enter then sets
//! 37 % and the keyboard leaves the field, a second Enter leaves the field with the value
//! unchanged, Tab goes on to Flow, a selection stays, and an Enter pressed during a stroke changes
//! nothing. No history state is added.

use egui::{Event, Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::NodeT;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::testing::{key, move_to, press, release};
use crate::state::Tool;

/// The desktop shell (options bar included) on an 800 x 600 white document with the Brush picked
/// at 100 % opacity.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
        app.ui.tool = Tool::Brush;
        crate::paint_mouse::sync_tool_brush(&mut app);
        app.run("tools.setBrush", json!({"brush": {"opacity": 1.0, "flow": 1.0}})).unwrap();
        app
    });
    h.run_steps(8);
    h
}

/// A key pressed and released as the platform sends it (the physical key too), then the frames that run it.
fn press_key(h: &mut Harness<'static, Box<PhotocraftApp>>, key: Key) {
    h.event(Event::Key { key, physical_key: Some(key), pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.event(Event::Key { key, physical_key: Some(key), pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// The accessible label of the control that has the keyboard, without a trailing colon.
fn focused(h: &Harness<'static, Box<PhotocraftApp>>) -> Option<String> {
    h.root()
        .children_recursive()
        .find(|n| n.accesskit_node().is_focused())
        .and_then(|n| n.accesskit_node().label())
        .map(|label| label.trim_end_matches(':').to_owned())
}

fn opacity(h: &Harness<'static, Box<PhotocraftApp>>) -> f32 {
    h.state().session.tools.brush.opacity
}

fn steps(h: &Harness<'static, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

#[test]
fn enter_puts_the_keyboard_in_opacity_and_typing_replaces_its_value() {
    let mut h = harness();
    h.state_mut().run("select.all", json!({})).unwrap();
    h.run_steps(2);
    let before = steps(&h);
    assert_ne!(focused(&h).as_deref(), Some("Opacity"), "Opacity has no keyboard yet");
    press_key(&mut h, Key::Enter);
    assert_eq!(focused(&h).as_deref(), Some("Opacity"), "Enter puts the keyboard in Opacity");
    // The whole text is selected: "37" makes 37 %, not 10037 clamped to 100.
    h.event(Event::Text("37".into()));
    h.run_steps(1);
    press_key(&mut h, Key::Enter);
    assert!((opacity(&h) - 0.37).abs() < 1e-4, "Opacity took the typed value: {}", opacity(&h));
    assert_ne!(focused(&h).as_deref(), Some("Opacity"), "Enter gives the keyboard back");
    let st = h.state();
    assert_eq!(st.ui.tool, Tool::Brush);
    assert!(st.session.active().unwrap().doc.selection.is_some(), "the selection stays");
    assert_eq!(steps(&h), before, "Enter adds no history state");
}

#[test]
fn enter_twice_changes_nothing() {
    let mut h = harness();
    let before = steps(&h);
    press_key(&mut h, Key::Enter);
    assert_eq!(focused(&h).as_deref(), Some("Opacity"));
    press_key(&mut h, Key::Enter);
    assert_ne!(focused(&h).as_deref(), Some("Opacity"), "the second Enter leaves the field");
    assert_eq!(steps(&h), before, "no history state");
    assert!((opacity(&h) - 1.0).abs() < 1e-4, "Opacity is unchanged: {}", opacity(&h));
}

#[test]
fn tab_from_opacity_reaches_flow() {
    let mut h = harness();
    press_key(&mut h, Key::Enter);
    assert_eq!(focused(&h).as_deref(), Some("Opacity"));
    let mut reached = Vec::new();
    for _ in 0..3 {
        press_key(&mut h, Key::Tab);
        reached.push(focused(&h));
        if reached.last().is_some_and(|f| f.as_deref() == Some("Flow")) {
            break;
        }
    }
    assert_eq!(reached.last().cloned().flatten().as_deref(), Some("Flow"), "Tab goes on to Flow: {reached:?}");
}

#[test]
fn enter_during_a_stroke_is_ignored() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.ui.tool = Tool::Brush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let before = app.session.active().unwrap().history.past_len();
    press(&mut app, [200.0, 300.0], Modifiers::NONE);
    move_to(&mut app, [300.0, 300.0], Modifiers::NONE);
    key(&mut app, Key::Enter, Modifiers::NONE);
    move_to(&mut app, [500.0, 300.0], Modifiers::NONE);
    release(&mut app, [500.0, 300.0], Modifiers::NONE);
    app.sync_views();
    assert_eq!(app.session.active().unwrap().history.past_len(), before + 1, "one Brush Tool state, at the release");
    assert!(!app.ui.focus_brush_opacity, "no jump to the options bar mid-stroke");
}
