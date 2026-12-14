//! #17618: with "Vary Round Brush Hardness on HUD" off, dragging up past the end reaches opacity
//! 0 %, shown as 0 % in the HUD readout while the options bar displays 1 % and a stroke adds its
//! History state without changing any pixel. Typed input, digit keys and `tools.setBrush` keep the
//! 1 % minimum (#11812).

use egui::accesskit::Role;
use egui::{Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::*;
use crate::canvas::{ToolEvent, testing};

fn chord() -> Modifiers {
    Modifiers { alt: true, ctrl: true, ..Default::default() }
}

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": false})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 1.0, "opacity": 1.0}})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#000000"})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    testing::on_a_mac(&app);
    app
}

fn readout(app: &mut PhotocraftApp, ev: ToolEvent) -> Vec<(String, String)> {
    crate::canvas::tool_event_response(app, ev, chord())
        .readout
        .map(|r| r.rows.into_iter().map(|(label, value)| (label.as_str().to_owned(), value)).collect())
        .unwrap_or_default()
}

#[test]
fn hud_drag_reaches_zero_opacity_options_bar_shows_one_and_stroke_paints_nothing() {
    let mut a = app();
    readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    let rows = readout(&mut a, ToolEvent::Move { x: 100.0, y: -350.0, pressure: 1.0 });
    assert_eq!(a.session.tools.brush.opacity, 0.0, "brush opacity reached 0 % during drag");
    assert!(rows.iter().any(|(k, v)| k == "Opacity:" && v == "0%"), "HUD shows Opacity 0 %: {rows:?}");
    readout(&mut a, ToolEvent::Up { x: 100.0, y: -350.0 });
    assert_eq!(a.session.tools.brush.opacity, 0.0, "brush opacity stays 0 % after release");

    // Painting a stroke at 0 % opacity adds a History state and leaves every pixel unchanged.
    let before_px = {
        let st = a.session.active().unwrap();
        st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().clone()
    };
    let before_steps = a.session.active().unwrap().history.past_len();
    a.run("paint.stroke", json!({"points": [[40, 50], [160, 50]]})).unwrap();
    assert_eq!(a.session.active().unwrap().history.past_len(), before_steps + 1, "History state added");
    let after_px = {
        let st = a.session.active().unwrap();
        st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().clone()
    };
    assert_eq!(after_px, before_px, "every pixel unchanged at 0 % opacity");

    // Options bar shows 1 % while the brush still holds 0 %.
    crate::theme::install_fonts(a.ctx());
    crate::theme::apply(a.ctx(), &crate::theme::AppTheme::pro());
    let ctx = a.ctx().clone();
    let mut h = Harness::builder().with_context(ctx).with_size(vec2(2400.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
        },
        a,
    );
    h.run_steps(4);
    let shown = h
        .query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == "Opacity"))
        .and_then(|n| n.accesskit_node().numeric_value())
        .expect("Opacity field in options bar");
    assert_eq!(shown.round(), 1.0, "options bar shows 1 % at 0 % brush opacity");
    assert_eq!(h.state().session.tools.brush.opacity, 0.0, "rendering the options bar keeps 0 % brush opacity");
}

#[test]
fn set_brush_keeps_the_one_percent_minimum() {
    let mut a = app();
    a.run("tools.setBrush", json!({"opacity": 0})).unwrap();
    assert_eq!(a.session.tools.brush.opacity, 0.01, "top-level opacity 0 floors to 1 %");
    a.run("tools.setBrush", json!({"brush": {"opacity": 0}})).unwrap();
    assert_eq!(a.session.tools.brush.opacity, 0.01, "nested brush.opacity 0 floors to 1 %");
}

fn drag_to_zero(a: &mut Box<PhotocraftApp>) {
    readout(a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    readout(a, ToolEvent::Move { x: 100.0, y: -350.0, pressure: 1.0 });
    readout(a, ToolEvent::Up { x: 100.0, y: -350.0 });
    assert_eq!(a.session.tools.brush.opacity, 0.0, "the drag reached 0 %");
}

#[test]
fn a_stored_zero_survives_edits_that_do_not_set_opacity() {
    let mut a = app();
    drag_to_zero(&mut a);
    a.run("tools.setBrush", json!({"brush": {"size": 25}})).unwrap();
    assert_eq!(a.session.tools.brush.opacity, 0.0, "a size edit keeps the stored 0 %");
    a.run("tools.setBrush", json!({"brush": {"flow": 0.5}, "coalesce": "flow"})).unwrap();
    assert_eq!(a.session.tools.brush.opacity, 0.0, "a Flow edit keeps the stored 0 %");
    a.run("tools.setBrush", json!({"opacity": 0})).unwrap();
    assert!(a.session.tools.brush.opacity > 0.0, "an explicit opacity still floors");
}

#[test]
fn a_lost_pointer_restores_a_starting_zero_opacity() {
    let mut a = app();
    drag_to_zero(&mut a);
    readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    readout(&mut a, ToolEvent::Move { x: 100.0, y: 90.0, pressure: 1.0 });
    assert!(a.session.tools.brush.opacity > 0.0, "the drag raised the opacity");
    // A lost pointer puts the start values back; Escape keeps the values reached (#17615).
    let mut resize = std::mem::take(&mut a.brush_resize);
    resize.cancel(&mut a, craft::behavior::CancelReason::Blur);
    a.brush_resize = resize;
    assert_eq!(a.session.tools.brush.opacity, 0.0, "a lost pointer puts back 0 %, not the 1 % floor");
}

#[test]
fn a_coalesced_drag_that_ends_at_zero_replays_to_zero() {
    let mut a = app();
    drag_to_zero(&mut a);
    let (id, params) = a.session.journal.last().cloned().expect("journal entry");
    assert_eq!(id, "tools.setBrush");
    a.run("tools.setBrush", json!({"brush": {"opacity": 1.0}})).unwrap();
    a.run(&id, params).unwrap();
    assert_eq!(a.session.tools.brush.opacity, 0.0, "replaying the folded drag lands on 0 %");
}
