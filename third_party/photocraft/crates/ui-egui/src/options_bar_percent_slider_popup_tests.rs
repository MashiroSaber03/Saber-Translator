//! #16810: the painting tools' % fields (Opacity, Flow, Smoothing; the Mixer Brush's Wet, Load, Mix and Flow) have
//! the small ▾ after the field that opens a slider under it. A click on the track sets that value and the slider
//! stays open; Enter closes it and keeps the value, Escape closes it and puts back the value from before it opened.
//! A tool option changed through the slider adds no history state.

use egui::accesskit::Role;
use egui::{Key, Pos2, Rect, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The options bar of a new document with `tool`, wide enough to show every field without scrolling.
fn bar(tool: Tool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(2400.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The rect of the field named `label`, with or without its caption's colon.
fn field(h: &H, label: &str) -> Rect {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == label))
        .unwrap_or_else(|| panic!("the {label} field"))
        .rect()
}

/// The ▾ of the field named `label`: its Slider button, inside the field.
fn chevron(h: &H, label: &str) -> Option<Rect> {
    let field = field(h, label);
    h.query_all_by_role(Role::Button)
        .filter(|n| n.accesskit_node().label().is_some_and(|l| l == "Slider"))
        .map(|n| n.rect())
        .find(|rect| field.contains(rect.center()))
}

/// The open slider's track, if one is open.
fn slider(h: &H) -> Option<Rect> {
    h.query_all_by_role(Role::Slider).next().map(|n| n.rect())
}

fn click(h: &mut H, at: Pos2) {
    h.hover_at(at);
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE });
    h.run_steps(3);
}

fn history_len(h: &H) -> usize {
    h.state().session.active().unwrap().history.entries().len()
}

#[test]
fn every_painting_tool_percent_field_has_the_slider_chevron() {
    let fields: [(Tool, &[&str]); 4] = [
        (Tool::Brush, &["Opacity", "Flow", "Smoothing"]),
        (Tool::Pencil, &["Opacity", "Smoothing"]),
        (Tool::Eraser, &["Opacity", "Flow"]),
        (Tool::MixerBrush, &["Wet", "Load", "Mix", "Flow"]),
    ];
    for (tool, labels) in fields {
        let h = bar(tool);
        for label in labels {
            assert!(chevron(&h, label).is_some(), "{tool:?} {label} has the slider ▾");
        }
    }
}

/// From Opacity 50: the ▾ opens the slider, a click near the track's end raises Opacity and leaves the slider open;
/// `close` then closes it, and the brush holds the slider's value (Enter) or the value from before it opened (Escape).
/// Returns that value from before, the value the click set, and the value after closing. No history state.
fn opacity_slider_then(close: Key) -> (f32, f32, f32) {
    let mut h = bar(Tool::Brush);
    h.state_mut().session.tools.brush.opacity = 0.5;
    h.run_steps(3);
    let before = history_len(&h);
    let opened_with = h.state().session.tools.brush.opacity;
    let at = chevron(&h, "Opacity").expect("Opacity has the slider ▾");
    click(&mut h, at.center());
    let track = slider(&h).expect("the ▾ opened the slider");
    click(&mut h, Pos2::new(track.left() + track.width() * 0.9, track.center().y));
    let set = h.state().session.tools.brush.opacity;
    assert!(slider(&h).is_some(), "the slider stays open after a click on its track");
    h.key_press(close);
    h.run_steps(3);
    assert!(slider(&h).is_none(), "{close:?} closes the slider");
    assert_eq!(history_len(&h), before, "a tool option set through the slider adds no history state");
    (opened_with, set, h.state().session.tools.brush.opacity)
}

#[test]
fn a_track_click_sets_the_value_and_enter_keeps_it() {
    let (opened_with, set, after) = opacity_slider_then(Key::Enter);
    assert!(set > opened_with, "the track click raised Opacity: {set}");
    assert_eq!(after, set, "Enter keeps the slider's value");
}

#[test]
fn escape_puts_back_the_value_from_before_the_slider_opened() {
    let (opened_with, set, after) = opacity_slider_then(Key::Escape);
    assert!(set > opened_with, "the track click raised Opacity: {set}");
    assert_eq!(after, opened_with, "Escape restores the Opacity from before the slider opened");
}
