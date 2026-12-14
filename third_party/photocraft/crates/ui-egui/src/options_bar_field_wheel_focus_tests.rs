//! #19747: the wheel changes an options bar number field only after a click into it. Over an unfocused field (or its
//! label) it does nothing and the field does not take the focus; once the field has the focus it steps it with the
//! pointer over the field or another one, and over the canvas it leaves the field, its focus and the view alone.

use egui::accesskit::Role;
use egui::{Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The whole app with a new document and `tool` active, so the canvas is under the options bar.
fn app_with(tool: Tool) -> H {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.ui.tool = tool;
        app
    });
    h.run_steps(8);
    h
}

/// The options bar field named `label`, with or without its caption's colon.
fn field<'a>(h: &'a H, label: &str) -> egui_kittest::Node<'a> {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == label))
        .unwrap_or_else(|| panic!("the {label} field"))
}

fn value(h: &H, label: &str) -> f64 {
    field(h, label).accesskit_node().numeric_value().unwrap_or_else(|| panic!("the {label} field's value"))
}

/// `notches` plain wheel notches with the pointer at `at`: up when positive, down when negative.
fn wheel(h: &mut H, at: Pos2, notches: i32) {
    h.hover_at(at);
    h.run_steps(1);
    for _ in 0..notches.unsigned_abs() {
        h.event(egui::Event::MouseWheel {
            source: egui::MouseWheelSource::Unknown,
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, notches.signum() as f32),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        });
        h.run_steps(2);
    }
    h.run_steps(4);
}

/// The middle of the document window, under the options bar.
fn canvas(h: &H) -> Pos2 {
    let bar = field(h, "Opacity").rect();
    Pos2::new(640.0, bar.bottom() + 400.0)
}

#[test]
fn the_wheel_over_an_unfocused_field_leaves_it_and_does_not_focus_it() {
    // Each field turned the way it could move from its default: Opacity down from 100 %, Feather up from 0.
    for (tool, label, notches) in [(Tool::Brush, "Opacity", -3), (Tool::RectMarquee, "Feather", 3), (Tool::Type, "Set font size", 3)] {
        let mut h = app_with(tool);
        let before = value(&h, label);
        let at = field(&h, label).rect().center();
        wheel(&mut h, at, notches);
        assert_eq!(value(&h, label), before, "{tool:?} {label}: 3 notches over the unfocused field change nothing");
        assert!(!field(&h, label).is_focused(), "{tool:?} {label}: the wheel does not focus the field");
    }
}

#[test]
fn the_wheel_over_the_opacity_label_leaves_an_unfocused_field() {
    let mut h = app_with(Tool::Brush);
    let before = value(&h, "Opacity");
    let rect = field(&h, "Opacity").rect();
    // The `Opacity:` caption sits just before the field.
    wheel(&mut h, Pos2::new(rect.left() - 12.0, rect.center().y), -3);
    assert_eq!(value(&h, "Opacity"), before, "3 notches over the label change nothing");
}

#[test]
fn a_focused_field_steps_over_itself_and_over_another_field_but_not_over_the_canvas() {
    let mut h = app_with(Tool::Brush);
    field(&h, "Opacity").click();
    h.run_steps(4);
    assert!(field(&h, "Opacity").is_focused(), "the click focused Opacity");
    // Down from the default 100 %, so every notch has room to move.
    let start = value(&h, "Opacity");
    let at = field(&h, "Opacity").rect().center();
    wheel(&mut h, at, -3);
    let stepped = value(&h, "Opacity");
    assert!(stepped < start, "3 notches over the focused field step it down: {start} -> {stepped}");

    let flow = value(&h, "Flow");
    let at = field(&h, "Flow").rect().center();
    wheel(&mut h, at, -2);
    assert!(value(&h, "Opacity") < stepped, "over Flow, the wheel still steps the focused Opacity");
    assert_eq!(value(&h, "Flow"), flow, "and leaves Flow");

    let opacity = value(&h, "Opacity");
    let (zoom, center) = {
        let v = &h.state().ui.views[0];
        (v.zoom, v.center)
    };
    let at = canvas(&h);
    wheel(&mut h, at, -3);
    assert_eq!(value(&h, "Opacity"), opacity, "over the canvas the wheel leaves the field");
    assert!(field(&h, "Opacity").is_focused(), "and the field keeps the focus");
    assert_eq!(h.state().ui.views[0].zoom, zoom, "and the view's zoom");
    assert_eq!(h.state().ui.views[0].center, center, "and the view's centre");
}
