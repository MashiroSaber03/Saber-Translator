//! #13874: the Frame tool's options-bar stroke is the tool's own, for the next frame drawn; a
//! selected frame keeps its stroke and gets no history step from the bar.
use super::*;
use crate::canvas::{ToolEvent, tool_event};
use crate::i18n::Lang;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

/// A document with a new 100 × 70 frame, selected.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::Frame;
    let m = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 20.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 70.0, y: 55.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 120.0, y: 90.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x: 120.0, y: 90.0 }, m);
    assert!(selected(&app).is_some(), "the new frame is selected");
    app
}

fn bar(app: Box<PhotocraftApp>) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h =
        Harness::builder().with_size(egui::vec2(1400.0, 180.0)).with_context_setup(|ctx| PhotocraftApp::setup_context(ctx, Default::default())).build_ui_state(
            |ui, app| {
                let _language = crate::i18n::language_scope(Lang::EN);
                ui.horizontal(|ui| super::options_bar(app, ui, Tool::Frame));
            },
            app,
        );
    h.run_steps(4);
    h
}

fn entries(app: &PhotocraftApp) -> Vec<String> {
    app.session.active().unwrap().history.entries()
}

fn frame_stroke(app: &PhotocraftApp) -> Option<photocraft_doc::ShapeStroke> {
    selected(app).and_then(|l| l.frame.as_ref()).unwrap().stroke.clone()
}

fn type_width(h: &mut Harness<'static, Box<PhotocraftApp>>, text: &str) {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some("Set Frame stroke width")).expect("the width field").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
}

#[test]
fn options_bar_changes_leave_the_selected_frame_alone() {
    let mut app = app();
    app.ui.frame_tool.stroke = Some(default_stroke_style());
    let before = entries(&app);
    let mut h = bar(app);
    type_width(&mut h, "4");
    assert_eq!(h.state().ui.frame_tool.stroke.as_ref().map(|s| s.width), Some(4.0), "the tool's stroke changed");
    assert_eq!(frame_stroke(h.state()), None, "the frame keeps no stroke");
    assert_eq!(entries(h.state()), before, "no history step");
}

#[test]
fn a_frame_with_its_own_stroke_selected_keeps_it_and_the_bar_edits_the_tools() {
    let mut app = app();
    let id = selected(&app).unwrap().id;
    app.run("layer.frame.set", json!({"layer": id.0, "stroke": {"color": [0.0, 0.0, 1.0, 1.0], "width": 6.0, "align": "inside"}})).unwrap();
    let mut h = bar(app);
    type_width(&mut h, "2");
    assert_eq!(frame_stroke(h.state()).map(|s| (s.width, s.align)), Some((6.0, photocraft_doc::StrokeAlign::Inside)), "the frame's own stroke");
    assert_eq!(h.state().ui.frame_tool.stroke, None, "the tool's stroke stays off");
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 2.0, "kept for when a colour turns it on");
}
