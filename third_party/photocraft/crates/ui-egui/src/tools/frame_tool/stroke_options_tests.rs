//! #13873: the Frame tool's options bar shows a stroke swatch (No Color by default), a 1 px width
//! field taking 0–288 px with decimals, and the alignment, always; a colour turns the stroke on and
//! the next frame drawn takes it.
use super::*;
use crate::canvas::{ToolEvent, tool_event};
use crate::i18n::Lang;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.tool = Tool::Frame;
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

const WIDTH: &str = "Set Frame stroke width";

fn type_width(h: &mut Harness<'static, Box<PhotocraftApp>>, text: &str) {
    h.query_all_by_role(Role::SpinButton).find(|n| n.accesskit_node().label().as_deref() == Some(WIDTH)).expect("the width field").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(text.into()));
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
}

fn draw(app: &mut PhotocraftApp, from: [f64; 2], to: [f64; 2]) {
    let m = egui::Modifiers::NONE;
    crate::canvas::testing::frame(app);
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: (from[0] + to[0]) / 2.0, y: (from[1] + to[1]) / 2.0, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x: to[0], y: to[1] }, m);
}

fn last_frame_stroke(app: &PhotocraftApp) -> Option<photocraft_doc::ShapeStroke> {
    let st = app.session.active().unwrap();
    st.doc.walk().into_iter().filter_map(|(_, _, l)| l.frame.clone()).next_back().expect("a frame").stroke
}

#[test]
fn swatch_width_and_alignment_are_always_shown_with_the_defaults() {
    let h = bar(app());
    assert!(h.query_by_label("Stroke Color").is_some(), "the swatch");
    assert!(h.query_by_role_and_label(Role::CheckBox, "Stroke").is_none(), "no Stroke check box");
    assert!(h.query_all_by_role(Role::SpinButton).any(|n| n.accesskit_node().label().as_deref() == Some(WIDTH)), "the width");
    assert!(h.query_by_label("Set align type for stroke").is_some(), "the alignment");
    assert_eq!(h.state().ui.frame_tool.stroke, None, "No Color: no stroke");
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 1.0);
    assert_eq!(h.state().ui.frame_tool.stroke_style.align, photocraft_doc::StrokeAlign::Center);
}

#[test]
fn the_width_takes_0_to_288_with_decimals_and_clamps_past_them() {
    let mut h = bar(app());
    type_width(&mut h, "2.5");
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 2.5, "decimals kept");
    type_width(&mut h, "1000");
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 288.0);
    assert_eq!(crate::dialogs::alerts::alerts(h.state()).len(), 1, "the closest value is inserted with an alert");
    type_width(&mut h, "-3");
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 0.0);
    assert_eq!(h.state().ui.frame_tool.stroke, None, "the stroke stays off while the width changes");
}

#[test]
fn a_colour_turns_the_stroke_on_and_no_color_turns_it_off_keeping_width_and_alignment() {
    let style = photocraft_doc::ShapeStroke { width: 2.5, align: photocraft_doc::StrokeAlign::Inside, ..default_stroke_style() };
    let red = Paint::Solid(craft::theme::Srgba::new(1.0, 0.0, 0.0, 1.0));
    let on = stroke_after_swatch(&style, &red).expect("a change").expect("on");
    assert_eq!((on.width, on.align), (2.5, photocraft_doc::StrokeAlign::Inside));
    assert_eq!(on.paint, photocraft_doc::Fill::Solid(photocraft_doc::Color::rgba(1.0, 0.0, 0.0, 1.0)));
    assert_eq!(stroke_after_swatch(&on, &Paint::None), Some(None), "No Color: off");
}

#[test]
fn the_width_of_a_stroke_that_is_on_changes_the_tools_stroke() {
    let mut app = app();
    app.ui.frame_tool.stroke = Some(default_stroke_style());
    let mut h = bar(app);
    type_width(&mut h, "4");
    assert_eq!(h.state().ui.frame_tool.stroke.as_ref().map(|s| s.width), Some(4.0));
}

#[test]
fn the_next_frame_takes_the_options_bar_stroke() {
    let mut app = app();
    draw(&mut app, [20.0, 20.0], [120.0, 90.0]);
    assert_eq!(last_frame_stroke(&app), None, "off by default");
    let red = photocraft_doc::Fill::Solid(photocraft_doc::Color::rgba(1.0, 0.0, 0.0, 1.0));
    app.ui.frame_tool.stroke =
        Some(photocraft_doc::ShapeStroke { width: 2.5, align: photocraft_doc::StrokeAlign::Outside, paint: red.clone(), ..default_stroke_style() });
    draw(&mut app, [200.0, 150.0], [300.0, 230.0]);
    let s = last_frame_stroke(&app).expect("a stroke");
    assert_eq!((s.width, s.align, s.paint), (2.5, photocraft_doc::StrokeAlign::Outside, red));
}

/// CodeRabbit on #15155: the field clamps what it shows to 0–288 px, but only an edit changes the width. A
/// retained width past it (500 px) is not rewritten by drawing the bar.
#[test]
fn a_stored_width_past_the_range_is_kept_unless_the_field_is_edited() {
    let mut app = app();
    app.ui.frame_tool.stroke_style.width = 500.0;
    let mut h = bar(app);
    h.run_steps(3);
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 500.0, "drawing the bar leaves the retained width");
    // Typing a width is an edit, and clamps as before.
    type_width(&mut h, "400");
    assert_eq!(h.state().ui.frame_tool.stroke_style.width, 288.0);
}
