//! #17415: the top Measurement Scale form keeps keyboard focus while a real Ruler drag edits its pixel length.
use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog};
use egui::accesskit::Role;
use egui::{Key, Modifiers, PointerButton, Pos2, Rect};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use serde_json::json;

use super::{CanvasHost, scale_ruler_on};
use crate::PhotocraftApp;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;
const COMMAND: &str = "image.analysis.setMeasurementScale";
const NOTE: &str = "The Ruler tool has been activated while this dialog is open. You may use it to measure the pixel length for use in your scale.";

fn fixture(tool: Tool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 640, "height": 560})).unwrap();
    app.run(COMMAND, json!({"preset": "custom", "pixelLength": 42, "logicalLength": 3.5, "units": "cm"})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.tool = tool;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(1600.0, 1000.0)).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    let view = &mut h.state_mut().ui.views[0];
    view.zoom = 1.0;
    view.center = [320.0, 280.0];
    view.clear_pending();
    h.run_steps(2);
    h
}

fn open(h: &mut H) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    h.run_steps(4);
}

fn fields(h: &H) -> &DialogFields {
    h.state().framework.dialogs.get_by_id::<HostedParamDialog>(craft::ui::dialog::dialog_id(COMMAND)).expect("Measurement Scale is open").fields()
}

fn length_has_focus(h: &H) -> bool {
    h.query_all_by_role(Role::SpinButton).any(|n| n.is_focused() && n.accesskit_node().label().is_some_and(|s| s.trim_end_matches(':') == "Pixel Length"))
}

/// Finds the same 200 px drag in an exposed part of the bound image, away from the centred form.
fn points(h: &H) -> [Pos2; 2] {
    let form = h
        .query_all_by_role(Role::Window)
        .chain(h.query_all_by_role(Role::Dialog))
        .find(|n| n.accesskit_node().label().as_deref() == Some("Measurement Scale"))
        .expect("the form's window")
        .rect();
    let canvas = crate::canvas::document_display::active_view(h.state()).expect("document canvas").rect;
    [30.0, 95.0, 465.0, 530.0]
        .into_iter()
        .map(|y| [100.0, 300.0].map(|x| crate::canvas::testing::to_screen(h.state(), [x, y])))
        .find(|[a, b]| canvas.contains(*a) && canvas.contains(*b) && !form.intersects(Rect::from_two_pos(*a, *b).expand(3.0)))
        .expect("an exposed 200 px span of the image")
}

fn button(h: &mut H, pos: Pos2, pressed: bool) {
    h.event(egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn drag(h: &mut H, [start, end]: [Pos2; 2]) {
    h.event(egui::Event::PointerMoved(start));
    h.run_steps(2);
    button(h, start, true);
    h.event(egui::Event::PointerMoved(end));
    h.run_steps(3);
}

#[test]
fn an_exposed_drag_updates_only_pixel_length_and_ok_restores_the_tool() {
    let mut h = fixture(Tool::Move);
    h.state_mut().run("image.analysis.rulerTool", json!({"start": [20, 30], "end": [60, 30]})).unwrap();
    let original = h.state().session.active().unwrap().doc.measurement.ruler;
    open(&mut h);
    assert_eq!(h.state().ui.tool, Tool::Ruler);
    assert!(length_has_focus(&h));
    assert!(h.query_all_by_role(Role::Label).any(|n| n.accesskit_node().value().or_else(|| n.accesskit_node().label()).as_deref() == Some(NOTE)));
    let primary = CanvasHost::primary(h.state(), 0);
    assert!(scale_ruler_on(h.state(), primary));
    assert!(!scale_ruler_on(h.state(), CanvasHost { idx: 0, window: Some(99) }));
    // Let the canvas settle past the lifetime of any registration made when the form opened.
    h.run_steps(4);
    let span = points(&h);
    drag(&mut h, span);
    assert!(crate::canvas::tools::in_gesture(h.state()), "the visible canvas claims the modal ruler drag");
    let f = fields(&h);
    assert_eq!((f.number("pixelLength"), f.number("logicalLength"), f.text("units")), (Some(200.0), Some(3.5), Some("cm")));
    assert!(length_has_focus(&h), "the admitted canvas press leaves keyboard focus in the form");
    assert!(h.query_all_by_role(Role::Label).any(|n| {
        n.accesskit_node().value().or_else(|| n.accesskit_node().label()).is_some_and(|t| t.starts_with("200 pixel(s) = ") && t.ends_with(" cm"))
    }));
    button(&mut h, span[1], false);
    assert!(h.state().canvas_tools.analysis.scale.line.is_some(), "the temporary line stays while the form is open");
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    assert!(!h.state().dialog_open());
    assert_eq!(h.state().ui.tool, Tool::Move);
    assert!(h.state().canvas_tools.analysis.scale.line.is_none());
    let measurement = &h.state().session.active().unwrap().doc.measurement;
    assert_eq!(measurement.ruler, original);
    assert_eq!((measurement.scale.pixel_length, measurement.scale.logical_length, measurement.scale.units.as_str()), (200.0, 3.5, "cm"));
}

#[test]
fn a_nested_prompt_blocks_measurement_and_escape_discards_the_scale_draft() {
    let mut h = fixture(Tool::Brush);
    open(&mut h);
    let span = points(&h);
    let alert = crate::dialogs::alerts::alert(h.state_mut(), "Test prompt over Measurement Scale");
    h.run_steps(4);
    drag(&mut h, span);
    assert!(!crate::canvas::tools::in_gesture(h.state()), "the nested prompt owns the pointer");
    button(&mut h, span[1], false);
    assert_eq!(fields(&h).number("pixelLength"), Some(42.0));
    let ctx = h.ctx.clone();
    assert!(h.state_mut().framework.dialogs.cancel_by_id(&ctx, alert));
    h.run_steps(4);
    drag(&mut h, span);
    assert_eq!(fields(&h).number("pixelLength"), Some(200.0));
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert_eq!(fields(&h).number("pixelLength"), Some(42.0), "Escape cancels the held canvas drag before dismissing the form");
    button(&mut h, span[1], false);

    let span = points(&h);
    drag(&mut h, span);
    button(&mut h, span[1], false);
    assert_eq!(fields(&h).number("pixelLength"), Some(200.0));
    h.key_press(Key::Escape);
    h.run_steps(4);
    assert!(!h.state().dialog_open());
    assert_eq!(h.state().ui.tool, Tool::Brush);
    assert!(h.state().canvas_tools.analysis.scale.line.is_none());
    let measurement = &h.state().session.active().unwrap().doc.measurement;
    assert!(measurement.ruler.is_none());
    assert_eq!(measurement.scale.pixel_length, 42.0);
}
