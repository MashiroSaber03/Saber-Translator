//! #17621: the Adjustment Brush's contextual task bar through the real canvas and options bar: it
//! shows the Adjustment dropdown, "Apply to object" and the brush size in that order, and its
//! button and size are the options bar's own state.

use egui::Key;
use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::state::Tool;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const OPTIONS_BUTTON: &str = "Choose an object and have the adjustment applied to it";
const TASK_BAR_BUTTON: &str = "Apply to object";

/// A 400 x 300 document with `tool`, the options bar above the canvas.
fn harness(tool: Tool) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.panels.context_task_bar = true;
    app.ui.tool = tool;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(1200.0, 700.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            egui::CentralPanel::default().show(ui, |ui| {
                ui.horizontal(|ui| {
                    let tool = app.ui.tool;
                    super::options_bar(ui, app, tool);
                });
                crate::canvas::testing::document_area(app, ui);
            });
        },
        app,
    );
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 150.0];
    v.clear_pending();
    h.run_steps(4);
    h
}

fn inspect_task_bar(h: &mut AppHarness) -> serde_json::Value {
    let ctx = h.ctx.clone();
    let (request, _reply) = crate::control::ControlRequest::new("ui.inspect", json!({}));
    let crate::control::Reply::Done(reply) = crate::control::handle(h.state_mut(), &ctx, &request) else { panic!("ui.inspect replies at once") };
    reply["result"]["taskBar"].clone()
}

fn pressed(h: &AppHarness, label: &str) -> bool {
    h.get_by_label(label).accesskit_node().toggled() == Some(Toggled::True)
}

/// The left edge of the task bar's widget named `label` (the options bar has no widget of that name).
fn left(h: &AppHarness, label: &str) -> f32 {
    h.query_all_by_label(label).next().unwrap_or_else(|| panic!("no {label}")).rect().min.x
}

#[test]
fn bar_shows_under_the_canvas_with_dropdown_button_and_size_in_order() {
    let mut h = harness(Tool::AdjustmentBrush);
    let bar = inspect_task_bar(&mut h);
    assert_eq!(bar["visible"], json!(true), "the Adjustment Brush with a document shows the task bar: {bar}");
    let rect: Vec<f32> = bar["rect"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let view = crate::canvas::testing::view(h.state()).unwrap();
    let bottom = view.to_screen(craft::behavior::kurbo::Point::new(200.0, 300.0));
    assert!(rect[1] > bottom.y, "below the canvas: bar top {} vs canvas bottom {}", rect[1], bottom.y);
    assert!(rect[0] < bottom.x && rect[2] > bottom.x, "centred under the canvas: {rect:?} around {}", bottom.x);
    let order = ["Adjustment", TASK_BAR_BUTTON, "Size:", "More options"];
    let xs: Vec<f32> = order.iter().map(|label| left(&h, label)).collect();
    assert!(xs.windows(2).all(|w| w[0] < w[1]), "left to right {order:?}: {xs:?}");
    assert!(xs.iter().all(|x| *x >= rect[0] && *x <= rect[2]), "all inside the bar {rect:?}: {xs:?}");
}

#[test]
fn other_tools_and_the_window_toggle_show_no_adjustment_brush_bar() {
    let h = harness(Tool::Brush);
    assert!(h.query_by_label(TASK_BAR_BUTTON).is_none(), "the Brush tool has no Apply to object");
    assert!(!super::task_bar_eligible(h.state()));

    let mut h = harness(Tool::AdjustmentBrush);
    h.state_mut().ui.panels.context_task_bar = false;
    h.run_steps(3);
    assert!(h.query_by_label(TASK_BAR_BUTTON).is_none(), "Window › Contextual Task Bar off: no bar");
    assert_eq!(inspect_task_bar(&mut h)["visible"], json!(false));

    // A Free Transform box has its own bar: the brush bar stays away while it is open.
    let mut h = harness(Tool::AdjustmentBrush);
    h.state_mut().run("shape.create", json!({"kind": "rect", "rect": [100, 100, 120, 80], "fill": "#ff0000"})).unwrap();
    h.state_mut().sync_views();
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "edit.freeTransform", json!({})).unwrap();
    h.run_steps(4);
    assert!(crate::transform_task_bar::eligible(h.state()), "the transform box shows its bar");
    assert!(!crate::shape_task_bar::eligible(h.state()), "the shape layer's bar gives way to it");
    assert!(!super::task_bar_eligible(h.state()) && h.query_by_label(TASK_BAR_BUTTON).is_none(), "and so does the brush bar");
}

#[test]
fn a_selected_frame_keeps_its_own_bar_and_the_brush_bar_stays_away() {
    let mut h = harness(Tool::AdjustmentBrush);
    assert!(h.query_by_label(TASK_BAR_BUTTON).is_some(), "without a frame the brush bar shows");
    let frame = h.state_mut().run("layer.new.frame", json!({"x": 50, "y": 50, "width": 100, "height": 100})).unwrap();
    h.state_mut().run("layer.select", json!({"layer": frame["layer"].as_u64().unwrap()})).unwrap();
    h.state_mut().sync_views();
    h.run_steps(4);
    assert!(crate::frame_tool::task_bar::wanted(h.state()).is_some(), "the frame's bar is wanted");
    assert!(!super::task_bar_eligible(h.state()), "so the brush bar is not");
    assert!(h.query_by_label(TASK_BAR_BUTTON).is_none(), "only one bar draws");
    assert!(h.query_by_label("Import Image…").is_some(), "the frame's bar draws");
}

#[test]
fn apply_to_object_and_choose_an_object_are_one_state() {
    let mut h = harness(Tool::AdjustmentBrush);
    assert!(!pressed(&h, TASK_BAR_BUTTON) && !pressed(&h, OPTIONS_BUTTON), "both start released");

    h.get_by_label(TASK_BAR_BUTTON).click();
    h.run_steps(3);
    assert!(h.state().ui.tool_options.adjustment_brush_choose_object, "the task bar button switches Choose an object on");
    assert!(pressed(&h, TASK_BAR_BUTTON) && pressed(&h, OPTIONS_BUTTON), "both show pressed");

    h.get_by_label(OPTIONS_BUTTON).click();
    h.run_steps(3);
    assert!(!h.state().ui.tool_options.adjustment_brush_choose_object, "the options bar button switches it off");
    assert!(!pressed(&h, TASK_BAR_BUTTON) && !pressed(&h, OPTIONS_BUTTON), "both show released");
}

#[test]
fn size_field_sets_the_brush_size_the_options_bar_uses() {
    let mut h = harness(Tool::AdjustmentBrush);
    let before = h.state().session.tools.brush.size;
    let wanted = if before > 120.0 { 60.0 } else { before.round() + 37.0 };
    let field = h.get_all_by_label("Size:").find(|n| n.accesskit_node().role() != Role::Button).expect("a size field");
    field.click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, Key::A);
    let field = h.get_all_by_label("Size:").find(|n| n.accesskit_node().role() != Role::Button).expect("a size field");
    field.type_text(&format!("{wanted}"));
    h.key_press(Key::Enter);
    h.run_steps(4);
    assert!((h.state().session.tools.brush.size - wanted).abs() < 0.5, "the brush size changed to {wanted}: {}", h.state().session.tools.brush.size);
}

#[test]
fn dropdown_sets_the_kind_the_options_bar_shows() {
    let mut h = harness(Tool::AdjustmentBrush);
    let entries = photocraft_engine::adjustment_brush_cmds::ENTRIES;
    let current = super::kind(h.state());
    let other = entries.iter().find(|e| e.kind != current && e.kind != entries[0].kind).unwrap();
    h.get_by_label("Adjustment").click();
    h.run_steps(3);
    h.get_by_label(tl!(other.label)).click();
    h.run_steps(3);
    assert_eq!(h.state().ui.tool_options.adjustment_brush_kind, other.kind, "the task bar's pick is the tool's kind");
    assert_eq!(super::kind(h.state()), other.kind, "and the next stroke paints that kind");
}
