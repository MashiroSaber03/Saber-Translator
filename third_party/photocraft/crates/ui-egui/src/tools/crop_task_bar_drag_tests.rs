//! The Crop task bar stays with the frame while a default-mode drag slides the image under it (#20809).

use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::state::Tool;
use craft::behavior::geometry::CropBox;
use craft::behavior::kurbo::Rect as DocRect;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn harness() -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.tool = Tool::Crop;
    app.ui.tool_options.crop.shield.classic_mode = false;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(egui::vec2(1000.0, 700.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 150.0];
    v.clear_pending();
    h.run_steps(2);
    h.state_mut().canvas_tools.crop.tool.crop_to(CropBox::new(DocRect::new(60.0, 60.0, 340.0, 240.0), 0.0));
    h.run_steps(6);
    h
}

fn shown(h: &AppHarness) -> egui::Rect {
    let [x0, y0, x1, y1] = h.state().ui.task_bar_shown.expect("the Crop task bar shows");
    egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1))
}

/// In every pass of the drag the bar shows where it showed before the press: the view the drag moves reaches the
/// canvas a pass later, and the bar hangs from the frame as that pass shows it, not one drag step off.
#[test]
fn the_task_bar_stays_put_while_a_drag_slides_the_image_under_the_frame() {
    let mut h = harness();
    let before = shown(&h);
    let frame = h.state().canvas_tools.crop.tool.frame();
    // Inside the frame, above the bar that hangs under it.
    let from = egui::pos2(before.center().x, before.min.y - 60.0);
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
    h.event(egui::Event::PointerMoved(from));
    h.run_steps(1);
    h.event(button(from, true));
    h.run_steps(1);
    for step in 1..=4u8 {
        h.event(egui::Event::PointerMoved(from + egui::vec2(20.0, 8.0) * f32::from(step)));
        h.run_steps(1);
        let now = shown(&h);
        let off = (now.min - before.min).length().max((now.max - before.max).length());
        assert!(off < 0.5, "step {step}: the bar moved {off} on screen: {now:?} against {before:?}");
    }
    assert_ne!(h.state().canvas_tools.crop.tool.frame(), frame, "the drag moved the frame over the image");
    h.event(button(from + egui::vec2(80.0, 32.0), false));
    h.run_steps(3);
}
