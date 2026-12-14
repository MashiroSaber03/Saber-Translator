//! #17743: the Paint Bucket has no Flow, so Shift plus a number key sets its Opacity as the plain
//! number keys do: Shift+3 is 30 %, Shift+0 100 %, and two fast Shift digits a two-digit value.
//! Plain digits and the tools with a Flow keep their behaviour.

use craft::ui::canvas::OpacityDigit as D;
use craft::ui::runtime::commands::CommandRef;
use serde_json::json;

use super::fired;
use crate::PhotocraftApp;
use crate::blend_keys::test_fired;
use crate::state::Tool;

fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.ui.tool = tool;
    app.ui.tool_options.fill_opacity = 50.0;
    app
}

/// Fires `digit` at `now` seconds; whether the tool took it.
fn fire(app: &mut PhotocraftApp, digit: D, now: f64) -> bool {
    let mut f = test_fired(CommandRef::from(digit));
    f.time = now;
    fired(app, &f)
}

#[test]
fn shift_digits_set_the_bucket_opacity() {
    let rows = [(D::SecondOne, 10.0), (D::SecondThree, 30.0), (D::SecondFive, 50.0), (D::SecondNine, 90.0), (D::SecondZero, 100.0)];
    for (digit, want) in rows {
        let mut a = app(Tool::PaintBucket);
        a.ui.tool_options.fill_opacity = 42.0;
        assert!(fire(&mut a, digit, 0.0), "{digit:?} is taken");
        assert_eq!(a.ui.tool_options.fill_opacity, want, "{digit:?}");
    }
}

#[test]
fn two_fast_shift_digits_set_a_two_digit_bucket_opacity() {
    let mut a = app(Tool::PaintBucket);
    fire(&mut a, D::SecondTwo, 0.0);
    fire(&mut a, D::SecondFive, 0.1);
    assert_eq!(a.ui.tool_options.fill_opacity, 25.0);
    // Slow ones are two single values.
    fire(&mut a, D::SecondTwo, 5.0);
    fire(&mut a, D::SecondFive, 10.0);
    assert_eq!(a.ui.tool_options.fill_opacity, 50.0);
}

#[test]
fn plain_bucket_digits_and_tools_with_a_flow_keep_their_behaviour() {
    let mut a = app(Tool::PaintBucket);
    fire(&mut a, D::OpacityThree, 0.0);
    assert_eq!(a.ui.tool_options.fill_opacity, 30.0, "plain 3");
    fire(&mut a, D::OpacityFour, 5.0);
    fire(&mut a, D::OpacityFive, 5.1);
    assert_eq!(a.ui.tool_options.fill_opacity, 45.0, "plain 4 then 5");

    // The Brush's Shift digits still set its Flow, not its Opacity or the bucket's.
    let mut b = app(Tool::Brush);
    b.run("tools.setBrush", json!({"brush": {"opacity": 1.0, "flow": 1.0}})).unwrap();
    fire(&mut b, D::SecondThree, 0.0);
    let brush = &b.session.tools.brush;
    assert_eq!((brush.opacity, brush.flow, b.ui.tool_options.fill_opacity), (1.0, 0.3, 50.0));

    // The Gradient's Shift digits were not measured and still change nothing.
    let mut g = app(Tool::Gradient);
    fire(&mut g, D::SecondThree, 0.0);
    assert_eq!(g.ui.tool_options.fill_opacity, 50.0);
}

/// Through the whole app: Shift+3 on the canvas (no widget focused) sets the bucket's Opacity.
#[test]
fn shift_number_key_works_in_the_app() {
    use egui::{Event, Key, Modifiers};
    use egui_kittest::Harness;
    let mut h = Harness::builder().with_size(egui::vec2(1200.0, 800.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut a = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        a.run("file.new", json!({"width": 32, "height": 32})).unwrap();
        a.ui.tool = Tool::PaintBucket;
        a.ui.tool_options.fill_opacity = 50.0;
        a
    });
    h.run_steps(4);
    for pressed in [true, false] {
        h.event(Event::Key { key: Key::Num3, physical_key: Some(Key::Num3), pressed, repeat: false, modifiers: Modifiers::SHIFT });
    }
    h.run_steps(2);
    assert_eq!(h.state().ui.tool_options.fill_opacity, 30.0);
}
