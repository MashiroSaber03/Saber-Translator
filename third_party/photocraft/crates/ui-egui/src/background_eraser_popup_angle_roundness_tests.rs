//! The compact Background Eraser picker edits the same tip as its widget and options bar.

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::state::Tool;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn opened(tool: Tool, from_options: bool) -> AppHarness {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, crate::tools::tool_reset::RESET, json!({})).unwrap();
    app.sync_views();

    let mut h = Harness::builder().with_size(vec2(1200.0, 900.0)).with_step_dt(1.0 / 60.0).with_context(app.ctx().clone()).build_app(
        move |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            egui::CentralPanel::default().show(ui, |ui| {
                ui.horizontal(|ui| {
                    crate::brush_picker::show_field(ui, app, true);
                    crate::tools::eraser_ui::options_bar(ui, app, tool);
                });
                crate::canvas::testing::document_area(app, ui);
            });
            crate::dialogs::run(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    if from_options {
        h.get_all_by_role(Role::ComboBox).next().expect("the brush picker field").click();
    } else {
        let center = h.state().last_canvas_rect.center();
        crate::brush_picker::open(h.state_mut(), [center.x, center.y]);
    }
    h.run_steps(4);
    h
}

fn type_popup_value(h: &mut AppHarness, label: &str, value: &str) {
    h.get_all_by_role_and_label(Role::SpinButton, label)
        .max_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
        .unwrap_or_else(|| panic!("missing {label} field"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    h.event(Event::Text(value.into()));
    h.run_steps(1);
    h.key_press(Key::Tab);
    h.run_steps(3);
}

#[test]
fn background_eraser_numeric_tip_fields_share_both_popups_tip_and_options_bar() {
    for from_options in [true, false] {
        let mut h = opened(Tool::BackgroundEraser, from_options);
        let tip = h.get_by_role_and_label(Role::Slider, "Tip angle and roundness");
        let mut angles: Vec<_> = h.get_all_by_role_and_label(Role::SpinButton, "Angle").collect();
        angles.sort_by(|a, b| a.rect().top().total_cmp(&b.rect().top()));
        let [bar, popup] = angles.as_slice() else { panic!("expected the options bar and popup Angle fields") };
        let roundness = h.get_by_role_and_label(Role::SpinButton, "Roundness");
        let size_control = h.get_by_role_and_label(Role::ComboBox, "Size:");
        assert!(bar.rect().top() < tip.rect().top());
        assert!(tip.rect().top() < popup.rect().top());
        assert!(popup.rect().top() < roundness.rect().top());
        assert!(roundness.rect().top() < size_control.rect().top());
        assert_eq!(popup.accesskit_node().numeric_value(), Some(0.0));
        assert_eq!(roundness.accesskit_node().numeric_value(), Some(100.0));

        type_popup_value(&mut h, "Angle", "-30");
        type_popup_value(&mut h, "Roundness", "40");
        let brush = &h.state().session.tools.brush;
        assert_eq!(brush.angle, -30.0);
        assert!((brush.roundness - 0.4).abs() < 1e-4);
        assert!(h.get_all_by_role_and_label(Role::SpinButton, "Angle").all(|angle| angle.accesskit_node().numeric_value() == Some(-30.0)));
        let tip = h.get_by_role_and_label(Role::Slider, "Tip angle and roundness");
        assert_eq!(tip.accesskit_node().numeric_value(), Some(-30.0));
        assert!(tip.accesskit_node().value().is_some_and(|value| value.contains("40")));

        type_popup_value(&mut h, "Angle", "-200");
        type_popup_value(&mut h, "Roundness", "105");
        assert_eq!(h.state().session.tools.brush.angle, -180.0);
        assert_eq!(h.state().session.tools.brush.roundness, 1.0);
    }
}
