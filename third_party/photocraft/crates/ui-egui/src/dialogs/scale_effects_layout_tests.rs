//! #14996: Scale Layer Effects is titled as in Photoshop and its one row is a whole-percent field whose arrow opens a
//! linear slider, instead of the schema dialog's always-shown logarithmic slider for 1..1000.

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::{PhotocraftApp, Services};

const SCALE_EFFECTS: &str = "layer.layerStyle.scaleEffects";

/// The app with a document open and `command`'s dialog shown through `dialogs::run`.
fn dialog(command: &str) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    super::filter_dialog::open(&mut app, command).unwrap();
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(900.0, 700.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run();
    h
}

fn sliders(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.query_all_by_role(Role::Slider).count()
}

fn scale(h: &Harness<'_, Box<PhotocraftApp>>) -> f64 {
    h.get_by_role_and_label(Role::SpinButton, "Scale").accesskit_node().numeric_value().expect("the Scale field has a number")
}

#[test]
fn the_dialog_is_titled_scale_layer_effects() {
    let h = dialog(SCALE_EFFECTS);
    assert!(h.query_by_role_and_label(Role::Dialog, "Scale Layer Effects").is_some());
    assert!(h.query_by_role_and_label(Role::Dialog, "Scale Effects").is_none());
}

#[test]
fn the_scale_row_is_a_field_with_a_popup_slider_and_no_drawn_slider() {
    let h = dialog(SCALE_EFFECTS);
    assert_eq!(scale(&h), 100.0);
    assert_eq!(sliders(&h), 0, "no slider is drawn under the field");
    assert!(h.query_by_role_and_label(Role::Button, "Slider").is_some(), "the field has the popup-slider arrow");
}

#[test]
fn the_popup_slider_runs_linearly_over_1_to_1000_and_sets_the_field() {
    let mut h = dialog(SCALE_EFFECTS);
    h.get_by_role_and_label(Role::Button, "Slider").click();
    h.run();
    let track = h.get_by_role(Role::Slider).rect();
    let middle = track.center();
    h.hover_at(middle);
    h.drag_at(middle);
    h.run();
    h.drop_at(middle);
    h.run();
    let value = scale(&h);
    assert!((450.0..=550.0).contains(&value), "the middle of a linear 1..1000 slider is about 500, got {value}");
    assert_eq!(value.fract(), 0.0, "whole percents");
}

#[test]
fn scale_reopens_at_100_and_keeps_the_last_preview_choice() {
    use egui::accesskit::Toggled;

    let mut h = dialog(SCALE_EFFECTS);
    h.state_mut().run("layer.layerStyle.dropShadow", json!({"distance": 6, "size": 8})).unwrap();
    let preview = |h: &Harness<'_, Box<PhotocraftApp>>| h.get_by_role_and_label(Role::CheckBox, "Preview").accesskit_node().toggled();
    assert_eq!(preview(&h), Some(Toggled::True));
    h.get_by_role_and_label(Role::CheckBox, "Preview").click();
    h.run();
    assert_eq!(preview(&h), Some(Toggled::False));

    h.get_by_role_and_label(Role::Button, "Slider").click();
    h.run();
    let middle = h.get_by_role(Role::Slider).rect().center();
    h.hover_at(middle);
    h.drag_at(middle);
    h.run();
    h.drop_at(middle);
    h.run();
    assert_ne!(scale(&h), 100.0);
    h.get_by_label("OK").click();
    h.run_steps(3);
    assert!(h.query_by_role_and_label(Role::Dialog, "Scale Layer Effects").is_none());

    let id = super::filter_dialog::open(h.state_mut(), SCALE_EFFECTS).unwrap();
    h.run_steps(3);
    assert_eq!(scale(&h), 100.0);
    assert_eq!(preview(&h), Some(Toggled::False), "OK keeps Preview off");

    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "preview", json!(true)).unwrap();
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    assert!(h.query_by_role_and_label(Role::Dialog, "Scale Layer Effects").is_none());
    let id = super::filter_dialog::open(h.state_mut(), SCALE_EFFECTS).unwrap();
    h.run_steps(3);
    assert_eq!(scale(&h), 100.0);
    assert_eq!(preview(&h), Some(Toggled::True), "Escape keeps the programmatic Preview change");

    h.state_mut().framework.dialogs.set_json_field(&ctx, id, "preview", json!(false)).unwrap();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    super::filter_dialog::open(h.state_mut(), SCALE_EFFECTS).unwrap();
    h.run_steps(3);
    assert_eq!(scale(&h), 100.0);
    assert_eq!(preview(&h), Some(Toggled::False), "cancelling without a frame keeps the final Preview");
}

#[test]
fn other_wide_range_rows_keep_their_drawn_slider() {
    let h = dialog("filter.blur.gaussianBlur");
    assert_eq!(sliders(&h), 1, "Gaussian Blur's 0.1..1000 radius keeps today's slider");
}
