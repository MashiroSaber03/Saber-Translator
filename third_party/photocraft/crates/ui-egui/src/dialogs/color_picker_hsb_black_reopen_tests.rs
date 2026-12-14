//! #19690: a black picked as HSB keeps its hue and saturation when the Color Picker reopens.

use craft::color_ui::ui::{ColorPickerDialog, PickedColor};
use craft::theme::{ModelValues, Srgba};
use serde_json::json;

use super::*;

fn hsb_shown(app: &PhotocraftApp, id: DialogId) -> Option<[f32; 3]> {
    let model = testing::current(app, id).expect("the picker shows a colour").model?;
    (model.model == "hsb").then(|| [model.values[0], model.values[1], model.values[2]])
}

fn pick(app: &mut PhotocraftApp, id: DialogId, picked: PickedColor) {
    app.framework.dialogs.get_mut_by_id::<ColorPickerDialog>(id).expect("the picker is open").set_color(picked);
    crate::dialogs::testing::confirm(app, id).unwrap();
}

fn hsb(values: [f32; 3]) -> PickedColor {
    let model = ModelValues::new("hsb", &values);
    PickedColor::in_model(Srgba::from_rgb_array(photocraft_color::convert::hsb_to_rgb([values[0], values[1] / 100.0, values[2] / 100.0])), model)
}

#[test]
fn hsb_black_keeps_its_hue_across_ok_a_reopen_and_a_double_swap() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    let id = open(&mut app, "foreground");
    pick(&mut app, id, hsb([220.0, 100.0, 0.0]));
    let id = open(&mut app, "foreground");
    assert_eq!(hsb_shown(&app, id), Some([220.0, 100.0, 0.0]), "the reopened picker shows the typed hue and saturation");
    crate::dialogs::testing::cancel(&mut app, id).unwrap();

    app.run("tools.swapColors", json!({})).unwrap();
    app.run("tools.swapColors", json!({})).unwrap();
    let id = open(&mut app, "foreground");
    assert_eq!(hsb_shown(&app, id), Some([220.0, 100.0, 0.0]), "the kept HSB follows the colour through X X");
}

#[test]
fn black_typed_as_hex_over_an_hsb_colour_reopens_without_the_hue() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let id = open(&mut app, "background");
    pick(&mut app, id, hsb([220.0, 100.0, 50.0]));
    let id = open(&mut app, "background");
    pick(&mut app, id, PickedColor::rgb(Srgba::from_rgb_array([0.0, 0.0, 0.0])));
    let id = open(&mut app, "background");
    assert_ne!(hsb_shown(&app, id).map(|v| v[0]), Some(220.0), "a hex edit drops the HSB it replaced");
}

#[test]
fn automation_sets_a_background_hsb_the_picker_reopens_on() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("tools.setColors", json!({"background": "#000000", "backgroundHsb": [220, 100, 0]})).unwrap();
    let id = open(&mut app, "background");
    assert_eq!(hsb_shown(&app, id), Some([220.0, 100.0, 0.0]));
}

/// Opens the full app's picker for `target`, types `hex` into its hex field and presses Enter (OK), then reopens
/// it and returns the HSB it shows.
fn type_hex_and_reopen(h: &mut egui_kittest::Harness<'static, Box<PhotocraftApp>>, target: &str, hex: &str) -> Option<[f32; 3]> {
    use egui_kittest::kittest::Queryable;
    let id = open(h.state_mut(), target);
    h.run_steps(6);
    // A click in the hex field, select all, and the typed digits replace its text.
    h.get_by_label("Hex color").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.event(egui::Event::Text(hex.to_owned()));
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!(h.state().framework.dialogs.get_by_id::<ColorPickerDialog>(id).is_none(), "Enter confirms the picker");
    let id = open(h.state_mut(), target);
    h.run_steps(2);
    let shown = hsb_shown(h.state(), id);
    crate::dialogs::testing::cancel(h.state_mut(), id).unwrap();
    h.run_steps(2);
    shown
}

fn app_harness() -> egui_kittest::Harness<'static, Box<PhotocraftApp>> {
    let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default())
    });
    h.run_steps(8);
    h
}

/// Typed by keyboard: the same `000000` over an HSB black is not an edit and keeps the hue; `000000` over a non-black
/// HSB colour is a hex edit and drops it.
#[test]
fn retyping_the_shown_hex_keeps_the_hsb_and_a_new_hex_drops_it() {
    for target in ["foreground", "background"] {
        let mut h = app_harness();
        h.state_mut().run("tools.setColors", json!({target: "#000000", format!("{target}Hsb"): [220, 100, 0]})).unwrap();
        assert_eq!(type_hex_and_reopen(&mut h, target, "000000"), Some([220.0, 100.0, 0.0]), "{target}: retyping the same hex");

        let blue = photocraft_color::convert::hsb_to_rgb([220.0, 1.0, 0.5]);
        h.state_mut().run("tools.setColors", json!({target: blue, format!("{target}Hsb"): [220, 100, 50]})).unwrap();
        assert_ne!(type_hex_and_reopen(&mut h, target, "000000").map(|v| v[0]), Some(220.0), "{target}: #000000 over H 220 S 100 B 50");
    }
}
