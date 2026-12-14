//! #21597: the Layer Style dialog's Color Picker samples the image as the app's other pickers do. A click on the
//! document answers the picker; OK writes the sampled colour to the effect, Cancel keeps the effect's colour, and the
//! canvas eyedropper is released when the picker goes.
use craft::color_ui::ui::ColorPickerDialog;
use craft::imaging::layer_style::{EffectId, EffectKind, StyleValue};
use craft::ui::dialog::DialogId;
use egui::Modifiers;
use serde_json::json;

use super::tests::{cancel, draft, first_of, ok};
use super::{color_picker, open};
use crate::PhotocraftApp;
use crate::canvas::testing::{clear_of_dialogs, click, frame, window};
use crate::color_picker_ui::rgb_hex;
use crate::dialogs::canvas_input::{self, DialogPick};

const IMAGE: [f64; 2] = [32.0, 32.0];
const BACKGROUND: &str = "#406080";

/// A Color Overlay on an empty layer over a `BACKGROUND` image, with its colour's picker open over the dialog.
fn picker_open() -> (Box<PhotocraftApp>, DialogId, EffectId, DialogId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64, "background": BACKGROUND})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.sync_views();
    window(&mut app, egui::vec2(1200.0, 800.0));
    let parent = open(&mut app, Some(EffectKind::ColorOverlay.key())).unwrap();
    let fx = first_of(&app, parent, EffectKind::ColorOverlay);
    let picker = color_picker::open(&mut app, parent.value(), &fx.key(), "color", None).unwrap();
    frame(&mut app);
    (app, parent, fx, picker)
}

fn overlay_color(app: &PhotocraftApp, parent: DialogId, fx: EffectId) -> String {
    match draft(app, parent).style.effect(fx).and_then(|e| e.params.get("color").cloned()) {
        Some(StyleValue::Color(c)) => rgb_hex(c),
        other => panic!("the overlay has a colour, not {other:?}"),
    }
}

fn picker_color(app: &PhotocraftApp, picker: DialogId) -> String {
    rgb_hex(app.framework.dialogs.get_by_id::<ColorPickerDialog>(picker).and_then(ColorPickerDialog::current).expect("the picker is open").color)
}

/// Opens the picker and clicks the image; returns the overlay's colour from before the click.
fn sample() -> (Box<PhotocraftApp>, DialogId, EffectId, DialogId, String) {
    let (mut app, parent, fx, picker) = picker_open();
    let before = overlay_color(&app, parent, fx);
    assert_ne!(before, BACKGROUND, "the overlay starts in another colour than the image");
    assert_eq!(canvas_input::armed(&app), Some(DialogPick::Color), "the picker arms the canvas eyedropper");
    clear_of_dialogs(&mut app, IMAGE);
    click(&mut app, IMAGE, Modifiers::NONE);
    assert_eq!(picker_color(&app, picker), BACKGROUND, "a click on the image samples it into the picker");
    assert_eq!(overlay_color(&app, parent, fx), before, "the draft waits for the picker's OK");
    (app, parent, fx, picker, before)
}

#[test]
fn a_click_on_the_image_samples_and_ok_writes_it_to_the_effect() {
    let (mut app, parent, fx, picker, _) = sample();
    ok(&mut app, picker);
    frame(&mut app);
    assert_eq!(overlay_color(&app, parent, fx), BACKGROUND);
    assert!(app.dialog_dropper.is_none(), "the closed picker releases the canvas eyedropper");
}

#[test]
fn cancel_after_a_sample_keeps_the_effect_colour() {
    let (mut app, parent, fx, picker, before) = sample();
    cancel(&mut app, picker);
    frame(&mut app);
    assert_eq!(overlay_color(&app, parent, fx), before);
    assert!(app.dialog_dropper.is_none(), "the closed picker releases the canvas eyedropper");
}

#[test]
fn closing_the_layer_style_dialog_releases_its_picker_eyedropper() {
    let (mut app, parent, _, picker) = picker_open();
    assert!(app.dialog_dropper.is_some());
    cancel(&mut app, parent);
    frame(&mut app);
    assert!(app.framework.dialogs.get_by_id::<ColorPickerDialog>(picker).is_none(), "the picker goes with its dialog");
    assert!(app.dialog_dropper.is_none(), "the dropper goes with the dialog");
}
