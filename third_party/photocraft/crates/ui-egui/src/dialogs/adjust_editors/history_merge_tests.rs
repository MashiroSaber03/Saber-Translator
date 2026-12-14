use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::Adjustment;
use serde_json::json;

use super::{app_harness, click, drag, history_len, layer, sliders};
use crate::PhotocraftApp;

fn brightness_contrast(h: &Harness<'_, Box<PhotocraftApp>>) -> (f32, f32) {
    let (_, adjustment) = layer(h);
    match adjustment {
        Adjustment::BrightnessContrast { brightness, contrast, .. } => (brightness, contrast),
        other => panic!("expected Brightness/Contrast, got {other:?}"),
    }
}

fn type_value(h: &mut Harness<'_, Box<PhotocraftApp>>, field: &str, value: &str) {
    h.get_by_role_and_label(Role::SpinButton, field).click();
    h.run_steps(1);
    h.key_press_modifiers(Modifiers::COMMAND, Key::A);
    h.event(Event::Text(value.to_owned()));
    h.run_steps(1);
    h.key_press(Key::Tab);
    h.run_steps(4);
}

#[test]
fn properties_keys_typing_reset_and_drag_share_one_modify_step() {
    let mut h = app_harness("brightnessContrast", "rgb", 8);
    let defaults = brightness_contrast(&h);
    h.state_mut().run("layer.setAdjustment", json!({"brightness": 12, "contrast": 18})).unwrap();
    h.run_steps(4);
    let before = brightness_contrast(&h);
    let history = history_len(&h);

    h.get_by_role_and_label(Role::SpinButton, "Brightness").click();
    h.run_steps(1);
    h.key_press(Key::ArrowUp);
    h.run_steps(4);
    let after_arrow = brightness_contrast(&h).0;
    assert!(after_arrow > before.0, "the arrow key changed Brightness");
    h.key_press_modifiers(Modifiers::SHIFT, Key::ArrowUp);
    h.run_steps(4);
    assert!(brightness_contrast(&h).0 > after_arrow, "Shift+Up changed Brightness again");

    type_value(&mut h, "Contrast", "-24");
    assert!(brightness_contrast(&h).1 < defaults.1, "typing changed a different control");

    h.get_by_role_and_label(Role::Button, "Reset to defaults").scroll_to_me();
    h.run_steps(2);
    let reset = h.get_by_role_and_label(Role::Button, "Reset to defaults").rect();
    click(&mut h, reset.center());
    assert_eq!(brightness_contrast(&h), defaults, "Reset restored the document-mode defaults");

    let track = sliders(&h)[0];
    let offset = vec2(track.width() * 0.2, 0.0);
    drag(&mut h, track.center() + offset, track.center() - offset);
    assert!(brightness_contrast(&h).0 < defaults.0, "the drag committed a different value");

    let state = h.state().session.active().unwrap();
    assert_eq!(state.history.past_len(), history + 1);
    assert_eq!(state.history.undo_label(), Some("Modify Brightness/Contrast Layer"));
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(brightness_contrast(&h), before, "one Undo restored both pre-edit settings");
}

#[test]
fn a_history_action_between_properties_edits_starts_a_new_step() {
    let mut h = app_harness("brightnessContrast", "rgb", 8);
    let before = brightness_contrast(&h);
    let history = history_len(&h);
    type_value(&mut h, "Brightness", "20");
    let first = brightness_contrast(&h);
    assert_ne!(first, before);
    assert_eq!(history_len(&h), history + 1);

    // This records a History action while the same adjustment and its Properties stay selected.
    h.state_mut().run("select.rect", json!({"x": 1, "y": 1, "width": 6, "height": 5})).unwrap();
    h.run_steps(4);
    assert_eq!(history_len(&h), history + 2);
    type_value(&mut h, "Contrast", "35");
    assert_ne!(brightness_contrast(&h), first);
    assert_eq!(history_len(&h), history + 3);

    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(brightness_contrast(&h), first, "Undo stopped at the intervening History action");
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(brightness_contrast(&h), first, "Undoing the selection left the first edit intact");
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(brightness_contrast(&h), before);
}

/// The Levels panel's Auto button is an edit of its own: one Undo takes back only Auto, not the typed value before it.
#[test]
fn levels_auto_in_properties_keeps_its_own_history_step() {
    let mut h = app_harness("levels", "rgb", 8);
    let history = history_len(&h);
    let start = layer(&h).1;
    type_value(&mut h, "Output black", "20");
    let typed = layer(&h).1;
    assert_ne!(typed, start, "typing changed the Levels");
    assert_eq!(history_len(&h), history + 1);

    let auto = h.query_all_by_label("Auto").last().map(|n| n.rect().center()).expect("an Auto button");
    click(&mut h, auto);
    assert_ne!(layer(&h).1, typed, "Auto changed the Levels");
    assert_eq!(history_len(&h), history + 2, "Auto is a History step of its own");

    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(layer(&h).1, typed, "one Undo took back only Auto");
}

#[test]
fn returning_to_an_adjustment_layer_keeps_separate_history_steps() {
    let mut h = app_harness("brightnessContrast", "rgb", 8);
    let (active, _) = layer(&h);
    let background = h.state().session.active().unwrap().doc.layers[0].id;
    let history = history_len(&h);
    type_value(&mut h, "Brightness", "20");
    let first = brightness_contrast(&h);
    assert_eq!(history_len(&h), history + 1);

    h.state_mut().session.select_layer(background).unwrap();
    h.run_steps(4);
    h.state_mut().session.select_layer(active).unwrap();
    h.run_steps(4);
    assert_eq!(history_len(&h), history + 1, "switching layers did not record a History action");
    type_value(&mut h, "Contrast", "35");
    assert_ne!(brightness_contrast(&h), first);
    assert_eq!(history_len(&h), history + 2);
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(brightness_contrast(&h), first);
}
