//! #18838: the Vibrance Properties' White balance button, in the whole app. It is a toggle a keyboard
//! reaches and flips, it shows its pressed state, and while it is on a click on the image sets
//! Temperature and Tint (one history state, Vibrance and Saturation kept) and it stays on for the
//! next click; as in the reference application, Esc leaves it on. The values themselves are
//! engine-core's `vibrance_white_balance_tests`.

use super::*;

const BUTTON: &str = "White balance";

fn toggled(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<Toggled> {
    h.get_by_label(BUTTON).accesskit_node().toggled()
}

fn pixel(h: &mut Harness<'_, Box<PhotocraftApp>>) -> Vec<f32> {
    serde_json::from_value(h.state_mut().run("document.pixel", json!({"x": 10, "y": 10})).unwrap()).unwrap()
}

fn chroma(px: &[f32]) -> f32 {
    let rgb = &px[..3];
    rgb.iter().copied().fold(f32::MIN, f32::max) - rgb.iter().copied().fold(f32::MAX, f32::min)
}

#[test]
fn white_balance_button_toggles_by_keyboard_and_a_click_neutralises_the_point() {
    let mut h = app_harness("vibrance", "rgb", 8);
    assert_eq!(toggled(&h), Some(Toggled::False), "the button exposes its off state");

    // Keyboard: focus moves to the button, Space and Enter flip it.
    h.get_by_label(BUTTON).focus();
    h.run_steps(2);
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    assert_eq!(toggled(&h), Some(Toggled::True), "Space turns it on");
    assert!(crate::layer_picker::white_balance_armed(h.state()).is_some(), "on arms the canvas eyedropper");
    h.key_press(egui::Key::Enter);
    h.run_steps(2);
    assert_eq!(toggled(&h), Some(Toggled::False), "Enter turns it off");
    assert!(crate::layer_picker::white_balance_armed(h.state()).is_none());

    h.get_by_label(BUTTON).click();
    h.run_steps(2);
    let (_, before) = layer(&h);
    let steps = history_len(&h);
    let grey_before = chroma(&pixel(&mut h));
    // The left half is #6a3020, a warm brown: the click cools it toward grey.
    let view = crate::canvas::testing::view(h.state()).expect("the canvas has a view");
    let at = view.to_screen(craft::behavior::kurbo::Point::new(10.0, 10.0));
    click(&mut h, at);
    let (_, after) = layer(&h);
    let (Adjustment::Vibrance { vibrance: v0, saturation: s0, .. }, Adjustment::Vibrance { vibrance, saturation, temperature, .. }) = (&before, &after) else {
        panic!("{before:?} {after:?}")
    };
    assert!(*temperature < 0.0, "a warm point cools: {after:?}");
    assert_eq!((vibrance, saturation), (v0, s0), "Vibrance and Saturation stay");
    assert!(chroma(&pixel(&mut h)) < grey_before, "the clicked point is greyer");
    assert_eq!(history_len(&h), steps + 1, "one history state");

    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert_eq!(toggled(&h), Some(Toggled::True), "still on after the click and after Esc");
    h.get_by_label(BUTTON).click();
    h.run_steps(2);
    assert!(crate::layer_picker::white_balance_armed(h.state()).is_none(), "the button again turns it off");
}

/// A copy of the document keeps its layer ids: the picker armed in one must not fire in the other.
#[test]
fn white_balance_picker_stays_with_its_document() {
    let mut h = app_harness("vibrance", "rgb", 8);
    h.get_by_label(BUTTON).click();
    h.run_steps(2);
    assert!(crate::layer_picker::white_balance_armed(h.state()).is_some());
    let copy = (*h.state().session.active().unwrap().doc).clone();
    let first = h.state().session.active_index().unwrap();
    h.state_mut().session.add_document(copy, None);
    h.run_steps(3);
    assert_ne!(h.state().session.active_index(), Some(first), "the copy is the active document");
    assert!(crate::layer_picker::white_balance_armed(h.state()).is_none(), "not armed in the copy");
    assert!(h.state().ui.layer_picker.is_none(), "switching documents drops it");
}
