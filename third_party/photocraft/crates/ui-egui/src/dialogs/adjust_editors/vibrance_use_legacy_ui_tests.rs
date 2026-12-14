//! #18837: the Vibrance Properties' Use Legacy checkbox, in the whole app. A new layer shows it off;
//! a click or Space flips the layer's method through `layer.setAdjustment` (one history state, the
//! slider values kept), and the checkbox exposes its state.

use super::*;

const CHECKBOX: &str = "Use Legacy";

fn use_legacy(h: &Harness<'_, Box<PhotocraftApp>>) -> bool {
    match layer(h).1 {
        Adjustment::Vibrance { use_legacy, .. } => use_legacy,
        other => panic!("not a Vibrance layer: {other:?}"),
    }
}

#[test]
fn use_legacy_checkbox_switches_the_layer_method() {
    let mut h = app_harness("vibrance", "rgb", 8);
    assert!(!use_legacy(&h), "a new layer uses the current method");
    assert_eq!(h.get_by_label(CHECKBOX).accesskit_node().toggled(), Some(Toggled::False));
    let steps = history_len(&h);
    h.get_by_label(CHECKBOX).click();
    h.run_steps(2);
    assert!(use_legacy(&h), "a click turns Use Legacy on");
    assert_eq!(h.get_by_label(CHECKBOX).accesskit_node().toggled(), Some(Toggled::True));
    assert_eq!(history_len(&h), steps + 1, "one history state");

    h.get_by_label(CHECKBOX).focus();
    h.run_steps(2);
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    assert!(!use_legacy(&h), "Space turns it off again");
}
