//! #18141: arrow-key nudges a few seconds apart are still one "Nudge" state with the default
//! preferences, and a click on the canvas between two nudges starts a new one.

use egui_kittest::Harness;
use photocraft_geom::Rect;

use crate::PhotocraftApp;
use crate::nudge_bundle_tests::harness;

fn bounds(h: &Harness<'_, Box<PhotocraftApp>>) -> Rect {
    let st = h.state().session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().content_bounds()
}

fn nudges(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.entries().iter().filter(|e| *e == "Nudge").count()
}

fn nudge(h: &mut Harness<'_, Box<PhotocraftApp>>) {
    h.key_press(egui::Key::ArrowRight);
    h.run_steps(1);
}

/// The test clock runs a quarter of a second per frame.
fn wait_seconds(h: &mut Harness<'_, Box<PhotocraftApp>>, seconds: usize) {
    h.run_steps(seconds * 4);
}

#[test]
fn nudges_four_seconds_apart_are_one_state_by_default() {
    let mut h = harness();
    let start = bounds(&h);
    for _ in 0..3 {
        nudge(&mut h);
        wait_seconds(&mut h, 4);
    }
    nudge(&mut h);
    assert_eq!(bounds(&h).x0, start.x0 + 4);
    assert_eq!(nudges(&h), 1, "four nudges with four seconds between them are one state");
    h.state_mut().session.undo();
    assert_eq!(bounds(&h), start, "one Undo takes the whole run back");
}

#[test]
fn a_canvas_click_between_nudges_starts_a_new_state() {
    let mut h = harness();
    // Auto-Select off: the click picks no layer, so it changes nothing in the document.
    h.state_mut().ui.tool_options.move_auto_select = false;
    let start = bounds(&h);
    nudge(&mut h);
    nudge(&mut h);
    let seen = crate::nudge_bundle::Seen::of(h.state().session.active().unwrap());
    let steps = h.state().session.active().unwrap().history.past_len();
    let p = crate::canvas::testing::to_screen(h.state(), [52.0, 50.0]);
    h.event(egui::Event::PointerMoved(p));
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE });
        h.run_steps(1);
    }
    assert_eq!(h.state().session.active().unwrap().history.past_len(), steps, "the click itself is no History state");
    assert_eq!(crate::nudge_bundle::Seen::of(h.state().session.active().unwrap()), seen, "nor any other change");
    nudge(&mut h);
    assert_eq!(bounds(&h).x0, start.x0 + 3);
    assert_eq!(nudges(&h), 2, "the nudge after the click is a state of its own");
    h.state_mut().session.undo();
    assert_eq!(bounds(&h).x0, start.x0 + 2, "Undo takes back only the nudge after the click");
}
