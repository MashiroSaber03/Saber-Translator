//! #18130: an arrow-key nudge with the Move tool on a layer locked in place (Lock all, Lock position, the
//! Background) opens one alert of its own that says the nudge could not be done, instead of only a status-bar line.
//! Layers with only a pixel lock still nudge; several layers and a selection keep today's behaviour.

use craft::ui::dialog::StackDialog;
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::{LayerId, Locks};
use serde_json::json;

use super::{MESSAGE, NUDGE_MESSAGE};
use crate::PhotocraftApp;

/// A name and the locks it sets.
type LockCase = (&'static str, fn(&mut Locks));

/// A document of a Background and one red-filled layer, the Move tool picked with Auto-Select off and the layer
/// selected.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = crate::nudge_bundle_tests::harness();
    h.state_mut().ui.tool_options.move_auto_select = false;
    h
}

fn layer(h: &Harness<'_, Box<PhotocraftApp>>) -> LayerId {
    h.state().session.active().unwrap().active_layer.unwrap()
}

fn background(h: &Harness<'_, Box<PhotocraftApp>>) -> LayerId {
    h.state().session.active().unwrap().doc.background().unwrap().id
}

fn set_locks(h: &mut Harness<'_, Box<PhotocraftApp>>, id: LayerId, f: impl Fn(&mut Locks)) {
    h.state_mut()
        .session
        .edit("lock", |doc, _| {
            f(&mut doc.layer_mut(id).unwrap().locks);
            Ok(())
        })
        .unwrap();
}

fn select(h: &mut Harness<'_, Box<PhotocraftApp>>, id: LayerId) {
    h.state_mut().run("layer.select", json!({"layer": id})).unwrap();
    h.run_steps(1);
}

/// The messages of the open alerts.
fn alerts(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<String> {
    let dialogs = &h.state().framework.dialogs;
    let message = |id| dialogs.get_by_id::<craft::ui::dialog::HostedAlert>(id)?.json_fields()?.get("message")?.as_str().map(String::from);
    dialogs.stack().ids().filter_map(message).collect()
}

fn history(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<String> {
    h.state().session.active().unwrap().history.entries().to_vec()
}

fn offset(h: &Harness<'_, Box<PhotocraftApp>>, id: LayerId) -> (i32, i32) {
    let st = h.state().session.active().unwrap();
    let b = st.doc.layer(id).unwrap().surface().unwrap().content_bounds();
    (b.x0, b.y0)
}

fn press(h: &mut Harness<'_, Box<PhotocraftApp>>, mods: Modifiers, key: Key) {
    h.key_press_modifiers(mods, key);
    h.run_steps(2);
}

#[test]
fn a_nudge_of_a_layer_locked_in_place_opens_one_alert_of_its_own() {
    let cases: [LockCase; 3] = [("Lock all", |l| l.all = true), ("Lock position", |l| l.position = true), ("Background", |_| {})];
    for (name, lock) in cases {
        for mods in [Modifiers::NONE, Modifiers::SHIFT] {
            let mut h = harness();
            let id = if name == "Background" { background(&h) } else { layer(&h) };
            set_locks(&mut h, id, lock);
            select(&mut h, id);
            let (before, at) = (history(&h), offset(&h, id));
            press(&mut h, mods, Key::ArrowRight);
            assert_eq!(alerts(&h), [NUDGE_MESSAGE], "{name}, {mods:?}");
            // The 2nd and 3rd press go to the alert: still one, nothing moves.
            press(&mut h, mods, Key::ArrowRight);
            press(&mut h, mods, Key::ArrowDown);
            assert_eq!(alerts(&h), [NUDGE_MESSAGE], "{name}: one alert for three presses");
            assert_eq!((history(&h), offset(&h, id)), (before.clone(), at), "{name}: nothing moved, no state");
        }
    }
    assert_ne!(NUDGE_MESSAGE, MESSAGE, "a text other than the drag alert's");
}

#[test]
fn enter_space_escape_and_ok_close_the_alert_and_no_press_is_replayed() {
    for close in ["Enter", "Space", "Escape", "OK"] {
        let mut h = harness();
        let id = layer(&h);
        set_locks(&mut h, id, |l| l.position = true);
        let (before, at) = (history(&h), offset(&h, id));
        press(&mut h, Modifiers::NONE, Key::ArrowLeft);
        press(&mut h, Modifiers::NONE, Key::ArrowLeft);
        assert_eq!(alerts(&h).len(), 1, "{close}");
        match close {
            "Enter" => press(&mut h, Modifiers::NONE, Key::Enter),
            "Space" => press(&mut h, Modifiers::NONE, Key::Space),
            "Escape" => press(&mut h, Modifiers::NONE, Key::Escape),
            _ => {
                h.get_by_label("OK").click();
                h.run_steps(2);
            }
        }
        h.run_steps(4);
        assert!(alerts(&h).is_empty(), "{close} closed the alert and no other followed");
        assert_eq!((history(&h), offset(&h, id)), (before, at), "{close}: nothing moved");
    }
}

#[test]
fn layers_with_only_a_pixel_lock_still_nudge() {
    let cases: [LockCase; 3] = [("no lock", |_| {}), ("Lock image pixels", |l| l.pixels = true), ("Lock transparent pixels", |l| l.transparency = true)];
    for (name, lock) in cases {
        let mut h = harness();
        let id = layer(&h);
        set_locks(&mut h, id, lock);
        let at = offset(&h, id);
        press(&mut h, Modifiers::NONE, Key::ArrowRight);
        assert!(alerts(&h).is_empty(), "{name}");
        assert!(offset(&h, id).0 > at.0, "{name}: the layer moved right");
        assert_eq!(history(&h).last().map(String::as_str), Some("Nudge"), "{name}");
    }
}

/// Not measured, so they keep today's behaviour: no nudge alert with several layers selected or with a selection.
#[test]
fn several_layers_or_a_selection_open_no_nudge_alert() {
    let mut h = harness();
    let bg = background(&h);
    h.state_mut().run("layer.select", json!({"layer": bg, "mode": "add"})).unwrap();
    press(&mut h, Modifiers::NONE, Key::ArrowRight);
    assert!(!alerts(&h).iter().any(|m| m == NUDGE_MESSAGE), "several layers");

    let mut h = harness();
    let id = layer(&h);
    set_locks(&mut h, id, |l| l.position = true);
    h.state_mut().run("select.rect", json!({"x": 40, "y": 40, "width": 20, "height": 20})).unwrap();
    press(&mut h, Modifiers::NONE, Key::ArrowRight);
    assert!(!alerts(&h).iter().any(|m| m == NUDGE_MESSAGE), "a selection");
}
