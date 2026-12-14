//! The Info panel's hint line follows the Eyedropper's modifiers and the colour sampler under the pointer (#17728).

use egui::accesskit::Role;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::panels::panel_docking;
use crate::state::Tool;

#[cfg(not(target_os = "macos"))]
const IDLE: &str = "Click to choose a new foreground color; Shift, Alt and Ctrl add options.";
#[cfg(target_os = "macos")]
const IDLE: &str = "Click to choose a new foreground color; Shift, Option and Command add options.";
const BACKGROUND: &str = "Click to choose a new background color.";
const PLACE: &str = "Click to place a new color sampler.";
#[cfg(not(target_os = "macos"))]
const MOVE_SAMPLER: &str = "Drag to move the color sampler; Alt deletes it.";
#[cfg(target_os = "macos")]
const MOVE_SAMPLER: &str = "Drag to move the color sampler; Option deletes it.";
const DELETE: &str = "Click to delete the color sampler.";
const CARRY: &str = "Drag to move the color sampler.";
const ALL: [&str; 6] = [IDLE, BACKGROUND, PLACE, MOVE_SAMPLER, DELETE, CARRY];
const MOVE: &str = "Drag to move the layer or selection.";

const SHIFT_ALT: Modifiers = Modifiers { alt: true, shift: true, ..Modifiers::NONE };
const COMMAND: Modifiers = Modifiers { command: true, mac_cmd: cfg!(target_os = "macos"), ctrl: cfg!(not(target_os = "macos")), ..Modifiers::NONE };

fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 240, "height": 160, "background": "white"})).unwrap();
    app.ui.tool = Tool::Eyedropper;
    for panel in ["navigator", "histogram", "info"] {
        panel_docking::show_panel(&mut app, panel, Some(true)).unwrap();
    }
    app.run("window.panel.iconic", json!({"panel": "info", "iconic": false})).unwrap();
    panel_docking::show_panel(&mut app, "info", Some(true)).unwrap();
    app.ui.panels.context_task_bar = false;
    let mut h = app_harness(app);
    h.run_steps(2);
    h
}

/// The one Eyedropper hint the panel shows.
fn shown(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<&'static str> {
    ALL.into_iter().filter(|text| h.query_by_role_and_label(Role::Label, text).is_some()).collect()
}

fn hover(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2, mods: Modifiers) {
    h.input_mut().events.extend([Event::ModifiersChanged(mods), Event::PointerMoved(at)]);
    h.run_steps(3);
}

fn button(h: &mut Harness<'static, Box<PhotocraftApp>>, at: Pos2, pressed: bool, modifiers: Modifiers) {
    h.input_mut().events.push(Event::PointerButton { pos: at, pressed, button: PointerButton::Primary, modifiers });
    h.run_steps(2);
}

/// A colour sampler on the document pixel under the canvas centre; returns that screen point.
fn sampler_at_centre(h: &mut Harness<'static, Box<PhotocraftApp>>) -> Pos2 {
    let centre = h.state().last_canvas_rect.center();
    hover(h, centre, Modifiers::NONE);
    let at = h.state().hover_doc.expect("the pointer is over the document");
    h.state_mut().run("view.colorSamplers.add", json!({"x": at[0], "y": at[1]})).unwrap();
    h.run_steps(2);
    centre
}

fn samplers(h: &mut Harness<'static, Box<PhotocraftApp>>) -> Vec<[f64; 2]> {
    h.state().session.active().map(|d| d.color_samplers.clone()).unwrap_or_default()
}

#[test]
fn info_eyedropper_idle_hint_stays_while_dragging_and_off_the_canvas() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let start = h.state().last_canvas_rect.center();
    hover(&mut h, start, Modifiers::NONE);
    assert_eq!(shown(&h), [IDLE]);

    button(&mut h, start, true, Modifiers::NONE);
    hover(&mut h, start + vec2(20.0, 10.0), Modifiers::NONE);
    assert_eq!(shown(&h), [IDLE], "dragging");
    button(&mut h, start + vec2(20.0, 10.0), false, Modifiers::NONE);
    assert_eq!(shown(&h), [IDLE], "after the release");

    hover(&mut h, pos2(2.0, 2.0), Modifiers::NONE);
    assert_eq!(shown(&h), [IDLE], "pointer off the canvas");
}

#[test]
fn info_eyedropper_hint_follows_modifiers_and_the_sampler_under_the_pointer() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let on = sampler_at_centre(&mut h);
    let off = on + vec2(-60.0, -40.0);
    assert!(h.state().last_canvas_rect.contains(off));

    hover(&mut h, off, Modifiers::ALT);
    assert_eq!(shown(&h), [BACKGROUND]);
    hover(&mut h, on, Modifiers::ALT);
    assert_eq!(shown(&h), [BACKGROUND], "Alt says the same over a sampler");

    hover(&mut h, off, Modifiers::SHIFT);
    assert_eq!(shown(&h), [PLACE]);
    hover(&mut h, off, SHIFT_ALT);
    assert_eq!(shown(&h), [PLACE], "Shift+Alt off a sampler places one too");

    hover(&mut h, on, Modifiers::SHIFT);
    assert_eq!(shown(&h), [MOVE_SAMPLER]);
    hover(&mut h, on, SHIFT_ALT);
    assert_eq!(shown(&h), [DELETE]);

    hover(&mut h, on, Modifiers::NONE);
    assert_eq!(shown(&h), [IDLE], "releasing the keys brings the idle hint back");
}

#[test]
fn info_eyedropper_shift_drag_moves_the_sampler_and_keeps_its_hint() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let on = sampler_at_centre(&mut h);
    let before = samplers(&mut h);
    let to = on + vec2(-50.0, -30.0);

    hover(&mut h, on, Modifiers::SHIFT);
    button(&mut h, on, true, Modifiers::SHIFT);
    hover(&mut h, to, Modifiers::SHIFT);
    assert_eq!(shown(&h), [MOVE_SAMPLER], "the hint stays while the sampler is dragged away from its spot");
    button(&mut h, to, false, Modifiers::SHIFT);

    let after = samplers(&mut h);
    assert_eq!(after.len(), before.len(), "the drag moved the sampler instead of adding one");
    assert!(after[0][0] < before[0][0] && after[0][1] < before[0][1], "the sampler went up and left with the pointer");
    hover(&mut h, to, Modifiers::SHIFT);
    assert_eq!(shown(&h), [MOVE_SAMPLER], "the sampler is under the pointer again");
}

#[test]
fn info_eyedropper_shift_click_on_a_sampler_still_adds_one() {
    let mut h = harness();
    let on = sampler_at_centre(&mut h);
    hover(&mut h, on, Modifiers::SHIFT);
    button(&mut h, on, true, Modifiers::SHIFT);
    button(&mut h, on, false, Modifiers::SHIFT);
    assert_eq!(samplers(&mut h).len(), 2, "a Shift click without a drag keeps adding a sampler");
}

/// Ctrl over a colour sampler carries the sampler, not the layer (#11749): the hint says so over it and through the
/// drag, and off a sampler stays the temporary Move tool's.
#[test]
fn info_eyedropper_ctrl_on_a_sampler_hints_the_sampler_move() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let on = sampler_at_centre(&mut h);
    let off = on + vec2(-60.0, -40.0);

    hover(&mut h, off, COMMAND);
    assert_eq!(shown(&h), Vec::<&str>::new());
    assert!(h.query_by_role_and_label(Role::Label, MOVE).is_some(), "off a sampler Ctrl is the Move tool's");

    hover(&mut h, on, COMMAND);
    assert_eq!(shown(&h), [CARRY]);
    assert!(h.query_by_role_and_label(Role::Label, MOVE).is_none());

    button(&mut h, on, true, COMMAND);
    hover(&mut h, on + vec2(-50.0, -30.0), COMMAND);
    assert_eq!(shown(&h), [CARRY], "the hint stays while the sampler is carried away from its spot");
    button(&mut h, on + vec2(-50.0, -30.0), false, COMMAND);
}
