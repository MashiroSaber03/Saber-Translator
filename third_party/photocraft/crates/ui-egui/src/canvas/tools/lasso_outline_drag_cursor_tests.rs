//! #19884: while the Lasso drags the selection outline the cursor is the plain black arrow, whatever Shift or Alt do
//! mid-drag (its "Move Selection" step is in `selection_move_step_tests`); the marquees keep their own arrow (#18122),
//! and the cursor before the press and after the release is the hover cursor.

use craft::behavior::{Cursor, CursorIcon, PaintedCursor};
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, screen};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const BLACK_ARROW: Option<Cursor> = Some(Cursor::Painted(PaintedCursor::BlackArrow));

/// A document with a selection away from the harness's guide, `tool` active.
fn selected(tool: Tool) -> H {
    let mut h = harness(tool);
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.state_mut().run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    h.state_mut().run("select.rect", json!({"x": 40, "y": 100, "width": 100, "height": 100})).unwrap();
    h
}

fn cursor(h: &H) -> Option<Cursor> {
    h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone())
}

fn pointer_to(h: &mut H, x: f32, y: f32) {
    let p = screen(h, x, y);
    h.event(egui::Event::PointerMoved(p));
    h.run_steps(2);
}

fn hold(h: &mut H, m: Modifiers) {
    h.event(egui::Event::ModifiersChanged(m));
    h.run_steps(2);
}

/// Presses inside the selection and drags past the click distance, the button still held.
fn start_drag(h: &mut H) {
    pointer_to(h, 80.0, 150.0);
    let p = screen(h, 80.0, 150.0);
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    pointer_to(h, 90.0, 158.0);
    pointer_to(h, 100.0, 165.0);
}

fn release(h: &mut H, x: f32, y: f32) {
    let p = screen(h, x, y);
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

#[test]
fn a_lasso_outline_drag_shows_the_black_arrow_whatever_keys_change() {
    let mut h = selected(Tool::Lasso);
    start_drag(&mut h);
    assert_eq!(cursor(&h), BLACK_ARROW, "the outline drag");
    for m in [Modifiers::SHIFT, Modifiers::ALT] {
        hold(&mut h, m);
        pointer_to(&mut h, 105.0, 170.0);
        assert_eq!(cursor(&h), BLACK_ARROW, "{m:?} pressed mid-drag");
    }
}

#[test]
fn the_cursor_before_the_press_and_after_the_release_is_the_hover_cursor() {
    let mut h = selected(Tool::Lasso);
    pointer_to(&mut h, 80.0, 150.0);
    let before = cursor(&h);
    assert_ne!(before, BLACK_ARROW, "hovering inside the selection");
    start_drag(&mut h);
    release(&mut h, 100.0, 165.0);
    // The outline moved under the pointer, so it hovers inside the selection again, as before the press.
    pointer_to(&mut h, 100.0, 166.0);
    assert_eq!(cursor(&h), before, "after the release");
}

#[test]
fn the_marquee_keeps_its_own_arrow_for_the_outline_drag() {
    let mut h = selected(Tool::RectMarquee);
    start_drag(&mut h);
    assert_eq!(cursor(&h), Some(Cursor::System(CursorIcon::Default)), "#18122: the marquee's arrow");
}
