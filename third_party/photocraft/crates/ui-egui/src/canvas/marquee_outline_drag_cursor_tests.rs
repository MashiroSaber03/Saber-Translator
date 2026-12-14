//! #18122: while a marquee drags the selection outline the cursor is the plain arrow, whatever Shift or Alt do
//! mid-drag; the Ctrl pixel drag keeps its arrow, and Object Selection's outline drag (not measured) keeps the move
//! cursor.

use craft::behavior::{Cursor, CursorIcon, PaintedCursor};
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, screen};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const MARQUEES: [Tool; 4] = [Tool::RectMarquee, Tool::EllipseMarquee, Tool::SingleRowMarquee, Tool::SingleColumnMarquee];
const ARROW: Option<Cursor> = Some(Cursor::System(CursorIcon::Default));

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

/// Presses inside the selection with `m` and drags past the click distance, the button still held.
fn start_drag(h: &mut H, m: Modifiers) {
    hold(h, m);
    pointer_to(h, 80.0, 150.0);
    let p = screen(h, 80.0, 150.0);
    h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: m });
    h.run_steps(1);
    pointer_to(h, 90.0, 158.0);
    pointer_to(h, 100.0, 165.0);
}

#[test]
fn a_marquee_outline_drag_shows_the_plain_arrow_whatever_keys_change() {
    for tool in MARQUEES {
        let mut h = selected(tool);
        start_drag(&mut h, Modifiers::NONE);
        assert_eq!(cursor(&h), ARROW, "{tool:?}: the outline drag");
        for m in [Modifiers::SHIFT, Modifiers::ALT] {
            hold(&mut h, m);
            pointer_to(&mut h, 105.0, 170.0);
            assert_eq!(cursor(&h), ARROW, "{tool:?}: {m:?} pressed mid-drag");
        }
    }
}

#[test]
fn the_ctrl_pixel_drag_keeps_its_arrow() {
    for tool in MARQUEES {
        let mut h = selected(tool);
        start_drag(&mut h, Modifiers::COMMAND);
        assert_eq!(cursor(&h), Some(Cursor::Painted(PaintedCursor::arrow(true))), "{tool:?}: the pixel drag");
    }
}

#[test]
fn object_selection_keeps_the_move_cursor_for_its_outline_drag() {
    let mut h = selected(Tool::ObjectSelection);
    h.state_mut().ui.tool_options.object_finder = true;
    start_drag(&mut h, Modifiers::NONE);
    assert_eq!(cursor(&h), Some(Cursor::System(CursorIcon::Move)), "not measured: today's cursor");
}
