//! #16816: with nothing selected, Shift, Alt and Shift+Alt leave the Marquees' and the Lassos' pointers as they are,
//! without the "+", "−" or "×" badge, as in the reference application; with a selection they badge them as before. A
//! Shift-drag still squares the marquee. The options bar's mode buttons without a selection: #18119
//! (`marquee_mode_badge_no_selection_tests.rs`). Driven through real egui input on
//! the real canvas; the assertions read the cursor the tool asked the tool host for.

use craft::behavior::{Cursor, CursorBadge, PaintedCursor};
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

/// A point away from the harness's guide at x = 200 and from the selection the tests make.
const AT: [f32; 2] = [100.0, 150.0];

const TOOLS: [Tool; 5] = [Tool::RectMarquee, Tool::EllipseMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso];

const KEYS: [Modifiers; 3] = [Modifiers::SHIFT, Modifiers::ALT, Modifiers { shift: true, alt: true, ..Modifiers::NONE }];

fn cursor(h: &mut Harness<'static, Box<PhotocraftApp>>, mods: Modifiers) -> Option<Cursor> {
    hover(h, AT[0], AT[1], mods);
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
}

/// The selection-operation badge `cursor` carries, whatever pointer it rides on.
fn badge(cursor: &Option<Cursor>) -> Option<CursorBadge> {
    match cursor {
        Some(Cursor::Painted(PaintedCursor::Badged { badge, .. })) => Some(*badge),
        Some(Cursor::Painted(PaintedCursor::PointerTool { badge, .. } | PaintedCursor::Tool { badge, .. })) => *badge,
        _ => None,
    }
}

fn select_away(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.state_mut().run("select.rect", json!({"x": 300, "y": 20, "width": 50, "height": 50})).unwrap();
}

#[test]
fn keys_leave_the_pointer_unchanged_while_nothing_is_selected() {
    for tool in TOOLS {
        let mut h = harness(tool);
        let plain = cursor(&mut h, Modifiers::NONE);
        assert_eq!(badge(&plain), None, "{tool:?}: no badge without keys");
        for mods in KEYS {
            assert_eq!(cursor(&mut h, mods), plain, "{tool:?} with {mods:?} and nothing selected: the same pointer");
        }
    }
}

#[test]
fn keys_badge_the_pointer_with_a_selection() {
    for tool in TOOLS {
        let mut h = harness(tool);
        select_away(&mut h);
        assert_eq!(badge(&cursor(&mut h, Modifiers::NONE)), None, "{tool:?}: no keys, no badge");
        assert_eq!(badge(&cursor(&mut h, Modifiers::SHIFT)), Some(CursorBadge::Add), "{tool:?} with Shift");
        assert_eq!(badge(&cursor(&mut h, Modifiers::ALT)), Some(CursorBadge::Subtract), "{tool:?} with Alt");
        assert_eq!(badge(&cursor(&mut h, KEYS[2])), Some(CursorBadge::Intersect), "{tool:?} with Shift+Alt");
    }
}

#[test]
fn a_shift_drag_with_nothing_selected_still_squares_the_marquee() {
    let mut h = harness(Tool::RectMarquee);
    let (from, to) = (screen(&h, 20.0, 20.0), screen(&h, 120.0, 60.0));
    h.event(egui::Event::ModifiersChanged(Modifiers::SHIFT));
    h.event(egui::Event::PointerMoved(from));
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::SHIFT });
    h.run_steps(1);
    for k in 1..=3 {
        h.event(egui::Event::PointerMoved(from + (to - from) * (k as f32 / 3.0)));
        h.run_steps(1);
    }
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::SHIFT });
    h.run_steps(2);
    let state = h.state().session.active().unwrap();
    let bounds = state.doc.selection.as_ref().map(|s| s.content_bounds()).expect("the drag selected");
    let (w, h) = (bounds.x1 - bounds.x0, bounds.y1 - bounds.y0);
    assert!(w > 40 && w == h, "a square wider than the drag is tall, got {bounds:?}");
}
