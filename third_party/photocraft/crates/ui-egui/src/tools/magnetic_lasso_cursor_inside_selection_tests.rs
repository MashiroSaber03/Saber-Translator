//! The Magnetic Lasso over an existing selection shows the Lasso's cursors there: the move-outline cursor, the
//! scissors with Ctrl and Ctrl+Shift, the move-duplicate cursor with Ctrl+Alt (#19894).

use craft::behavior::{Cursor, CursorBadge, CursorIcon, PaintedCursor};
use craft::ui::primitives::ToolIcon;
use craft::ui::runtime::{cursor, windows::WindowHost};
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

/// Inside the 100 x 100 selection the harness gets below; clear of its guide at x = 200.
const INSIDE: (f32, f32) = (100.0, 100.0);
const SHIFT_ALT: Modifiers = Modifiers { shift: true, alt: true, ..Modifiers::NONE };
const CTRL_SHIFT: Modifiers = Modifiers { shift: true, ..Modifiers::COMMAND };
const CTRL_ALT: Modifiers = Modifiers { alt: true, ..Modifiers::COMMAND };

/// The Magnetic Lasso over a 400 x 300 document with a selection from (50, 50) to (150, 150), Caps Lock as given.
fn selected(caps_lock: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(Tool::MagneticLasso);
    h.state_mut().run("select.rect", json!({"x": 50, "y": 50, "width": 100, "height": 100})).unwrap();
    WindowHost::of(&h.ctx).set_caps_lock(Some(caps_lock));
    h.run_steps(2);
    h
}

fn shown_at(h: &mut Harness<'static, Box<PhotocraftApp>>, at: (f32, f32), m: Modifiers) -> Option<Cursor> {
    hover(h, at.0, at.1, m);
    cursor::current(&h.ctx)
}

/// The magnetic glyph, with or without a badge.
fn magnetic(shown: &Option<Cursor>) -> Option<Option<CursorBadge>> {
    match shown {
        Some(Cursor::Painted(PaintedCursor::PointerTool { icon, badge, .. })) if *icon == ToolIcon::MagneticLasso.icon() => Some(*badge),
        _ => None,
    }
}

fn badged(badge: CursorBadge) -> Option<Cursor> {
    Some(PaintedCursor::badged(CursorIcon::Default, badge).into())
}

#[test]
fn inside_the_selection_the_magnetic_lasso_shows_the_selection_cursors() {
    let mut h = selected(false);
    let moving = Some(Cursor::from(CursorIcon::Move));
    for (m, want) in [
        (Modifiers::NONE, moving),
        (Modifiers::COMMAND, badged(CursorBadge::Scissors)),
        (CTRL_SHIFT, badged(CursorBadge::Scissors)),
        (CTRL_ALT, badged(CursorBadge::Copy)),
    ] {
        assert_eq!(shown_at(&mut h, INSIDE, m), want, "inside with {m:?}");
    }
    // Shift, Alt and Shift+Alt keep the magnetic glyph with the operation's badge, as outside.
    for (m, badge) in [(Modifiers::SHIFT, CursorBadge::Add), (Modifiers::ALT, CursorBadge::Subtract), (SHIFT_ALT, CursorBadge::Intersect)] {
        let shown = shown_at(&mut h, INSIDE, m);
        assert_eq!(magnetic(&shown), Some(Some(badge)), "inside with {m:?}: {shown:?}");
    }
}

#[test]
fn under_caps_lock_the_selection_cursors_win_over_the_width_circle_except_with_shift() {
    let mut h = selected(true);
    assert_eq!(shown_at(&mut h, INSIDE, Modifiers::NONE), Some(CursorIcon::Move.into()));
    assert_eq!(shown_at(&mut h, INSIDE, Modifiers::COMMAND), badged(CursorBadge::Scissors));
    let shown = shown_at(&mut h, INSIDE, Modifiers::SHIFT);
    assert!(matches!(shown, Some(Cursor::Painted(PaintedCursor::Circle { .. }))), "Shift inside under Caps Lock: {shown:?}");
}

#[test]
fn with_an_outline_open_the_move_outline_cursor_never_shows() {
    let mut h = selected(false);
    // An outline begun outside the selection, then the pointer back inside it.
    let p = crate::guide_cursor_tests::screen(&h, 300.0, 250.0);
    h.event(egui::Event::PointerMoved(p));
    h.run_steps(1);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    assert!(h.state().canvas_tools.selection.outline_open());
    let shown = shown_at(&mut h, INSIDE, Modifiers::NONE);
    assert!(magnetic(&shown).is_some(), "inside with an outline open: {shown:?}");
}

#[test]
fn a_press_inside_the_selection_still_starts_an_outline() {
    // Not measured in the reference application, so the press keeps today's behaviour; only the cursor changed.
    let mut h = selected(false);
    assert_eq!(shown_at(&mut h, INSIDE, Modifiers::NONE), Some(CursorIcon::Move.into()));
    let p = crate::guide_cursor_tests::screen(&h, INSIDE.0, INSIDE.1);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    assert!(h.state().canvas_tools.selection.outline_open());
}
