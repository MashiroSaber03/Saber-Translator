//! With an outline open, the Magnetic Lasso shows its close cursor in a 7 x 7 pixel square around the first point,
//! where a click closes the outline, and while Ctrl is held (#19895).

use craft::behavior::{Cursor, CursorBadge, PaintedCursor};
use craft::ui::primitives::ToolIcon;
use craft::ui::runtime::{cursor, windows::WindowHost};
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

/// Where the outline begins, on the blank document (so the first point is where the press was).
const START: (f32, f32) = (100.0, 100.0);

fn click(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f32, y: f32) {
    hover(h, x, y, Modifiers::NONE);
    let pos = screen(h, x, y);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
}

/// The Magnetic Lasso with an outline begun at `START` and led round a square back towards it, Caps Lock as given.
fn outline_open(caps_lock: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(Tool::MagneticLasso);
    WindowHost::of(&h.ctx).set_caps_lock(Some(caps_lock));
    click(&mut h, START.0, START.1);
    for (x, y) in [(130.0, 100.0), (160.0, 100.0), (160.0, 130.0), (160.0, 160.0), (130.0, 160.0), (100.0, 160.0), (100.0, 130.0)] {
        hover(&mut h, x, y, Modifiers::NONE);
    }
    assert!(h.state().canvas_tools.selection.outline_open());
    h
}

/// The badge of the magnetic glyph the pointer shows at `START` + `offset` with `m`; `None` for another cursor.
fn badge_at(h: &mut Harness<'static, Box<PhotocraftApp>>, offset: (f32, f32), m: Modifiers) -> Option<Option<CursorBadge>> {
    hover(h, START.0 + offset.0, START.1 + offset.1, m);
    match cursor::current(&h.ctx) {
        Some(Cursor::Painted(PaintedCursor::PointerTool { icon, badge, .. })) if icon == ToolIcon::MagneticLasso.icon() => Some(badge),
        _ => None,
    }
}

fn the_close_cursor_shows_in_the_square_and_with_ctrl(caps_lock: bool) {
    let mut h = outline_open(caps_lock);
    let close = Some(Some(CursorBadge::Close));
    for offset in [(3.0, 0.0), (0.0, 3.0), (3.0, 3.0), (-3.0, -3.0)] {
        assert_eq!(badge_at(&mut h, offset, Modifiers::NONE), close, "Caps Lock {caps_lock}, {offset:?} off the first point");
    }
    for offset in [(4.0, 0.0), (0.0, 4.0), (-4.0, 0.0)] {
        assert_ne!(badge_at(&mut h, offset, Modifiers::NONE), close, "Caps Lock {caps_lock}, {offset:?} off the first point");
    }
    // Ctrl held anywhere over the canvas while the outline is open.
    assert_eq!(badge_at(&mut h, (60.0, 30.0), Modifiers::COMMAND), close, "Caps Lock {caps_lock}, Ctrl held away from the start");
}

#[test]
fn the_close_cursor_shows_near_the_first_point_and_with_ctrl() {
    the_close_cursor_shows_in_the_square_and_with_ctrl(false);
}

#[test]
fn the_close_cursor_shows_under_caps_lock_too() {
    the_close_cursor_shows_in_the_square_and_with_ctrl(true);
}

#[test]
fn a_click_closes_where_the_close_cursor_shows() {
    let mut h = outline_open(false);
    // 4 pixels off the first point a click fastens a point; the outline stays open.
    click(&mut h, START.0 - 4.0, START.1 + 4.0);
    assert!(h.state().canvas_tools.selection.outline_open(), "4 px off the first point");
    click(&mut h, START.0 - 3.0, START.1 + 3.0);
    assert!(!h.state().canvas_tools.selection.outline_open(), "3 px off on both axes closes");
}
