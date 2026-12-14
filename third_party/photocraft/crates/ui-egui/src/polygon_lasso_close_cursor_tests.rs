//! #20370: with an outline open, the Polygonal Lasso shows its close cursor (its icon with the close badge, no
//! operation badge) within 3 screen pixels of the first vertex on both axes, at every zoom, and while Ctrl is held
//! anywhere over the canvas; also under Caps Lock. Driven through real egui input on the real canvas.

use craft::behavior::{Cursor, CursorBadge, CursorIcon, PaintedCursor};
use craft::ui::primitives::ToolIcon;
use craft::ui::runtime::{cursor, windows::WindowHost};
use egui::{Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, screen};
use crate::state::Tool;

/// The first vertex, in document points; the guide the harness adds is at x = 200, away from every hover here.
const START: (f32, f32) = (100.0, 100.0);

const CLOSE: Option<Option<CursorBadge>> = Some(Some(CursorBadge::Close));

fn hover_at(h: &mut Harness<'static, Box<PhotocraftApp>>, p: Pos2, m: Modifiers) {
    h.event(egui::Event::ModifiersChanged(m));
    h.event(egui::Event::PointerMoved(p));
    h.run_steps(2);
}

fn click_at(h: &mut Harness<'static, Box<PhotocraftApp>>, p: Pos2) {
    hover_at(h, p, Modifiers::NONE);
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    // Apart from the next click, so two clicks never make a double-click.
    h.run_steps(30);
}

/// The Polygonal Lasso at `zoom` with Caps Lock as given and, with `outline`, an open triangle begun at `START`.
fn lasso(zoom: f32, caps_lock: bool, outline: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(Tool::PolygonLasso);
    h.state_mut().ui.views[0].zoom = zoom;
    h.state_mut().ui.views[0].clear_pending();
    h.run_steps(2);
    WindowHost::of(&h.ctx).set_caps_lock(Some(caps_lock));
    if outline {
        for (x, y) in [START, (160.0, 100.0), (160.0, 160.0)] {
            let p = screen(&h, x, y);
            click_at(&mut h, p);
        }
        assert!(h.state().canvas_tools.selection.outline_open());
    }
    h
}

/// The badge of the polygonal lasso glyph the pointer shows `offset` screen pixels off the first vertex with `m`;
/// `None` for another cursor.
fn badge_at(h: &mut Harness<'static, Box<PhotocraftApp>>, offset: (f32, f32), m: Modifiers) -> Option<Option<CursorBadge>> {
    let p = screen(h, START.0, START.1) + vec2(offset.0, offset.1);
    hover_at(h, p, m);
    match cursor::current(&h.ctx) {
        Some(Cursor::Painted(PaintedCursor::PointerTool { icon, badge, .. })) if icon == ToolIcon::PolygonalLasso.icon() => Some(badge),
        _ => None,
    }
}

fn the_close_cursor_shows_in_the_square(zoom: f32, caps_lock: bool) {
    let mut h = lasso(zoom, caps_lock, true);
    for offset in [(3.0, 0.0), (0.0, 3.0), (3.0, 3.0), (-3.0, -3.0)] {
        assert_eq!(badge_at(&mut h, offset, Modifiers::NONE), CLOSE, "zoom {zoom}, Caps Lock {caps_lock}, {offset:?} off the first vertex");
    }
    for offset in [(4.0, 0.0), (0.0, 5.0), (3.0, 4.0), (4.0, 3.0), (-4.0, 0.0)] {
        assert_ne!(badge_at(&mut h, offset, Modifiers::NONE), CLOSE, "zoom {zoom}, Caps Lock {caps_lock}, {offset:?} off the first vertex");
    }
}

#[test]
fn the_close_cursor_shows_within_three_pixels_of_the_first_vertex_at_every_zoom() {
    for zoom in [2.0 / 3.0, 1.0, 2.0] {
        the_close_cursor_shows_in_the_square(zoom, false);
    }
}

#[test]
fn under_caps_lock_the_close_cursor_stays_and_the_crosshair_elsewhere() {
    the_close_cursor_shows_in_the_square(1.0, true);
    let mut h = lasso(1.0, true, true);
    let away = screen(&h, 130.0, 140.0);
    hover_at(&mut h, away, Modifiers::NONE);
    let crosshair = match cursor::current(&h.ctx) {
        Some(Cursor::System(icon)) => icon == CursorIcon::Crosshair,
        Some(Cursor::Painted(PaintedCursor::Badged { base, .. })) => base == CursorIcon::Crosshair,
        _ => false,
    };
    assert!(crosshair, "away from the first vertex Caps Lock keeps the crosshair, got {:?}", cursor::current(&h.ctx));
}

#[test]
fn ctrl_shows_the_close_cursor_anywhere_while_an_outline_is_open() {
    for caps_lock in [false, true] {
        let mut h = lasso(1.0, caps_lock, true);
        assert_eq!(badge_at(&mut h, (40.0, 50.0), Modifiers::COMMAND), CLOSE, "Caps Lock {caps_lock}");
        // Released, the cursor there is not the close cursor again.
        assert_ne!(badge_at(&mut h, (40.0, 50.0), Modifiers::NONE), CLOSE, "Caps Lock {caps_lock}");
    }
}

#[test]
fn ctrl_without_an_outline_shows_no_close_cursor() {
    let mut h = lasso(1.0, false, false);
    // With nothing selected: the arrow with the polygonal lasso icon and no badge; Ctrl hands the pointer to the
    // temporary Move tool (#19882), so it is not the lasso's glyph at all, close badge or not.
    assert_eq!(badge_at(&mut h, (40.0, 50.0), Modifiers::NONE), Some(None));
    assert_eq!(badge_at(&mut h, (40.0, 50.0), Modifiers::COMMAND), None);
    // Near where a first vertex would be, too.
    assert_eq!(badge_at(&mut h, (0.0, 0.0), Modifiers::COMMAND), None);
}

#[test]
fn a_click_closes_where_the_close_cursor_shows() {
    for zoom in [2.0 / 3.0, 2.0] {
        let mut h = lasso(zoom, false, true);
        let start = screen(&h, START.0, START.1);
        click_at(&mut h, start + vec2(-4.0, 0.0));
        assert!(h.state().canvas_tools.selection.outline_open(), "zoom {zoom}: 4 px off the first vertex adds a vertex");
        click_at(&mut h, start + vec2(-3.0, 3.0));
        assert!(!h.state().canvas_tools.selection.outline_open(), "zoom {zoom}: 3 px off on both axes closes");
    }
}
