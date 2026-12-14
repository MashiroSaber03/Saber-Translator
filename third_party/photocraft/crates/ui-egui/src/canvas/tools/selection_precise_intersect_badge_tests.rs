//! #19885: under the precise cursor (Caps Lock), Shift+Alt with the Lasso or the Rectangular Marquee shows the
//! crosshair with a small eight-armed star, inside and outside the selection, as in the reference application; without
//! Caps Lock it is the cross. "+" and "−" look the same in both. Driven through real egui input on the real canvas;
//! the assertions read the cursor the tool asked the tool host for.

use craft::behavior::{Cursor, CursorBadge, CursorIcon, PaintedCursor};
use craft::ui::primitives::painted_image;
use craft::ui::runtime::{env::Env, windows::WindowHost};
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

/// Points away from the harness's guide at x = 200: one outside the selection the tests make, one inside it.
const OUTSIDE: [f32; 2] = [100.0, 150.0];
const INSIDE: [f32; 2] = [320.0, 40.0];

const SHIFT_ALT: Modifiers = Modifiers { shift: true, alt: true, ..Modifiers::NONE };

/// The options bar's Intersect button (`ui.set_selection_mode`).
const INTERSECT: u8 = 3;

fn with_selection(tool: Tool, caps_lock: bool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(tool);
    WindowHost::of(&h.ctx).set_caps_lock(Some(caps_lock));
    h.state_mut().run("select.rect", json!({"x": 300, "y": 20, "width": 50, "height": 50})).unwrap();
    h
}

fn cursor(h: &mut Harness<'static, Box<PhotocraftApp>>, at: [f32; 2], mods: Modifiers) -> Option<Cursor> {
    hover(h, at[0], at[1], mods);
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
}

fn crosshair(badge: CursorBadge) -> Option<Cursor> {
    Some(Cursor::Painted(PaintedCursor::badged(CursorIcon::Crosshair, badge)))
}

#[test]
fn caps_lock_shift_alt_shows_the_star_inside_and_outside_the_selection() {
    for tool in [Tool::Lasso, Tool::RectMarquee] {
        let mut h = with_selection(tool, true);
        for at in [OUTSIDE, INSIDE] {
            assert_eq!(cursor(&mut h, at, SHIFT_ALT), crosshair(CursorBadge::IntersectStar), "{tool:?} at {at:?}, Shift+Alt");
            h.state_mut().ui.set_selection_mode(INTERSECT);
            assert_eq!(cursor(&mut h, at, Modifiers::NONE), crosshair(CursorBadge::IntersectStar), "{tool:?} at {at:?}, Intersect mode");
            h.state_mut().ui.set_selection_mode(0);
        }
    }
}

#[test]
fn the_cross_without_caps_lock_and_plus_and_minus_in_both() {
    for tool in [Tool::Lasso, Tool::RectMarquee] {
        for caps_lock in [false, true] {
            let mut h = with_selection(tool, caps_lock);
            let badge_of = |cursor: Option<Cursor>| match cursor {
                Some(Cursor::Painted(PaintedCursor::Badged { badge, .. })) => Some(badge),
                Some(Cursor::Painted(PaintedCursor::PointerTool { badge, .. })) => badge,
                _ => None,
            };
            if !caps_lock {
                assert_eq!(badge_of(cursor(&mut h, OUTSIDE, SHIFT_ALT)), Some(CursorBadge::Intersect), "{tool:?}: the cross");
            }
            assert_eq!(badge_of(cursor(&mut h, OUTSIDE, Modifiers::SHIFT)), Some(CursorBadge::Add), "{tool:?}, Caps Lock {caps_lock}: plus");
            assert_eq!(badge_of(cursor(&mut h, OUTSIDE, Modifiers::ALT)), Some(CursorBadge::Subtract), "{tool:?}, Caps Lock {caps_lock}: minus");
        }
    }
}

/// Not measured for the other selection tools: they keep the cross under Caps Lock.
#[test]
fn unmeasured_tools_keep_the_cross_under_caps_lock() {
    for tool in [Tool::PolygonLasso, Tool::EllipseMarquee] {
        let mut h = with_selection(tool, true);
        assert_eq!(cursor(&mut h, OUTSIDE, SHIFT_ALT), crosshair(CursorBadge::Intersect), "{tool:?}");
    }
}

#[test]
fn the_star_is_drawn_apart_from_the_cross_with_the_hotspot_on_the_crosshair() {
    let h = harness(Tool::Lasso);
    let env = Env::of_root(&h.ctx);
    let draw = |badge| painted_image(&env, &PaintedCursor::badged(CursorIcon::Crosshair, badge), 2.0).expect("a cursor bitmap");
    // How far the drawing reaches left of and above the hotspot: the crosshair's arms, as the badge lies below right.
    let reach = |bitmap: &craft::ui::runtime::cursor::CursorBitmap| {
        let width = usize::from(bitmap.size[0]);
        let [hx, hy] = bitmap.hotspot.map(usize::from);
        let opaque = bitmap.rgba.as_chunks::<4>().0.iter().enumerate().filter(|(_, px)| px[3] > 0).map(|(i, _)| (i % width, i / width));
        opaque.fold([0, 0], |[left, up], (x, y)| [left.max(hx.saturating_sub(x)), up.max(hy.saturating_sub(y))])
    };
    let (star, cross) = (draw(CursorBadge::IntersectStar), draw(CursorBadge::Intersect));
    assert_eq!(reach(&star), reach(&cross), "the hotspot stays on the crosshair's centre");
    assert!(star.size != cross.size || star.rgba != cross.rgba, "the star looks different from the cross");
}
