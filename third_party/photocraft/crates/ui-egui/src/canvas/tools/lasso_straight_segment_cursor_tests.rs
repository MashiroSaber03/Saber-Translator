//! #19881: while the Lasso draws straight segments (Alt held, the button up) the pointer shows the Polygonal Lasso's
//! icon; with the button down, and once releasing Alt closes the outline, the lasso icon. The badge in that mode: none
//! with nothing selected, "+" after a drag begun with Shift, the intersect mark over a selection with a drag begun
//! without keys, though closing still replaces the selection. Under Caps Lock the crosshair stays. Driven through real
//! egui input on the real canvas.

use craft::behavior::{Cursor, CursorBadge, CursorIcon, IconId, PaintedCursor};
use craft::ui::primitives::ToolIcon;
use craft::ui::runtime::{cursor, windows::WindowHost};
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

fn shown(h: &H) -> Option<Cursor> {
    cursor::current(&h.ctx)
}

/// The icon and badge of the arrow-with-icon cursor the canvas shows now.
fn icon(h: &H) -> (IconId, Option<CursorBadge>) {
    match shown(h) {
        Some(Cursor::Painted(PaintedCursor::PointerTool { icon, badge, .. })) => (icon, badge),
        other => panic!("an arrow with a tool icon, got {other:?}"),
    }
}

fn button(h: &mut H, x: f32, y: f32, pressed: bool, modifiers: Modifiers) {
    let pos = screen(h, x, y);
    h.event(egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers });
    h.run_steps(2);
}

fn selection_bounds(h: &mut H) -> Value {
    h.state_mut().run("document.inspect", json!({})).unwrap()["selectionBounds"].clone()
}

/// Presses at (40, 40) with `at_press` held, drags freehand to (120, 40), takes Alt with the button down and lets the
/// button go there: the outline is then in straight segments. The fixture's vertical guide is at x = 200, clear of it.
fn into_straight_segments(h: &mut H, at_press: Modifiers) {
    hover(h, 40.0, 40.0, at_press);
    button(h, 40.0, 40.0, true, at_press);
    hover(h, 80.0, 60.0, at_press);
    hover(h, 120.0, 40.0, at_press);
    assert_eq!(icon(h).0, ToolIcon::Lasso.icon(), "a freehand drag shows the lasso icon");
    hover(h, 120.0, 40.0, at_press | Modifiers::ALT);
    assert_eq!(icon(h).0, ToolIcon::Lasso.icon(), "Alt with the button down keeps the lasso icon");
    button(h, 120.0, 40.0, false, at_press | Modifiers::ALT);
    hover(h, 120.0, 120.0, Modifiers::ALT);
}

#[test]
fn straight_segments_show_the_polygonal_lasso_icon_until_alt_closes_the_outline() {
    let mut h = harness(Tool::Lasso);
    WindowHost::of(&h.ctx).set_caps_lock(Some(false));
    into_straight_segments(&mut h, Modifiers::NONE);
    assert_eq!(icon(&h), (ToolIcon::PolygonalLasso.icon(), None), "the button up in straight segments, nothing selected");
    assert_eq!(selection_bounds(&mut h), Value::Null, "the outline is still open");

    hover(&mut h, 120.0, 120.0, Modifiers::NONE);
    assert_ne!(selection_bounds(&mut h), Value::Null, "releasing Alt closed the outline");
    assert_eq!(icon(&h).0, ToolIcon::Lasso.icon(), "the lasso icon is back");
}

#[test]
fn the_badge_in_straight_segments_follows_the_measured_cases() {
    let away = json!({"x": 300, "y": 200, "width": 40, "height": 40});

    let mut h = harness(Tool::Lasso);
    WindowHost::of(&h.ctx).set_caps_lock(Some(false));
    h.state_mut().run("select.rect", away.clone()).unwrap();
    into_straight_segments(&mut h, Modifiers::SHIFT);
    assert_eq!(icon(&h), (ToolIcon::PolygonalLasso.icon(), Some(CursorBadge::Add)), "a drag begun with Shift");

    let mut h = harness(Tool::Lasso);
    WindowHost::of(&h.ctx).set_caps_lock(Some(false));
    h.state_mut().run("select.rect", away).unwrap();
    let before = selection_bounds(&mut h);
    into_straight_segments(&mut h, Modifiers::NONE);
    assert_eq!(icon(&h), (ToolIcon::PolygonalLasso.icon(), Some(CursorBadge::Intersect)), "a selection, a drag begun without keys");
    hover(&mut h, 120.0, 120.0, Modifiers::NONE);
    let after = selection_bounds(&mut h);
    assert!(after != before && after[0].as_f64().is_some_and(|x| x < 200.0), "closing replaced the selection: {before} -> {after}");
    assert!(after[2].as_f64().is_some_and(|w| w < 200.0), "the far selection is gone, not intersected or added: {after}");
}

#[test]
fn caps_lock_keeps_the_crosshair_in_straight_segments() {
    let mut h = harness(Tool::Lasso);
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    hover(&mut h, 40.0, 40.0, Modifiers::NONE);
    button(&mut h, 40.0, 40.0, true, Modifiers::NONE);
    hover(&mut h, 120.0, 40.0, Modifiers::NONE);
    hover(&mut h, 120.0, 40.0, Modifiers::ALT);
    button(&mut h, 120.0, 40.0, false, Modifiers::ALT);
    hover(&mut h, 120.0, 120.0, Modifiers::ALT);
    assert_eq!(selection_bounds(&mut h), Value::Null, "the outline is still open in straight segments");
    let cursor = shown(&h);
    assert!(
        matches!(cursor, Some(Cursor::System(CursorIcon::Crosshair) | Cursor::Painted(PaintedCursor::Badged { base: CursorIcon::Crosshair, .. }))),
        "Caps Lock keeps the crosshair: {cursor:?}"
    );
}
