//! The Magnetic Lasso's Caps Lock cursor through the app's canvas: the width circle carries a centre mark on the
//! hotspot, Width 1 shows four dots instead, and no key puts a badge on either (#19898).

use craft::behavior::{Cursor, PaintedCursor};
use craft::ui::runtime::{cursor, windows::WindowHost};
use egui::Modifiers;

use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

/// The cursor shown with Caps Lock on, the given Width and zoom, and `mods` held over the document.
fn caps_lock_cursor(width: f32, zoom: f32, mods: Modifiers) -> Option<Cursor> {
    let mut h = harness(Tool::MagneticLasso);
    h.state_mut().ui.tool_options.magnetic.width = width;
    let view = &mut h.state_mut().ui.views[0];
    view.zoom = zoom;
    view.clear_pending();
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    // The fixture's vertical guide is at x = 200. Hover clear of it.
    hover(&mut h, 100.0, 100.0, mods);
    cursor::current(&h.ctx)
}

const KEYS: [Modifiers; 4] = [Modifiers::NONE, Modifiers::SHIFT, Modifiers::ALT, Modifiers { alt: true, shift: true, ..Modifiers::NONE }];

#[test]
fn the_caps_lock_width_circle_marks_its_centre_without_a_badge() {
    for mods in KEYS {
        let shown = caps_lock_cursor(10.0, 1.0, mods);
        assert!(
            matches!(shown, Some(Cursor::Painted(PaintedCursor::Circle { centre: true, badge: None, .. }))),
            "Width 10, {mods:?}: a circle with a centre mark and no badge, got {shown:?}"
        );
    }
}

#[test]
fn the_caps_lock_circle_keeps_scaling_with_the_zoom() {
    let radius = |zoom| match caps_lock_cursor(10.0, zoom, Modifiers::NONE) {
        Some(Cursor::Painted(PaintedCursor::Circle { radius, .. })) => radius,
        other => panic!("zoom {zoom}: a circle, got {other:?}"),
    };
    assert!(radius(2.0) > radius(1.0), "the circle grows with the zoom");
}

#[test]
fn width_one_shows_four_dots_instead_of_a_circle() {
    for mods in KEYS {
        let shown = caps_lock_cursor(1.0, 1.0, mods);
        assert_eq!(shown, Some(Cursor::Painted(PaintedCursor::FourDots)), "Width 1, {mods:?}");
    }
}
