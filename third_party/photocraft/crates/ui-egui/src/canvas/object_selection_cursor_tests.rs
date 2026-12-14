//! #12865: the Object Selection cursor stays the same with ⇧, ⌥ or ⇧⌥ held: no + / − / × badge,
//! though the keys still add, subtract and intersect. In Rectangle mode it is a crosshair with a
//! small dotted rectangle at its lower right. Patch and Content-Aware Move keep their badges. Driven
//! through real egui input on the real canvas; the assertions read the cursor the tool asked the
//! tool host for.

use craft::behavior::{Cursor, CursorBadge, PaintedCursor};
use craft::ui::runtime::windows::WindowHost;
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::json;

use super::object_selection_rings;
use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

/// A point away from the harness's guide at x = 200 and outside the selection below.
const AT: [f32; 2] = [100.0, 150.0];

const SHIFT_ALT: Modifiers = Modifiers { alt: true, shift: true, ctrl: false, mac_cmd: false, command: false };

/// The cursor the tool host was asked for at `AT` with `mods` held.
fn cursor_with(h: &mut Harness<'static, Box<PhotocraftApp>>, mods: Modifiers) -> Option<Cursor> {
    hover(h, AT[0], AT[1], mods);
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
}

/// `tool` over a document with a selection away from `AT`.
fn selected(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = harness(tool);
    h.state_mut().run("select.rect", json!({"x": 10, "y": 10, "width": 30, "height": 30})).unwrap();
    h
}

/// The badge a cursor carries, `None` for one without.
fn badge_of(c: &Option<Cursor>) -> Option<CursorBadge> {
    match c {
        Some(Cursor::Painted(PaintedCursor::Badged { badge, .. })) => Some(*badge),
        Some(Cursor::Painted(PaintedCursor::Circle { badge, .. } | PaintedCursor::Outline { badge, .. })) => *badge,
        _ => None,
    }
}

#[test]
fn the_cursor_stays_the_same_with_shift_alt_or_both() {
    for mut h in [harness(Tool::ObjectSelection), selected(Tool::ObjectSelection)] {
        let plain = cursor_with(&mut h, Modifiers::NONE);
        assert_eq!(plain, Some(Cursor::Painted(PaintedCursor::strokes(object_selection_rings()))), "the dotted-rectangle crosshair");
        for m in [Modifiers::SHIFT, Modifiers::ALT, SHIFT_ALT] {
            assert_eq!(cursor_with(&mut h, m), plain, "{m:?}");
        }
    }
}

#[test]
fn the_options_bar_mode_still_shows_whatever_key_is_held() {
    let mut h = selected(Tool::ObjectSelection);
    h.state_mut().ui.set_selection_mode(1);
    for m in [Modifiers::NONE, Modifiers::ALT, SHIFT_ALT] {
        assert_eq!(badge_of(&cursor_with(&mut h, m)), Some(CursorBadge::Add), "bar Add, {m:?}");
    }
}

#[test]
fn patch_and_content_aware_move_keep_their_badges() {
    // The same cursor function as Object Selection's; their outline still shows what the keys do.
    for tool in [Tool::Patch, Tool::ContentAwareMove] {
        let mut h = selected(tool);
        assert_eq!(badge_of(&cursor_with(&mut h, Modifiers::SHIFT)), Some(CursorBadge::Add), "{tool:?}");
        assert_eq!(badge_of(&cursor_with(&mut h, Modifiers::ALT)), Some(CursorBadge::Subtract), "{tool:?}");
    }
}

#[test]
fn the_rings_are_a_crosshair_and_a_dotted_rectangle_at_the_lower_right() {
    let rings = object_selection_rings();
    let (arms, dashes) = rings.split_at(2);
    for arm in arms {
        let (lo, hi) = (arm[0].x.min(arm[0].y), arm[1].x.max(arm[1].y));
        assert!(lo < 0.0 && hi > 0.0, "each arm runs through the hotspot");
    }
    assert!(dashes.iter().flatten().all(|p| p.x > 0.0 && p.y > 0.0), "the rectangle lies below right of the hotspot");
    // Its top edge comes and goes: dashes with gaps between them.
    let top_y = dashes.iter().flatten().map(|p| p.y).fold(f32::MAX, f32::min);
    let mut top: Vec<(f32, f32)> = dashes.iter().filter(|r| r.iter().all(|p| p.y == top_y)).map(|r| (r[0].x.min(r[1].x), r[0].x.max(r[1].x))).collect();
    top.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(top.len() >= 2, "the top edge is several dashes");
    assert!(top.windows(2).all(|w| w[1].0 > w[0].1), "with gaps between them");
}

#[test]
fn precise_other_cursors_and_caps_lock_keep_the_plain_crosshair() {
    let mut h = harness(Tool::ObjectSelection);
    let crosshair = Some(Cursor::Painted(PaintedCursor::Crosshair));
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "precise"})).unwrap();
    assert_eq!(cursor_with(&mut h, Modifiers::NONE), crosshair, "Precise: the crosshair");
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "standard"})).unwrap();
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    assert_eq!(cursor_with(&mut h, Modifiers::NONE), crosshair, "Caps Lock: the same crosshair");
}

/// The options bar's badge wins over Precise Other Cursors and Caps Lock, as before this change
/// (not measured in the reference): the badged crosshair, not the plain one.
#[test]
fn a_bar_mode_keeps_its_badge_with_precise_cursors_and_caps_lock() {
    let mut h = harness(Tool::ObjectSelection);
    h.state_mut().ui.set_selection_mode(2);
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "precise"})).unwrap();
    assert_eq!(badge_of(&cursor_with(&mut h, Modifiers::NONE)), Some(CursorBadge::Subtract), "Precise");
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "standard"})).unwrap();
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    assert_eq!(badge_of(&cursor_with(&mut h, Modifiers::NONE)), Some(CursorBadge::Subtract), "Caps Lock");
}
