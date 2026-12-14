//! #16817: the Magic Wand's cursor is its own toolbar icon with the hotspot at the wand's tip; Shift, Alt and both
//! badge it only when there is a selection; Precise Other Cursors and Caps Lock give the crosshair; over a selection a
//! press would drag it keeps the move cursor. Driven through real egui input on the real canvas; the assertions read
//! the cursor the tool asked the tool host for.

use craft::behavior::{Cursor, CursorBadge, PaintedCursor};
use craft::ui::runtime::windows::WindowHost;
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

/// A point away from the harness's guide at x = 200.
const AT: [f32; 2] = [100.0, 150.0];

fn cursor_at(h: &mut Harness<'static, Box<PhotocraftApp>>, at: [f32; 2], mods: Modifiers) -> Option<Cursor> {
    hover(h, at[0], at[1], mods);
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
}

fn cursor_with(h: &mut Harness<'static, Box<PhotocraftApp>>, mods: Modifiers) -> Option<Cursor> {
    cursor_at(h, AT, mods)
}

/// The wand icon's badge, or a panic when the cursor is not the wand icon.
fn wand_badge(cursor: Option<Cursor>) -> Option<CursorBadge> {
    let Some(Cursor::Painted(PaintedCursor::Tool { icon, badge, .. })) = cursor else { panic!("the wand icon, got {cursor:?}") };
    assert_eq!(icon, crate::icons::tool_icon(Tool::MagicWand), "the toolbar's own icon");
    badge
}

#[test]
fn the_standard_cursor_is_the_wand_icon_with_its_tip_on_the_pointer() {
    let mut h = harness(Tool::MagicWand);
    let Some(Cursor::Painted(PaintedCursor::Tool { icon, hotspot, badge, .. })) = cursor_with(&mut h, Modifiers::NONE) else {
        panic!("an icon cursor, not the system arrow");
    };
    assert_eq!(icon, crate::icons::tool_icon(Tool::MagicWand), "the toolbar's own icon");
    // The wand's tip lies in the upper right quarter of the glyph's 24-unit box.
    assert!((12.0..=24.0).contains(&hotspot.x) && (0.0..12.0).contains(&hotspot.y), "the hotspot is at the tip, got {hotspot:?}");
    assert!(badge.is_none());
}

#[test]
fn shift_and_alt_badge_the_wand_only_with_a_selection() {
    let mut h = harness(Tool::MagicWand);
    for mods in [Modifiers::SHIFT, Modifiers::ALT, Modifiers::SHIFT | Modifiers::ALT] {
        assert_eq!(wand_badge(cursor_with(&mut h, mods)), None, "no selection: {mods:?} changes nothing");
    }
    // A selection away from the pointer, so the press there would sample, not drag the outline.
    h.state_mut().run("select.rect", json!({"x": 300, "y": 20, "width": 50, "height": 50})).unwrap();
    assert_eq!(wand_badge(cursor_with(&mut h, Modifiers::NONE)), None, "no keys: no badge");
    assert_eq!(wand_badge(cursor_with(&mut h, Modifiers::SHIFT)), Some(CursorBadge::Add));
    assert_eq!(wand_badge(cursor_with(&mut h, Modifiers::ALT)), Some(CursorBadge::Subtract));
    assert_eq!(wand_badge(cursor_with(&mut h, Modifiers::SHIFT | Modifiers::ALT)), Some(CursorBadge::Intersect));
}

#[test]
fn precise_other_cursors_and_caps_lock_give_the_crosshair() {
    let mut h = harness(Tool::MagicWand);
    let crosshair = Some(Cursor::Painted(PaintedCursor::Crosshair));
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "precise"})).unwrap();
    assert_eq!(cursor_with(&mut h, Modifiers::NONE), crosshair, "Precise: the crosshair");
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "standard"})).unwrap();
    assert_ne!(cursor_with(&mut h, Modifiers::NONE), crosshair, "Standard again: the icon");
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    assert_eq!(cursor_with(&mut h, Modifiers::NONE), crosshair, "Caps Lock: the crosshair");
}

#[test]
fn inside_the_selection_the_wand_keeps_the_marquees_move_cursor() {
    let mut h = harness(Tool::MagicWand);
    h.state_mut().run("select.rect", json!({"x": 50, "y": 100, "width": 100, "height": 100})).unwrap();
    let wand = cursor_at(&mut h, AT, Modifiers::NONE);
    h.state_mut().ui.tool = Tool::RectMarquee;
    let marquee = cursor_at(&mut h, AT, Modifiers::NONE);
    assert_eq!(wand, marquee, "the same move cursor as the marquee over its selection");
    assert!(!matches!(wand, Some(Cursor::Painted(PaintedCursor::Tool { .. }))), "not the wand icon, got {wand:?}");
}
