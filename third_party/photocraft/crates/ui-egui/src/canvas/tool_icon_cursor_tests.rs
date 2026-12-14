//! #16823: Patch and Content-Aware Move show the arrow with their toolbar icon, Artboard and Crop the crosshair with
//! theirs; the over-selection, operation and frame cursors keep what they were, and Precise Other Cursors or Caps
//! Lock give the crosshair. Driven through real egui input on the real canvas; the assertions read the cursor the
//! window was given.

use craft::behavior::{Cursor, CursorBadge, CursorIcon, PaintedCursor, PointerGlyph};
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
    craft::ui::runtime::cursor::current(&h.ctx)
}

fn arrow_with(tool: Tool) -> Option<Cursor> {
    Some(Cursor::Painted(PaintedCursor::pointer_tool(PointerGlyph::Arrow, crate::icons::tool_icon(tool))))
}

fn crosshair_with(tool: Tool) -> Option<Cursor> {
    Some(Cursor::Painted(PaintedCursor::pointer_tool(PointerGlyph::Crosshair, crate::icons::tool_icon(tool))))
}

const CROSSHAIR: Option<Cursor> = Some(Cursor::Painted(PaintedCursor::Crosshair));

/// Precise Other Cursors, then Standard again, then Caps Lock: the crosshair, `own`, the crosshair.
fn precise_and_caps_lock_give_the_crosshair(h: &mut Harness<'static, Box<PhotocraftApp>>, own: &Option<Cursor>) {
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "precise"})).unwrap();
    assert_eq!(cursor_at(h, AT, Modifiers::NONE), CROSSHAIR, "Precise: the crosshair");
    h.state_mut().run("prefs.set", json!({"path": "cursors.other", "value": "standard"})).unwrap();
    assert_eq!(&cursor_at(h, AT, Modifiers::NONE), own, "Standard again: the tool's own cursor");
    WindowHost::of(&h.ctx).set_caps_lock(Some(true));
    assert_eq!(cursor_at(h, AT, Modifiers::NONE), CROSSHAIR, "Caps Lock: the crosshair");
    WindowHost::of(&h.ctx).set_caps_lock(Some(false));
}

#[test]
fn patch_and_content_aware_move_show_the_arrow_with_their_icon() {
    for tool in [Tool::Patch, Tool::ContentAwareMove] {
        let mut h = harness(tool);
        let own = arrow_with(tool);
        assert_eq!(cursor_at(&mut h, AT, Modifiers::NONE), own, "{tool:?}: the arrow with the tool's icon");
        precise_and_caps_lock_give_the_crosshair(&mut h, &own);
    }
}

#[test]
fn patch_and_content_aware_move_keep_the_selection_cursors() {
    for tool in [Tool::Patch, Tool::ContentAwareMove] {
        let mut h = harness(tool);
        h.state_mut().run("select.rect", json!({"x": 60, "y": 110, "width": 80, "height": 80})).unwrap();
        h.run_steps(2);
        let over = cursor_at(&mut h, AT, Modifiers::NONE);
        match tool {
            // #12130: Patch's arrow badge over the selection it would drag.
            Tool::Patch => assert_eq!(over, Some(PaintedCursor::badged(CursorIcon::Crosshair, CursorBadge::Arrow).into()), "Patch over the selection"),
            _ => assert_eq!(over, CROSSHAIR, "Content-Aware Move over the selection keeps the plain crosshair"),
        }
        let add = cursor_at(&mut h, AT, Modifiers::SHIFT);
        assert_eq!(add, Some(PaintedCursor::badged(CursorIcon::Crosshair, CursorBadge::Add).into()), "{tool:?}: Shift adds, with its badge");
        assert_eq!(cursor_at(&mut h, [300.0, 50.0], Modifiers::NONE), arrow_with(tool), "{tool:?}: outside the selection, its own pointer");
    }
}

#[test]
fn artboard_shows_the_crosshair_with_its_icon() {
    let mut h = harness(Tool::Artboard);
    let own = crosshair_with(Tool::Artboard);
    assert_eq!(cursor_at(&mut h, AT, Modifiers::NONE), own, "the crosshair with the board icon");
    precise_and_caps_lock_give_the_crosshair(&mut h, &own);
}

#[test]
fn crop_shows_the_crosshair_with_its_icon_in_the_untouched_frame() {
    let mut h = harness(Tool::Crop);
    let own = crosshair_with(Tool::Crop);
    assert_eq!(cursor_at(&mut h, AT, Modifiers::NONE), own, "inside the default frame: the crosshair with the crop icon");
    precise_and_caps_lock_give_the_crosshair(&mut h, &own);
}
