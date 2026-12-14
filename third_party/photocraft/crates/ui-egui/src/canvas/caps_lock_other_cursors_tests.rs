//! #16821: Caps Lock gives the Lasso, Polygonal Lasso, Crop and Pen tools the precise crosshair and the Eyedropper its
//! target circle; the Move tool keeps its cursor, and Caps Lock off brings the standard cursors back. Driven through
//! real egui input on the real canvas; the assertions read the cursor the window was given.

use craft::behavior::{Cursor, CursorIcon, IconId, PaintedCursor};
use craft::ui::runtime::windows::WindowHost;
use egui::Modifiers;
use egui_kittest::Harness;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

/// A point away from the harness's guide at x = 200.
const AT: [f32; 2] = [100.0, 150.0];

fn cursor(h: &mut Harness<'static, Box<PhotocraftApp>>, caps: bool) -> Option<Cursor> {
    WindowHost::of(&h.ctx).set_caps_lock(Some(caps));
    hover(h, AT[0], AT[1], Modifiers::NONE);
    craft::ui::runtime::cursor::current(&h.ctx)
}

/// The precise crosshair, its hotspot at the centre: the system's or the painted one.
fn is_crosshair(cursor: &Option<Cursor>) -> bool {
    matches!(cursor, Some(Cursor::System(CursorIcon::Crosshair) | Cursor::Painted(PaintedCursor::Crosshair)))
}

#[test]
fn caps_lock_gives_the_lassos_crop_and_pens_the_crosshair() {
    for tool in [Tool::Lasso, Tool::PolygonLasso, Tool::Crop, Tool::Pen, Tool::CurvaturePen] {
        let mut h = harness(tool);
        let standard = cursor(&mut h, false);
        assert!(!is_crosshair(&standard), "{tool:?}: without Caps Lock its own cursor, got {standard:?}");
        let caps = cursor(&mut h, true);
        assert!(is_crosshair(&caps), "{tool:?}: Caps Lock gives the crosshair, got {caps:?}");
        assert_eq!(cursor(&mut h, false), standard, "{tool:?}: Caps Lock off restores its cursor");
    }
}

#[test]
fn caps_lock_gives_the_eyedropper_its_target() {
    let mut h = harness(Tool::Eyedropper);
    let standard = cursor(&mut h, false);
    assert!(matches!(&standard, Some(Cursor::Painted(PaintedCursor::Tool { icon, .. })) if *icon == IconId::new("eyedropper")), "got {standard:?}");
    let caps = cursor(&mut h, true);
    assert!(matches!(caps, Some(Cursor::Painted(PaintedCursor::Circle { centre: true, .. }))), "Caps Lock: the centred target, got {caps:?}");
    assert_eq!(cursor(&mut h, false), standard, "Caps Lock off restores the eyedropper");
}

#[test]
fn caps_lock_leaves_the_move_tool_alone() {
    let mut h = harness(Tool::Move);
    let standard = cursor(&mut h, false);
    assert_eq!(cursor(&mut h, true), standard, "the Move tool keeps its cursor");
}
