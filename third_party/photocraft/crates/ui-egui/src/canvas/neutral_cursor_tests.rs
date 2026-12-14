//! #21093: the pointers PhotoCraft paints over the canvas are black and white, as the reference application's, not
//! tinted by the theme's accent.

use craft::behavior::Cursor;
use craft::ui::primitives::painted_image;
use craft::ui::runtime::{env::Env, windows::WindowHost};
use egui::Modifiers;

use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

#[test]
fn painted_tool_pointers_have_only_black_white_and_grey_pixels() {
    for tool in [Tool::Move, Tool::HistoryBrush, Tool::ObjectSelection, Tool::Zoom] {
        let mut h = harness(tool);
        WindowHost::of(&h.ctx).set_caps_lock(Some(false));
        hover(&mut h, 100.0, 150.0, Modifiers::NONE);
        let cursor = h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone());
        let Some(Cursor::Painted(painted)) = cursor else { panic!("{tool:?}: a painted pointer over the canvas, got {cursor:?}") };
        let bitmap = painted_image(&Env::of_root(&h.ctx), &painted, 2.0).expect("the pointer has a cursor bitmap");
        let seen = || bitmap.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 0);
        assert!(seen().all(|p| p[0] == p[1] && p[1] == p[2]), "{tool:?}: a pixel of {painted:?} is tinted");
        assert!(seen().any(|p| p[3] > 200), "{tool:?}: the pointer has opaque marks");
    }
}
