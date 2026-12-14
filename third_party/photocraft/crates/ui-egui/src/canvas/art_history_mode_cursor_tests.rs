use craft::behavior::Cursor;
use egui::{CursorIcon, Modifiers};
use serde_json::json;

use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

#[test]
fn art_history_shows_not_allowed_only_in_indexed_and_bitmap() {
    for (mode, blocked) in [("rgb", false), ("grayscale", false), ("cmyk", false), ("lab", false), ("indexedColor", true), ("bitmap", true)] {
        let mut h = harness(Tool::ArtHistoryBrush);
        if mode == "bitmap" {
            h.state_mut().run("image.mode.grayscale", json!({})).unwrap();
            h.state_mut().run("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
        } else if mode != "rgb" {
            h.state_mut().run(&format!("image.mode.{mode}"), json!({})).unwrap();
        }
        let surface_cursor = hover(&mut h, 100.0, 150.0, Modifiers::NONE);
        let canvas_cursor = h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.as_ref());
        if blocked {
            assert_eq!(surface_cursor, CursorIcon::NotAllowed, "{mode}");
        } else {
            assert!(matches!(canvas_cursor, Some(Cursor::Painted(_))), "{mode}: {canvas_cursor:?}");
        }

        h.state_mut().ui.tool = Tool::Pencil;
        assert_ne!(hover(&mut h, 100.0, 150.0, Modifiers::NONE), CursorIcon::NotAllowed, "the Pencil can still paint in {mode}");
    }
}
