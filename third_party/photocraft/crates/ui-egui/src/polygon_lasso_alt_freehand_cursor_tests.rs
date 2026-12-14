//! #20371: while Alt and the button draw a freehand segment of an open Polygonal Lasso outline, the pointer shows the
//! Lasso's glyph with the badge the first click latched, as in the reference application; after the release the
//! polygon glyph returns. Outlines begun with Alt or Shift+Alt were not measured and keep the polygon glyph. Driven
//! through real egui input on the real canvas; the assertions read the cursor the tool asked the tool host for.

use craft::behavior::{Cursor, CursorBadge, IconId, PaintedCursor};
use craft::imaging::ui::select::SelectPhase;
use craft::ui::primitives::ToolIcon;
use egui::{Modifiers, PointerButton};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, screen};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const SHIFT_ALT: Modifiers = Modifiers { shift: true, alt: true, ..Modifiers::NONE };

/// The glyph and badge of the arrow-with-tool pointer the canvas shows now.
fn shown(h: &H) -> (IconId, Option<CursorBadge>) {
    match h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone()) {
        Some(Cursor::Painted(PaintedCursor::PointerTool { icon, badge, .. })) => (icon, badge),
        other => panic!("an arrow with a tool glyph, got {other:?}"),
    }
}

/// Moves to document point `(x, y)` with `m` held (a drag while the button is down).
fn move_to(h: &mut H, x: f32, y: f32, m: Modifiers) {
    h.event(egui::Event::ModifiersChanged(m));
    h.event(egui::Event::PointerMoved(screen(h, x, y)));
    h.run_steps(2);
}

fn button(h: &mut H, x: f32, y: f32, down: bool, m: Modifiers) {
    h.event(egui::Event::PointerButton { pos: screen(h, x, y), button: PointerButton::Primary, pressed: down, modifiers: m });
    h.run_steps(2);
}

fn click(h: &mut H, x: f32, y: f32, m: Modifiers) {
    move_to(h, x, y, m);
    button(h, x, y, true, m);
    button(h, x, y, false, m);
}

/// Every point stays clear of the harness's guide at x = 200 and of the selection at (300, 20).
#[test]
fn an_alt_drag_in_an_open_outline_shows_the_lasso_glyph() {
    let polygon = || ToolIcon::PolygonalLasso.icon();
    // (selection, keys at the first click, the Lasso's glyph during the Alt drag, what)
    for (selected, start, lasso, what) in [
        (false, Modifiers::NONE, true, "a plain start"),
        (true, Modifiers::NONE, true, "a plain start over a selection"),
        (true, Modifiers::SHIFT, true, "a Shift start"),
        // Not measured: today's glyph.
        (false, Modifiers::ALT, false, "an Alt start"),
        (true, Modifiers::ALT, false, "an Alt start over a selection"),
        (true, SHIFT_ALT, false, "a Shift+Alt start"),
    ] {
        let mut h = harness(Tool::PolygonLasso);
        if selected {
            h.state_mut().run("select.rect", json!({"x": 300, "y": 20, "width": 50, "height": 50})).unwrap();
        }
        click(&mut h, 60.0, 60.0, start);
        click(&mut h, 140.0, 60.0, Modifiers::NONE);
        move_to(&mut h, 140.0, 100.0, Modifiers::NONE);
        let (icon, latched) = shown(&h);
        assert_eq!(icon, polygon(), "{what}: the polygon glyph between clicks");
        if start == Modifiers::SHIFT {
            assert_eq!(latched, Some(CursorBadge::Add), "{what}: the Shift start latches the plus");
        }
        if start == Modifiers::NONE {
            assert_eq!(latched, None, "{what}: a plain start latches no badge");
        }
        move_to(&mut h, 140.0, 110.0, Modifiers::ALT);
        assert_eq!(shown(&h), (polygon(), latched), "{what}: Alt with the button up");

        button(&mut h, 140.0, 110.0, true, Modifiers::ALT);
        move_to(&mut h, 120.0, 130.0, Modifiers::ALT);
        move_to(&mut h, 100.0, 140.0, Modifiers::ALT);
        assert_eq!(shown(&h), (if lasso { ToolIcon::Lasso.icon() } else { polygon() }, latched), "{what}: Alt with the button down");

        button(&mut h, 100.0, 140.0, false, Modifiers::ALT);
        move_to(&mut h, 100.0, 141.0, Modifiers::ALT);
        assert_eq!(shown(&h), (polygon(), latched), "{what}: after the release, Alt still held");
        move_to(&mut h, 100.0, 142.0, Modifiers::NONE);
        assert_eq!(shown(&h), (polygon(), latched), "{what}: after the release, Alt let go");
        assert!(matches!(h.state().canvas_tools.selection.polygon.phase(), SelectPhase::Outline { .. }), "{what}: the outline stays open");
    }
}
