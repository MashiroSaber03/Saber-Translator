//! The Move tool's cursor while a drag runs (#18160): the small arrowhead with no four-way cross, hollow for the layer
//! that was already active or for the selected pixels, solid for a layer Auto-Select picked at the press, ⇧ and ⌥
//! alike. The layer marquee keeps the hover cursor, and so does a hover inside the transform box. Driven through the
//! canvas host's real press and moves; the assertions read the cursor the tool asked the host for.

use craft::behavior::{Cursor, CursorIcon, PaintedCursor, PointerGlyph};
use egui::Modifiers;
use serde_json::json;

use crate::canvas::{ToolEvent, tool_event_response};
use crate::state::Tool;
use crate::{PhotocraftApp, Services};

/// A 200 × 200 document with two opaque pixel layers, 20..60 square below and 100..140 square on top, the top one
/// active; Move tool, Auto-Select on, Snap and Smart Guides off.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    app.sync_views();
    for (x0, x1) in [(20, 60), (100, 140)] {
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(x0, x0, x1, x1), &[1.0, 0.0, 0.0, 1.0]);
                Ok(())
            })
            .unwrap();
    }
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = true;
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    app
}

fn active(app: &PhotocraftApp) -> Option<photocraft_doc::LayerId> {
    app.session.active().and_then(|st| st.active_layer)
}

fn hover(app: &mut PhotocraftApp, x: f64, y: f64, mods: Modifiers) -> Option<Cursor> {
    tool_event_response(app, ToolEvent::Move { x, y, pressure: 1.0 }, mods).cursor
}

/// Presses at (`x`, `y`) and drags 15 px right and 10 px down, the button still down; the cursor at the end.
fn drag(app: &mut PhotocraftApp, x: f64, y: f64, mods: Modifiers) -> Option<Cursor> {
    let _ = tool_event_response(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    let _ = tool_event_response(app, ToolEvent::Move { x: x + 8.0, y: y + 5.0, pressure: 1.0 }, mods);
    tool_event_response(app, ToolEvent::Move { x: x + 15.0, y: y + 10.0, pressure: 1.0 }, mods).cursor
}

fn arrowhead(hollow: bool) -> Option<Cursor> {
    Some(Cursor::Painted(PaintedCursor::arrow(hollow)))
}

fn cross() -> Option<Cursor> {
    Some(Cursor::Painted(PaintedCursor::pointer_tool(PointerGlyph::Arrow, crate::icons::tool_icon(Tool::Move))))
}

#[test]
fn a_drag_of_the_active_layer_shows_the_hollow_arrowhead_plain_shift_and_alt_alike() {
    for mods in [Modifiers::NONE, Modifiers::SHIFT, Modifiers::ALT] {
        let mut app = app();
        let before = active(&app);
        let cursor = drag(&mut app, 120.0, 120.0, mods);
        // ⌥'s duplicate becomes the active layer once the drag leaves its press; without ⌥ the press keeps it.
        if !mods.alt {
            assert_eq!(active(&app), before, "{mods:?}: the press kept the active layer");
        }
        assert!(app.canvas_tools.mover.offset().is_some(), "{mods:?}: the press started a layer drag");
        assert_eq!(cursor, arrowhead(true), "{mods:?}");
    }
}

#[test]
fn a_drag_of_a_layer_auto_select_picked_shows_the_solid_arrowhead() {
    let mut app = app();
    let before = active(&app);
    let picked = drag(&mut app, 40.0, 40.0, Modifiers::NONE);
    assert_ne!(active(&app), before, "Auto-Select picked the lower layer at the press");
    assert!(app.canvas_tools.mover.offset().is_some(), "the press started a layer drag");
    assert_eq!(picked, arrowhead(false));
    let mut app = self::app();
    assert_ne!(picked, drag(&mut app, 120.0, 120.0, Modifiers::NONE), "a drag of the active layer looks different");
}

#[test]
fn a_drag_of_the_selected_pixels_shows_the_hollow_arrowhead() {
    let mut app = app();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 40, "height": 40})).unwrap();
    let cursor = drag(&mut app, 120.0, 120.0, Modifiers::NONE);
    assert!(app.canvas_tools.mover.layer_drag().is_some_and(|d| d.moves_selection), "the press floated the selected pixels");
    assert_eq!(cursor, arrowhead(true));
}

#[test]
fn the_layer_marquee_keeps_the_hover_cursor() {
    let mut app = app();
    let hovered = hover(&mut app, 175.0, 25.0, Modifiers::NONE);
    assert_eq!(hovered, cross(), "the hover cursor over empty canvas");
    let cursor = drag(&mut app, 160.0, 15.0, Modifiers::NONE);
    assert!(app.canvas_tools.mover.dragging() && app.canvas_tools.mover.offset().is_none(), "the press started the layer marquee");
    assert_eq!(cursor, hovered);
}

#[test]
fn inside_the_transform_box_the_hover_shows_the_arrow_with_the_cross() {
    let mut app = app();
    app.ui.tool_options.move_show_transform = true;
    assert!(crate::canvas::transform_controls::frame(&app).is_some(), "the active layer shows its transform box");
    // Off the centre: the reference point there has its own drag (#18161), and off the handles (#16820).
    assert_eq!(hover(&mut app, 110.0, 128.0, Modifiers::NONE), cross());
}

#[test]
fn alt_before_a_drag_keeps_the_copy_arrow() {
    let mut app = app();
    assert_eq!(hover(&mut app, 120.0, 120.0, Modifiers::ALT), Some(Cursor::System(CursorIcon::Copy)));
}
