//! During Alt segments the Magnetic Lasso's pointer shows the Lasso's freehand glyph while dragging and the Polygonal
//! Lasso's in straight-segment mode, with the badge the first click latched (#19897).

use craft::behavior::{Cursor, CursorBadge, PaintedCursor};
use craft::ui::primitives::ToolIcon;
use craft::ui::runtime::{cursor, windows::WindowHost};
use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A blank 200 x 150 document with a small selection in its corner, the Magnetic Lasso, Caps Lock as given.
fn app(caps_lock: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 150})).unwrap();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 10, "height": 10})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::MagneticLasso;
    WindowHost::of(app.ctx()).set_caps_lock(Some(caps_lock));
    app
}

fn down(app: &mut PhotocraftApp, (x, y): (f64, f64), m: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
}

fn to(app: &mut PhotocraftApp, (x, y): (f64, f64), m: Modifiers) {
    tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, m);
}

fn up(app: &mut PhotocraftApp, (x, y): (f64, f64), m: Modifiers) {
    tool_event(app, ToolEvent::Up { x, y }, m);
}

fn click(app: &mut PhotocraftApp, at: (f64, f64), m: Modifiers) {
    down(app, at, m);
    up(app, at, m);
}

/// The tool glyph beside the arrow and its badge; `None` for another cursor.
fn glyph(app: &PhotocraftApp) -> Option<(ToolIcon, Option<CursorBadge>)> {
    let Some(Cursor::Painted(PaintedCursor::PointerTool { icon, badge, .. })) = cursor::current(app.ctx()) else { return None };
    [ToolIcon::MagneticLasso, ToolIcon::Lasso, ToolIcon::PolygonalLasso].into_iter().find(|t| t.icon() == icon).map(|t| (t, badge))
}

/// An outline begun at (60, 60) with `start` held, led to (100, 60).
fn outline(caps_lock: bool, start: Modifiers) -> Box<PhotocraftApp> {
    let mut app = app(caps_lock);
    click(&mut app, (60.0, 60.0), start);
    for x in [70.0, 80.0, 90.0, 100.0] {
        to(&mut app, (x, 60.0), Modifiers::NONE);
    }
    assert!(app.canvas_tools.selection.outline_open());
    app
}

#[test]
fn alt_segments_show_the_lasso_glyphs_with_the_latched_badge() {
    for (start, badge) in [(Modifiers::NONE, None), (Modifiers::SHIFT, Some(CursorBadge::Add)), (Modifiers::ALT, Some(CursorBadge::Subtract))] {
        let mut app = outline(false, start);
        assert_eq!(glyph(&app), Some((ToolIcon::MagneticLasso, badge)), "{start:?}: tracing");
        // Alt pressed during a plain drag: a freehand segment, back to the edges after the release.
        down(&mut app, (100.0, 60.0), Modifiers::NONE);
        to(&mut app, (110.0, 70.0), Modifiers::ALT);
        to(&mut app, (120.0, 80.0), Modifiers::ALT);
        assert_eq!(glyph(&app), Some((ToolIcon::Lasso, badge)), "{start:?}: freehand segment");
        up(&mut app, (120.0, 80.0), Modifiers::ALT);
        to(&mut app, (125.0, 80.0), Modifiers::NONE);
        assert_eq!(glyph(&app), Some((ToolIcon::MagneticLasso, badge)), "{start:?}: after a plain drag");
        // An Alt-drag: freehand, then straight-segment mode once released with Alt held, also after Alt is released.
        down(&mut app, (125.0, 80.0), Modifiers::ALT);
        to(&mut app, (125.0, 85.0), Modifiers::ALT);
        assert_eq!(glyph(&app), Some((ToolIcon::Lasso, badge)), "{start:?}: Alt-drag");
        to(&mut app, (120.0, 80.0), Modifiers::ALT);
        up(&mut app, (120.0, 80.0), Modifiers::ALT);
        assert_eq!(glyph(&app), Some((ToolIcon::PolygonalLasso, badge)), "{start:?}: straight-segment mode");
        to(&mut app, (130.0, 90.0), Modifiers::NONE);
        assert_eq!(glyph(&app), Some((ToolIcon::PolygonalLasso, badge)), "{start:?}: straight-segment mode, Alt released");
        // The next plain click brings back the magnetic glyph.
        click(&mut app, (130.0, 90.0), Modifiers::NONE);
        to(&mut app, (140.0, 90.0), Modifiers::NONE);
        assert_eq!(glyph(&app), Some((ToolIcon::MagneticLasso, badge)), "{start:?}: after the plain click");
    }
}

#[test]
fn an_alt_click_shows_the_polygonal_lasso_glyph() {
    let mut app = outline(false, Modifiers::NONE);
    click(&mut app, (100.0, 60.0), Modifiers::ALT);
    to(&mut app, (110.0, 80.0), Modifiers::NONE);
    assert_eq!(glyph(&app), Some((ToolIcon::PolygonalLasso, None)));
}

#[test]
fn under_caps_lock_the_width_circle_stays_during_alt_segments() {
    let mut app = outline(true, Modifiers::NONE);
    click(&mut app, (100.0, 60.0), Modifiers::ALT);
    to(&mut app, (110.0, 80.0), Modifiers::NONE);
    let shown = cursor::current(app.ctx());
    assert!(matches!(shown, Some(Cursor::Painted(PaintedCursor::Circle { .. }))), "{shown:?}");
}
