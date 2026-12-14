//! #19567: Alt+secondary over the image is silent for the measured selection tools.

use craft::behavior::PointerButton;
use craft::keymap::Mods;
use craft::ui::canvas::ContextSource;
use craft::ui::runtime::windows::{Released, WindowHost};
use egui::{Modifiers, ViewportId, vec2};
use serde_json::json;

use super::{ContextPopup, MenuKind, context_popup};
use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;

const INSIDE: [f64; 2] = [18.0, 15.0];
const TOOLS: [Tool; 7] =
    [Tool::RectMarquee, Tool::EllipseMarquee, Tool::SingleRowMarquee, Tool::SingleColumnMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso];

fn app(tool: Tool, selected: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 100, "height": 60, "background": "white"})).unwrap();
    if selected {
        app.run("select.rect", json!({"x": 12, "y": 10, "width": 20, "height": 15})).unwrap();
    }
    app.ui.tool = tool;
    app.sync_views();
    app
}

fn settle(app: &mut PhotocraftApp, host: &WindowHost) {
    for _ in 0..64 {
        testing::frame(app);
        if host.injected_idle() {
            return;
        }
    }
    panic!("the window host did not deliver the pointer input");
}

#[test]
fn alt_secondary_preserves_the_mask_and_history_without_opening_a_menu() {
    for tool in TOOLS {
        let mut app = app(tool, true);
        testing::shown(&mut app);
        let st = app.session.active().unwrap();
        let before = st.doc.selection.clone();
        let history = st.history.past_len();
        let journal = app.session.journal.len();
        // The rule follows the active selection on the image, even away from its mask.
        for point in [INSIDE, [44.0, 30.0]] {
            testing::secondary_click(&mut app, point, Modifiers::ALT);
            assert!(app.ui.canvas_tool_menu.is_none(), "{tool:?} at {point:?}");
            let st = app.session.active().unwrap();
            assert!(st.doc.selection == before, "{tool:?}: the selection mask stays the same");
            assert_eq!(st.history.past_len(), history, "{tool:?}: no undo step");
            assert_eq!(app.session.journal.len(), journal, "{tool:?}: no command");
        }
    }
}

#[test]
fn plain_shift_and_unmeasured_chords_keep_the_selection_menu() {
    for (tool, mods) in [(Tool::RectMarquee, Modifiers::NONE), (Tool::Lasso, Modifiers::SHIFT), (Tool::RectMarquee, Modifiers::CTRL | Modifiers::SHIFT)] {
        let mut app = app(tool, true);
        testing::secondary_click(&mut app, INSIDE, mods);
        let menu = app.ui.canvas_tool_menu.as_ref().expect("the selection menu opens");
        assert!(menu.kind == MenuKind::Tool && menu.has_selection);
    }
}

#[test]
fn alt_secondary_keeps_the_no_selection_and_pasteboard_menus() {
    let mut unselected = app(Tool::Lasso, false);
    testing::secondary_click(&mut unselected, INSIDE, Modifiers::ALT);
    let menu = unselected.ui.canvas_tool_menu.as_ref().expect("the no-selection menu opens");
    assert!(menu.kind == MenuKind::Tool && !menu.has_selection);

    let mut selected = app(Tool::RectMarquee, true);
    testing::secondary_click(&mut selected, [-8.0, 15.0], Modifiers::ALT);
    let menu = selected.ui.canvas_tool_menu.as_ref().expect("the pasteboard menu opens");
    assert_eq!(menu.kind, MenuKind::Pasteboard);

    assert_eq!(
        context_popup(&mut selected, Tool::RectMarquee, Mods::ALT, INSIDE, ContextSource::Key),
        Some(ContextPopup::Menu(MenuKind::Tool)),
        "a keyboard context request keeps its menu"
    );
}

#[test]
fn the_press_modifiers_control_the_selection_click_even_when_alt_changes_before_release() {
    for (pressed, released) in [(Mods::ALT, Mods::NONE), (Mods::NONE, Mods::ALT)] {
        let mut app = app(Tool::RectMarquee, true);
        testing::shown(&mut app);
        let at = testing::to_screen(&app, INSIDE);
        let host = WindowHost::of(app.ctx());
        host.inject_click(ViewportId::ROOT, at, PointerButton::Secondary, 1, pressed, true);
        settle(&mut app, &host);
        host.inject_move(ViewportId::ROOT, at, released, 0.0);
        host.inject_release(ViewportId::ROOT, Some(at), Released::Button(PointerButton::Secondary));
        settle(&mut app, &host);
        assert_eq!(app.ui.canvas_tool_menu.is_some(), pressed == Mods::NONE, "{pressed:?} to {released:?}");
    }
}

#[test]
fn brush_alt_secondary_drag_still_resizes() {
    let mut app = app(Tool::Brush, true);
    super::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": 40}})).unwrap();
    testing::shown(&mut app);
    let size = app.session.tools.brush.size;
    let from = testing::to_screen(&app, INSIDE);
    let to = from + vec2(35.0, 0.0);
    let host = WindowHost::of(app.ctx());
    host.inject_click(ViewportId::ROOT, from, PointerButton::Secondary, 1, Mods::ALT, true);
    settle(&mut app, &host);
    host.inject_move(ViewportId::ROOT, to, Mods::ALT, 0.0);
    settle(&mut app, &host);
    assert!(app.brush_resize.active() && app.session.tools.brush.size > size);
    host.inject_release(ViewportId::ROOT, Some(to), Released::Button(PointerButton::Secondary));
    settle(&mut app, &host);
    assert!(!app.brush_resize.active() && app.ui.canvas_tool_menu.is_none());
}
