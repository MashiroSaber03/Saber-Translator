//! Drive the selected tools through the real canvas press and HUD popover.

use craft::behavior::kurbo::Point;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::document_display::active_view;
use crate::canvas_tool_menu::MenuKind;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const HUD_CHORD: Modifiers = Modifiers { alt: true, shift: true, ..Modifiers::NONE };
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

fn harness(tool: Tool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#0000ff"})).unwrap();
    app.run("prefs.set", json!({"path": "general.animatedZoom", "value": false})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    let mut h = app_harness(app);
    h.state_mut().run("view.actualPixels", json!({})).unwrap();
    h.run_steps(8);
    h
}

fn screen(h: &H, x: f64, y: f64) -> Pos2 {
    let view = active_view(h.state()).expect("the document canvas is shown");
    let at = view.to_screen(Point::new(x, y));
    assert!(view.rect.contains(at), "the point must be inside the canvas body: {at:?}");
    at
}

fn move_to(h: &mut H, pos: Pos2, mods: Modifiers) {
    h.event(Event::ModifiersChanged(mods));
    h.event_modifiers(Event::PointerMoved(pos), mods);
    h.run_steps(2);
}

fn button(h: &mut H, pos: Pos2, button: PointerButton, pressed: bool, mods: Modifiers) {
    h.event(Event::ModifiersChanged(mods));
    h.event_modifiers(Event::PointerButton { pos, button, pressed, modifiers: mods }, mods);
    h.run_steps(2);
}

fn assert_no_menu_or_brush_picker(h: &H) {
    assert!(h.state().ui.canvas_tool_menu.is_none(), "{:?}: no canvas context menu", h.state().ui.tool);
    assert!(crate::brush_picker::opened_at(h.state()).is_none(), "{:?}: no Brush Preset picker", h.state().ui.tool);
}

fn hud_content(h: &H, anchor: Pos2) -> Rect {
    h.query_all_by_label("Color")
        .map(|node| node.rect())
        .filter(|rect| rect.width() > rect.height() && rect.expand(4.0).contains(anchor))
        .min_by(|a, b| a.area().total_cmp(&b.area()))
        .expect("the shown HUD exposes its color field and hue strip")
}

#[test]
fn the_added_tools_pick_a_foreground_color_through_the_existing_hud() {
    for tool in [Tool::Gradient, Tool::PaintBucket, Tool::Type, Tool::Eyedropper, Tool::Pen, Tool::Rectangle, Tool::Hand] {
        let mut h = harness(tool);
        let start = screen(&h, 200.0, 150.0);
        let revision = h.state().session.active().unwrap().revision;
        let view = active_view(h.state()).unwrap();
        let journal = h.state().session.journal.len();
        move_to(&mut h, start, HUD_CHORD);
        button(&mut h, start, PointerButton::Secondary, true, HUD_CHORD);

        let hud = h.state().ui.color_hud.unwrap_or_else(|| panic!("{tool:?}: the HUD opens on right-button down"));
        assert_eq!(hud.anchor, [start.x, start.y]);
        assert_eq!(hud.start, BLUE);
        assert_no_menu_or_brush_picker(&h);

        let content = hud_content(&h, start);
        let pick = pos2(content.left() + content.height() / 2.0, content.bottom() - 2.0);
        move_to(&mut h, pick, HUD_CHORD);
        let picked = h.state().session.tools.foreground;
        assert_ne!(picked, BLUE, "{tool:?}: moving on the actual HUD edits the foreground");

        button(&mut h, pick, PointerButton::Secondary, false, HUD_CHORD);
        assert!(h.state().ui.color_hud.is_none(), "{tool:?}: release closes the HUD");
        assert_eq!(h.state().session.tools.foreground, picked, "{tool:?}: release keeps the selected color");
        assert_no_menu_or_brush_picker(&h);
        assert!(h.state().live_stroke.is_none());
        assert_eq!(h.state().session.active().unwrap().revision, revision, "{tool:?}: no document edit");
        assert_eq!(active_view(h.state()).unwrap(), view, "{tool:?}: the canvas does not pan or zoom");
        let edits = &h.state().session.journal[journal..];
        let (_, first) = edits.first().expect("the foreground pick is journaled");
        let group = first["coalesce"].as_str().expect("the HUD's coalescing key");
        assert!(edits.iter().all(|(id, args)| id == "tools.setColors" && args["coalesce"] == group), "{tool:?}: only the coalesced HUD edits");
    }
}

#[test]
fn the_measured_no_op_tools_open_no_hud_or_menu() {
    for tool in [Tool::Move, Tool::RectMarquee, Tool::Lasso, Tool::MagicWand, Tool::Zoom] {
        let mut h = harness(tool);
        let at = screen(&h, 200.0, 150.0);
        let view = active_view(h.state()).unwrap();
        let doc = h.state().session.active().unwrap();
        let (revision, history) = (doc.revision, doc.history.past_len());
        let journal = h.state().session.journal.len();
        move_to(&mut h, at, HUD_CHORD);
        for pressed in [true, false] {
            button(&mut h, at, PointerButton::Secondary, pressed, HUD_CHORD);
            assert!(h.state().ui.color_hud.is_none(), "{tool:?}: no HUD");
            assert_no_menu_or_brush_picker(&h);
            assert_eq!(h.state().session.tools.foreground, BLUE, "{tool:?}: the foreground stays unchanged");
        }
        assert_eq!(active_view(h.state()).unwrap(), view);
        let doc = h.state().session.active().unwrap();
        assert_eq!((doc.revision, doc.history.past_len()), (revision, history));
        assert_eq!(h.state().session.journal.len(), journal, "{tool:?}: no command ran");
    }
}

#[test]
fn unmodified_context_clicks_and_hands_alt_primary_zoom_keep_their_routes() {
    for tool in [Tool::Move, Tool::Zoom, Tool::Hand, Tool::QuickSelection] {
        let mut h = harness(tool);
        let at = screen(&h, 200.0, 150.0);
        move_to(&mut h, at, Modifiers::NONE);
        button(&mut h, at, PointerButton::Secondary, true, Modifiers::NONE);
        button(&mut h, at, PointerButton::Secondary, false, Modifiers::NONE);
        let menu = h.state().ui.canvas_tool_menu.as_ref().map(|menu| &menu.kind);
        assert!(
            matches!(
                (tool, menu),
                (Tool::Move, Some(MenuKind::Layers { .. })) | (Tool::Zoom | Tool::Hand, Some(MenuKind::View)) | (Tool::QuickSelection, Some(MenuKind::Tool))
            ),
            "{tool:?}: plain right-click still opens its menu: {menu:?}"
        );
    }

    let mut h = harness(Tool::Hand);
    let at = screen(&h, 200.0, 150.0);
    let zoom = active_view(h.state()).unwrap().zoom;
    move_to(&mut h, at, Modifiers::ALT);
    button(&mut h, at, PointerButton::Primary, true, Modifiers::ALT);
    button(&mut h, at, PointerButton::Primary, false, Modifiers::ALT);
    assert!(active_view(h.state()).unwrap().zoom < zoom, "Alt+primary still lends Zoom Out to the selected Hand");
    assert!(h.state().ui.color_hud.is_none());
    assert_no_menu_or_brush_picker(&h);
}

#[test]
fn a_new_hud_tool_spends_a_pasteboard_press_without_opening_later_on_the_image() {
    let mut h = harness(Tool::Gradient);
    let outside = screen(&h, -8.0, 150.0);
    let inside = screen(&h, 20.0, 150.0);
    move_to(&mut h, outside, HUD_CHORD);
    button(&mut h, outside, PointerButton::Secondary, true, HUD_CHORD);
    assert!(h.state().ui.color_hud.is_none());
    move_to(&mut h, inside, HUD_CHORD);
    assert!(h.state().ui.color_hud.is_none());
    button(&mut h, inside, PointerButton::Secondary, false, HUD_CHORD);
    assert!(h.state().ui.color_hud.is_none());
    assert_no_menu_or_brush_picker(&h);
    assert_eq!(h.state().session.tools.foreground, BLUE);
}

#[test]
fn existing_brush_huds_and_quick_selections_context_menu_keep_the_same_chord() {
    for tool in [Tool::Brush, Tool::Sharpen] {
        let mut h = harness(tool);
        let at = screen(&h, 200.0, 150.0);
        move_to(&mut h, at, HUD_CHORD);
        button(&mut h, at, PointerButton::Secondary, true, HUD_CHORD);
        assert!(h.state().ui.color_hud.is_some(), "{tool:?}: the existing brush HUD opens");
        button(&mut h, at, PointerButton::Secondary, false, HUD_CHORD);
        assert!(h.state().ui.color_hud.is_none());
        assert_no_menu_or_brush_picker(&h);
    }

    let mut h = harness(Tool::QuickSelection);
    let at = screen(&h, 200.0, 150.0);
    move_to(&mut h, at, HUD_CHORD);
    button(&mut h, at, PointerButton::Secondary, true, HUD_CHORD);
    button(&mut h, at, PointerButton::Secondary, false, HUD_CHORD);
    assert!(h.state().ui.color_hud.is_none());
    assert!(h.state().ui.canvas_tool_menu.as_ref().is_some_and(|menu| menu.kind == MenuKind::Tool));
}
