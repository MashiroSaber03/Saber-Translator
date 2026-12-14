use craft::behavior::kurbo::Point;
use egui::{Modifiers, PointerButton, Pos2};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::document_display::active_view;
use crate::canvas_tool_menu::MenuKind;
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

const HUD_CHORD: Modifiers = Modifiers { alt: true, shift: true, ..Modifiers::NONE };
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

fn harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#0000ff"})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    let mut h = app_harness(app);
    h.state_mut().run("view.actualPixels", json!({})).unwrap();
    h.run_steps(24);
    h
}

fn screen(h: &H, x: f64, y: f64) -> Pos2 {
    let view = active_view(h.state()).unwrap();
    let at = view.to_screen(Point::new(x, y));
    assert!(view.rect.contains(at), "the point must be over the canvas body: {at:?}");
    at
}

fn move_to(h: &mut H, pos: Pos2) {
    h.event(egui::Event::PointerMoved(pos));
    h.run_steps(2);
}

fn secondary(h: &mut H, pos: Pos2, pressed: bool, modifiers: Modifiers) {
    h.event(egui::Event::ModifiersChanged(modifiers));
    h.event(egui::Event::PointerButton { pos, button: PointerButton::Secondary, pressed, modifiers });
    h.run_steps(2);
}

fn assert_no_popup_or_paint(h: &H, revision: u64) {
    let app = h.state();
    assert!(app.ui.color_hud.is_none(), "no HUD");
    assert!(app.ui.canvas_tool_menu.is_none(), "no canvas context menu");
    assert!(crate::brush_picker::opened_at(app).is_none(), "no Brush Preset picker");
    assert!(app.live_stroke.is_none(), "no live stroke");
    assert!(!app.session.journal.iter().any(|(command, _)| command == "paint.stroke"), "no committed stroke");
    assert_eq!(app.session.tools.foreground, BLUE);
    assert_eq!(app.session.active().unwrap().revision, revision);
}

#[test]
fn a_pasteboard_hud_press_is_spent_even_when_dragged_onto_the_image() {
    let mut h = harness();
    let revision = h.state().session.active().unwrap().revision;
    let inside = screen(&h, 20.0, 150.0);
    for (x, y) in [(-8.0, 150.0), (200.0, -8.0), (400.0, 150.0), (200.0, 300.0)] {
        let outside = screen(&h, x, y);
        move_to(&mut h, outside);
        secondary(&mut h, outside, true, HUD_CHORD);
        assert_no_popup_or_paint(&h, revision);
        move_to(&mut h, inside);
        assert_no_popup_or_paint(&h, revision);
        secondary(&mut h, inside, false, HUD_CHORD);
        assert_no_popup_or_paint(&h, revision);
    }
}

#[test]
fn a_hud_press_just_inside_the_image_still_opens_and_releases() {
    let mut h = harness();
    let revision = h.state().session.active().unwrap().revision;
    let inside = screen(&h, 0.5, 150.0);
    move_to(&mut h, inside);
    secondary(&mut h, inside, true, HUD_CHORD);
    let hud = h.state().ui.color_hud.expect("a press on the image opens the HUD");
    assert_eq!(hud.anchor, [inside.x, inside.y]);
    assert!(hud.hold);
    assert_eq!(hud.start, BLUE);
    secondary(&mut h, inside, false, HUD_CHORD);
    assert_no_popup_or_paint(&h, revision);
}

#[test]
fn an_unmodified_secondary_click_still_opens_the_pasteboard_menu() {
    let mut h = harness();
    let outside = screen(&h, -8.0, 150.0);
    move_to(&mut h, outside);
    secondary(&mut h, outside, true, Modifiers::NONE);
    secondary(&mut h, outside, false, Modifiers::NONE);
    let app = h.state();
    assert!(app.ui.canvas_tool_menu.as_ref().is_some_and(|menu| menu.kind == MenuKind::Pasteboard));
    assert!(app.ui.color_hud.is_none());
    assert_eq!(app.session.tools.foreground, BLUE);
}
