//! Ctrl+Alt hover hides Smart Guides without disabling the measurements of a duplicate drag.

use craft::behavior::kurbo::{Point, Rect};
use egui::{Color32, Modifiers, Pos2, Shape};
use egui_kittest::Harness;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, document_display::active_view, tool_event};
use crate::input::shortcut_dispatch::tests::app_harness;
use crate::state::Tool;

const GUIDE_COLOR: Color32 = Color32::from_rgb(0x0b, 0xd4, 0x31);

fn document() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    for (name, x, y, width, height) in [("E", 550, 350, 300, 260), ("A", 100, 100, 200, 160), ("D", 700, 480, 200, 200), ("B", 600, 400, 150, 120)] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::Move;
    app.ui.view.extras = true;
    app.ui.view.show.smart_guides = true;
    app.session.prefs.edit(|prefs| prefs.guides_grid_and_slices.smart_guide_color = "#0bd431".into());
    app.sync_views();
    app
}

fn draws_guide(shape: &Shape) -> bool {
    match shape {
        Shape::Vec(shapes) => shapes.iter().any(draws_guide),
        Shape::PaintChunk(shapes) => shapes.iter().any(|shape| draws_guide(&shape.shape)),
        Shape::LineSegment { stroke, .. } => stroke.color == GUIDE_COLOR,
        Shape::Rect(rect) => rect.fill == GUIDE_COLOR || rect.stroke.color == GUIDE_COLOR,
        Shape::Mesh(mesh) => mesh.vertices.iter().any(|vertex| vertex.color == GUIDE_COLOR),
        _ => false,
    }
}

fn hover(h: &mut Harness<'_, Box<PhotocraftApp>>, point: Pos2, modifiers: Modifiers) -> bool {
    h.event(egui::Event::ModifiersChanged(modifiers));
    h.hover_at(point);
    h.run_steps(2);
    h.output().shapes.iter().any(|shape| draws_guide(&shape.shape))
}

#[test]
fn ctrl_alt_hover_hides_the_measurements_in_either_modifier_order() {
    let mut h = app_harness(document());
    let revision = h.state().session.active().unwrap().revision;
    for auto_select in [true, false] {
        h.state_mut().ui.tool_options.move_auto_select = auto_select;
        for point in [Point::new(150.0, 150.0), Point::new(75.0, 380.0), Point::new(825.0, 550.0), Point::new(575.0, 370.0)] {
            let view = active_view(h.state()).unwrap();
            let screen = view.to_screen(point);
            assert!(view.rect.contains(screen), "fixture point {point:?} is on the canvas");
            assert!(hover(&mut h, screen, Modifiers::COMMAND), "Ctrl alone measures at {point:?}");
            assert!(!hover(&mut h, screen, Modifiers::COMMAND | Modifiers::ALT), "pressing Alt removes the measurement");
            assert!(hover(&mut h, screen, Modifiers::COMMAND), "releasing Alt restores the measurement");
            assert!(!hover(&mut h, screen, Modifiers::ALT), "Alt alone does not measure");
            assert!(!hover(&mut h, screen, Modifiers::ALT | Modifiers::COMMAND), "pressing Ctrl after Alt does not measure");
        }
    }
    assert_eq!(h.state().session.active().unwrap().revision, revision, "hover edits no document");
}

#[test]
fn alt_drag_still_measures_between_the_original_and_copy() {
    let mut app = document();
    let alt = Modifiers::ALT;
    tool_event(&mut app, ToolEvent::Down { x: 650.0, y: 450.0, pressure: 1.0 }, alt);
    tool_event(&mut app, ToolEvent::Move { x: 550.0, y: 450.0, pressure: 1.0 }, alt);
    let (original, copy) = super::current(&mut app, None, false, true).expect("duplicate-drag distances come from the active gesture");
    assert_eq!(original, Rect::new(600.0, 400.0, 750.0, 520.0));
    assert_eq!(copy, Rect::new(500.0, 400.0, 650.0, 520.0));
    tool_event(&mut app, ToolEvent::Up { x: 550.0, y: 450.0 }, alt);
    assert!(super::current(&mut app, None, false, false).is_none());
}
