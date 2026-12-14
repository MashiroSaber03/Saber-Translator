//! #19588: ⌥-click turns a guide to the other orientation at its own number, wherever along the guide the click
//! lands, and leaves the turned guide selected. The single "Drag Guide" step is in `guide_select`'s tests.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::guide_select;
use crate::state::Tool;

/// A 200 × 100 document with the Move tool, a vertical guide at 50 and a horizontal one at 30.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 100})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Move;
    app.run("view.newGuide", json!({"orientation": "vertical", "position": 50})).unwrap();
    app.run("view.newGuide", json!({"orientation": "horizontal", "position": 30})).unwrap();
    app
}

fn alt_click(app: &mut PhotocraftApp, x: f64, y: f64) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, Modifiers::ALT);
    tool_event(app, ToolEvent::Up { x, y }, Modifiers::ALT);
}

fn guides(app: &PhotocraftApp) -> (Vec<f64>, Vec<f64>) {
    let g = &app.session.active().unwrap().doc.guides;
    (g.vertical.clone(), g.horizontal.clone())
}

#[test]
fn alt_click_keeps_the_guides_number_wherever_the_click_lands() {
    for y in [10.0, 80.0] {
        let mut app = app();
        alt_click(&mut app, 50.0, y);
        assert_eq!(guides(&app), (vec![], vec![30.0, 50.0]), "the vertical guide at x 50, clicked at y {y}, turns at y 50");
        assert_eq!(guide_select::selected(&app), Some((false, 1)), "the turned guide stays selected");
    }
    for x in [10.0, 150.0] {
        let mut app = app();
        alt_click(&mut app, x, 30.0);
        assert_eq!(guides(&app), (vec![50.0, 30.0], vec![]), "the horizontal guide at y 30, clicked at x {x}, turns at x 30");
        assert_eq!(guide_select::selected(&app), Some((true, 1)));
    }
}
