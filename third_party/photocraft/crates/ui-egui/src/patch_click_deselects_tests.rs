//! #21822: a click with the Patch tool outside the selection deselects, as the Lasso's click does. A ⇧ click adds
//! nothing and a click inside the selection moves nothing, so both keep the selection.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A 200 x 120 document with a 40 x 30 rectangle selected at 40,40 and the Patch tool active.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 200, "height": 120, "background": "white"})).unwrap();
    app.run("select.rect", json!({"x": 40, "y": 40, "width": 40, "height": 30, "mode": "replace"})).unwrap();
    app.ui.tool = Tool::Patch;
    app
}

fn click(app: &mut PhotocraftApp, x: f64, y: f64, m: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, m);
    tool_event(app, ToolEvent::Up { x, y }, m);
}

fn selected(app: &PhotocraftApp) -> bool {
    app.session.active().unwrap().doc.selection.as_ref().is_some_and(|s| !s.content_bounds().is_empty())
}

#[test]
fn a_click_outside_the_selection_deselects() {
    let mut app = app();
    click(&mut app, 150.0, 100.0, Modifiers::NONE);
    assert!(!selected(&app), "the click outside dropped the selection");
    assert!(!app.ui.status_error, "{}", app.ui.status);
    assert_eq!(app.session.journal.iter().last().map(|(id, _)| id.as_str()), Some("select.deselect"), "one Deselect step");
}

#[test]
fn a_shift_click_or_a_click_inside_keeps_the_selection() {
    let mut app = app();
    click(&mut app, 150.0, 100.0, Modifiers::SHIFT);
    assert!(selected(&app), "a ⇧ click adds nothing");
    click(&mut app, 55.0, 50.0, Modifiers::NONE);
    assert!(selected(&app), "a click inside moves nothing");
}
