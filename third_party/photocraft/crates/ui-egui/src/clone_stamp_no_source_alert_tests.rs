//! #12609: a Clone Stamp press before any Alt-click opens the reference application's alert with
//! OK at the press, instead of a status-bar line, and paints nothing. The Healing Brush keeps its
//! own behaviour.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;
use crate::tools::brush_refusal::brush_refusal_alert_tests::{alerts, app, steps, stroke};

const MESSAGE: &str = if cfg!(target_os = "macos") {
    "Could not use the clone stamp tool because the area to clone has not been defined (Option-click to define a source point)."
} else {
    "Could not use the clone stamp tool because the area to clone has not been defined (Alt-click to define a source point)."
};

/// The active layer's pixels.
fn pixels(app: &PhotocraftApp) -> Vec<f32> {
    let st = app.session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(st.doc.bounds())
}

#[test]
fn a_stroke_without_a_source_alerts_once_and_paints_nothing() {
    let mut app = app(Tool::CloneStamp);
    let before = pixels(&app);
    tool_event(&mut app, ToolEvent::Down { x: 20.0, y: 32.0, pressure: 1.0 }, Modifiers::NONE);
    assert_eq!(alerts(&app), [MESSAGE], "at the press, before any move");
    assert!(app.live_stroke.is_none(), "the press starts no stroke");
    // Closed before the drag, so an alert from the move or the release would show.
    let id = app.framework.dialogs.open_dialogs().last().map(|d| d.id).unwrap();
    let ctx = crate::canvas::testing::ctx(&app);

    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    tool_event(&mut app, ToolEvent::Move { x: 44.0, y: 32.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(&mut app, ToolEvent::Up { x: 44.0, y: 32.0 }, Modifiers::NONE);
    assert!(alerts(&app).is_empty(), "neither the drag nor the release alerts");
    assert!(!app.ui.status_error, "no status-bar error as well: {}", app.ui.status);
    assert!(pixels(&app) == before, "after OK the document is unchanged");
}

#[test]
fn after_an_alt_click_the_clone_stamp_paints_without_an_alert() {
    let mut app = app(Tool::CloneStamp);
    // A white band around the source on the red layer, so the clone has something to copy.
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 64, "height": 20})).unwrap();
    app.run("edit.fill", json!({"color": "#ffffff"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    tool_event(&mut app, ToolEvent::Down { x: 10.0, y: 10.0, pressure: 1.0 }, Modifiers::ALT);
    tool_event(&mut app, ToolEvent::Up { x: 10.0, y: 10.0 }, Modifiers::ALT);
    let before = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    assert_eq!(steps(&app), before + 1, "one Clone Stamp state");
    let st = app.session.active().unwrap();
    let on_stroke = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(32, 32);
    assert!(on_stroke[1] > 0.5, "the stroke copies the white source onto the red: {on_stroke:?}");
}

#[test]
fn the_healing_brush_keeps_its_status_line() {
    let mut app = app(Tool::Healing);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    assert!(app.ui.status_error && app.ui.status.contains("source point to clone from"), "{}", app.ui.status);
}

/// #21421: an ⌥-click whose `cloneSource.set` is refused (here, a point past the clone range)
/// says why and keeps the source it had, for both tools, instead of reporting a source set.
#[test]
fn a_refused_source_point_is_reported_and_keeps_the_old_source() {
    use photocraft_engine::presets::PresetsExt;
    for tool in [Tool::CloneStamp, Tool::Healing] {
        let mut app = app(tool);
        crate::retouch_ui::set_source(&mut app, 10.0, 10.0);
        let before = (app.ui.clone_source, app.session.presets().clone.active().source);
        assert!(before.0.is_some() && !app.ui.status_error, "{tool:?}: the first point is set");
        crate::retouch_ui::set_source(&mut app, 2.0e7, 10.0);
        assert!(app.ui.status_error, "{tool:?}: the refusal is an error: {}", app.ui.status);
        assert!(!app.ui.status.starts_with("Clone source set"), "{tool:?}: {}", app.ui.status);
        assert_eq!((app.ui.clone_source, app.session.presets().clone.active().source), before, "{tool:?}: the old source stays");
    }
}
