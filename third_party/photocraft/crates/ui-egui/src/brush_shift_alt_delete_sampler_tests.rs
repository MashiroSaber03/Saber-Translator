//! #17570: with a painting tool that takes Shift+Alt+click for a colour sampler, Shift+Alt over an
//! existing sampler shows the Color Sampler tool's delete (scissors) cursor, and a click or a drag
//! that starts there deletes that sampler, as the Color Sampler tool's Alt+click does: nothing is
//! painted and the foreground stays. Off every sampler the click still adds one (#11890).

use craft::behavior::{Cursor, CursorBadge, CursorIcon, PaintedCursor};
use egui::Modifiers;
use egui_kittest::Harness;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::guide_cursor_tests::{harness, hover};
use crate::state::Tool;

const SHIFT_ALT: Modifiers = Modifiers { alt: true, ctrl: false, shift: true, mac_cmd: false, command: false };

/// The painting tools whose Alt stand-in adds a colour sampler on Shift+Alt+click.
const TOOLS: [Tool; 6] = [Tool::Brush, Tool::Pencil, Tool::Gradient, Tool::PaintBucket, Tool::BackgroundEraser, Tool::ColorReplacement];

/// A 400 × 300 red document, blue foreground, three samplers.
fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#0000ff"})).unwrap();
    for (x, y) in [(40, 40), (120, 80), (300, 200)] {
        app.run("view.colorSamplers.add", json!({"x": x, "y": y})).unwrap();
    }
    app.ui.tool = tool;
    app.sync_views();
    app
}

fn samplers(app: &mut PhotocraftApp) -> Vec<Value> {
    let r = app.run("view.colorSamplers.list", json!({})).unwrap();
    r.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// The document after the Color Sampler tool's delete of sampler `index`: its points and history.
fn deleted_by_the_sampler_tool(tool: Tool, index: usize) -> (Vec<Value>, usize) {
    let mut twin = app(tool);
    twin.run("view.colorSamplers.delete", json!({"index": index})).unwrap();
    (samplers(&mut twin), steps(&twin))
}

fn gesture(app: &mut PhotocraftApp, points: &[(f64, f64)], mods: Modifiers) {
    let Some((&(x, y), rest)) = points.split_first() else { return };
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    for &(x, y) in rest {
        tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, mods);
    }
    let &(x, y) = points.last().unwrap();
    tool_event(app, ToolEvent::Up { x, y }, mods);
}

#[test]
fn shift_alt_click_on_a_sampler_deletes_it_with_every_tool() {
    for tool in TOOLS {
        let mut app = app(tool);
        let fg = app.session.tools.foreground;
        // Just off sampler #2's pixel, within the Color Sampler tool's reach, with a click's jitter.
        gesture(&mut app, &[(121.0, 80.5), (121.0, 80.5)], SHIFT_ALT);
        assert_eq!((samplers(&mut app), steps(&app)), deleted_by_the_sampler_tool(tool, 1), "{tool:?}: #2 deleted as the Color Sampler tool does");
        assert_eq!(app.session.tools.foreground, fg, "{tool:?}: the foreground stays");
    }
}

#[test]
fn a_shift_alt_drag_from_a_sampler_deletes_it_and_paints_nothing() {
    for tool in [Tool::Brush, Tool::Pencil] {
        let mut app = app(tool);
        let fg = app.session.tools.foreground;
        gesture(&mut app, &[(300.0, 200.0), (280.0, 180.0), (220.0, 150.0), (200.0, 100.0)], SHIFT_ALT);
        assert_eq!((samplers(&mut app), steps(&app)), deleted_by_the_sampler_tool(tool, 2), "{tool:?}: #3 deleted, not moved, nothing painted");
        assert_eq!(app.session.tools.foreground, fg, "{tool:?}: the foreground stays");
    }
}

#[test]
fn shift_alt_click_off_every_sampler_still_adds_one() {
    let mut app = app(Tool::Pencil);
    let fg = app.session.tools.foreground;
    gesture(&mut app, &[(200.5, 150.5)], SHIFT_ALT);
    assert_eq!(samplers(&mut app).len(), 4, "a fourth sampler");
    assert_eq!(app.session.tools.foreground, fg);
}

#[test]
fn alt_click_without_shift_on_a_sampler_still_samples() {
    let mut app = app(Tool::Pencil);
    gesture(&mut app, &[(120.0, 80.0)], Modifiers::ALT);
    assert_eq!(samplers(&mut app).len(), 3, "no sampler deleted");
    assert_eq!(app.session.tools.foreground[..3], [1.0, 0.0, 0.0], "the red under the pointer");
}

/// The tool cursor at document point (`x`, 150).
fn at(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f32, mods: Modifiers) -> Option<Cursor> {
    hover(h, x, 150.0, mods);
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone())
}

#[test]
fn shift_alt_over_a_sampler_shows_the_scissors() {
    let scissors = Cursor::from(PaintedCursor::badged(CursorIcon::Default, CursorBadge::Scissors));
    let mut h = harness(Tool::Pencil);
    h.state_mut().run("view.colorSamplers.add", json!({"x": 100, "y": 150})).unwrap();
    for tool in [Tool::Pencil, Tool::Brush] {
        h.state_mut().ui.tool = tool;
        assert_eq!(at(&mut h, 100.0, SHIFT_ALT), Some(scissors.clone()), "{tool:?}: Shift+Alt over the sampler");
        assert_ne!(at(&mut h, 300.0, SHIFT_ALT), Some(scissors.clone()), "{tool:?}: off the sampler keeps today's cursor");
        assert_ne!(at(&mut h, 100.0, Modifiers::ALT), Some(scissors.clone()), "{tool:?}: Alt alone keeps the eyedropper");
    }
}
