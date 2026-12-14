//! #11890: Shift+Alt+click with a painting tool that has the Alt eyedropper adds a colour sampler
//! at the clicked pixel, as the Color Sampler tool places one: the foreground colour stays and
//! nothing is painted. Alt+click without Shift still sets the foreground; plain clicks paint.

use egui::Modifiers;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

const SHIFT_ALT: Modifiers = Modifiers { alt: true, ctrl: false, shift: true, mac_cmd: false, command: false };

/// A 400 × 300 document, a red layer to sample, blue foreground.
fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#0000ff"})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    app
}

fn click(app: &mut PhotocraftApp, x: f64, y: f64, mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, mods);
    // A click's own jitter: a move or two on the spot.
    tool_event(app, ToolEvent::Move { x, y, pressure: 1.0 }, mods);
    tool_event(app, ToolEvent::Up { x, y }, mods);
}

fn samplers(app: &mut PhotocraftApp) -> Vec<Value> {
    let r = app.run("view.colorSamplers.list", json!({})).unwrap();
    r.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default()
}

fn foreground(app: &PhotocraftApp) -> [f32; 4] {
    app.session.tools.foreground
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn shift_alt_click_adds_a_sampler_with_every_alt_eyedropper_tool() {
    for tool in [Tool::Brush, Tool::Pencil, Tool::Gradient, Tool::PaintBucket, Tool::BackgroundEraser] {
        let mut app = app(tool);
        let fg = foreground(&app);
        let before = steps(&app);
        click(&mut app, 199.7, 120.2, SHIFT_ALT);
        let got = samplers(&mut app);
        // The point the Color Sampler tool's command places for the same click.
        let mut twin = self::app(tool);
        twin.run("view.colorSamplers.add", json!({"x": 199.7, "y": 120.2})).unwrap();
        assert_eq!(got, samplers(&mut twin), "{tool:?}: one sampler at the clicked pixel");
        assert_eq!(got.len(), 1, "{tool:?}");
        assert_eq!(foreground(&app), fg, "{tool:?}: the foreground stays");
        assert_eq!(steps(&app), before, "{tool:?}: nothing painted");
    }
}

#[test]
fn at_the_limit_the_click_adds_nothing_and_says_so() {
    let mut app = app(Tool::Brush);
    for i in 0..10 {
        app.run("view.colorSamplers.add", json!({"x": 10 + i * 20, "y": 10})).unwrap();
    }
    let (fg, before) = (foreground(&app), steps(&app));
    click(&mut app, 200.0, 150.0, SHIFT_ALT);
    assert_eq!(samplers(&mut app).len(), 10);
    assert_eq!(steps(&app), before, "nothing painted");
    assert!(app.ui.status.contains("limit"), "the Color Sampler tool's limit message: {:?}", app.ui.status);
    assert!(!app.ui.status_error, "reported as the Color Sampler tool does");
    assert_eq!(foreground(&app), fg);
}

/// The Color Sampler tool places no point off the canvas and says nothing; so does this press.
#[test]
fn a_shift_alt_click_off_the_canvas_adds_nothing_and_never_panics() {
    let mut app = app(Tool::Brush);
    let fg = foreground(&app);
    app.ui.status = "Ready".into();
    for (x, y) in [(-20.0, 50.0), (450.0, 50.0), (-1e7, 10.0), (10.0, 1e7)] {
        click(&mut app, x, y, SHIFT_ALT);
        assert_eq!(app.ui.status, "Ready", "({x}, {y}): the status bar is left as it was");
    }
    assert!(samplers(&mut app).is_empty());
    assert_eq!(foreground(&app), fg);
}
