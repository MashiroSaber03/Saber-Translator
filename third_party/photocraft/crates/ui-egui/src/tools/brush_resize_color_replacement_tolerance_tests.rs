//! #17760: Color Replacement has no opacity, so the Ctrl+Alt+drag (Alt+right-drag) readout's
//! "Opacity" row is its Tolerance, as in the reference application. With "Vary Round Brush Hardness
//! on HUD" on the row is a third one beside Hardness; with it off the level row reads and changes
//! the Tolerance at 0.25 % per screen point, down raising it. The gesture paints nothing and adds no
//! history state, and every other tool keeps its rows.

use serde_json::json;

use super::*;

use crate::canvas::{ToolEvent, testing};

/// A 200 x 100 white document at 100 % zoom with `tool` active, a 40 px, 50 % hard, 100 % opaque
/// brush, and "Vary Round Brush Hardness on HUD" set to `vary`. The window is made a Mac's: off
/// macOS the host reports Ctrl as the command key, and the Ctrl+Alt chord needs Ctrl its own key.
fn app(tool: Tool, vary: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 0.5, "opacity": 1.0}})).unwrap();
    app.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": vary})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    testing::on_a_mac(&app);
    app
}

fn chord() -> egui::Modifiers {
    egui::Modifiers { alt: true, ctrl: true, ..Default::default() }
}

/// The rows the readout asked for at `ev`, as (label, value) pairs.
fn readout(app: &mut PhotocraftApp, ev: ToolEvent) -> Vec<(String, String)> {
    crate::canvas::tool_event_response(app, ev, chord())
        .readout
        .map(|r| r.rows.into_iter().map(|(label, value)| (label.as_str().to_owned(), value)).collect())
        .unwrap_or_default()
}

/// One whole drag from the middle of the canvas, `dy` screen points down (up when negative).
fn drag_vertically(app: &mut PhotocraftApp, dy: f64) {
    readout(app, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    readout(app, ToolEvent::Move { x: 100.0, y: 50.0 + dy, pressure: 1.0 });
    readout(app, ToolEvent::Up { x: 100.0, y: 50.0 + dy });
}

/// Done when 1: with the preference on (its default) the third row, labelled Opacity, reads the
/// Tolerance: 30 % after Reset Tool, 70 % after Tolerance 70.
#[test]
fn the_opacity_row_reads_the_tolerance() {
    for tolerance in [30.0, 70.0] {
        let mut a = app(Tool::ColorReplacement, true);
        a.ui.tool_options.cr_tolerance = tolerance;
        let got = readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
        let want =
            vec![("Diameter:".to_owned(), "40 px".to_owned()), ("Hardness:".to_owned(), "50%".to_owned()), ("Opacity:".to_owned(), format!("{tolerance}%"))];
        assert_eq!(got, want, "Tolerance {tolerance}: the Opacity row shows it");
        readout(&mut a, ToolEvent::Up { x: 100.0, y: 50.0 });
    }
}

/// Done when 2: with the preference off the level row is the Tolerance, 0.25 % per screen point,
/// down raising it, clamped at 0 and 100; the hardness and the brush opacity stay.
#[test]
fn with_the_preference_off_vertical_movement_changes_the_tolerance() {
    let mut a = app(Tool::ColorReplacement, false);
    let got = readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    assert_eq!(got, vec![("Diameter:".to_owned(), "40 px".to_owned()), ("Opacity:".to_owned(), "30%".to_owned())], "two rows");
    let down = readout(&mut a, ToolEvent::Move { x: 100.0, y: 100.0, pressure: 1.0 });
    assert_eq!(down[1].1, "43%", "the row follows the drag");
    readout(&mut a, ToolEvent::Up { x: 100.0, y: 100.0 });
    assert_eq!(a.ui.tool_options.cr_tolerance, 43.0, "50 points down from 30");

    drag_vertically(&mut a, -100.0);
    assert_eq!(a.ui.tool_options.cr_tolerance, 18.0, "100 points up from 43");
    drag_vertically(&mut a, 400.0);
    assert_eq!(a.ui.tool_options.cr_tolerance, 100.0, "400 points down from 18 clamp at 100");
    drag_vertically(&mut a, -600.0);
    assert_eq!(a.ui.tool_options.cr_tolerance, 0.0, "600 points up from 100 clamp at 0");

    assert_eq!(a.session.tools.brush.hardness, 0.5, "the hardness stays");
    assert_eq!(a.session.tools.brush.opacity, 1.0, "the brush opacity stays");
}

/// Done when 3: with the preference on, vertical movement changes the hardness only.
#[test]
fn with_the_preference_on_vertical_movement_leaves_the_tolerance() {
    let mut a = app(Tool::ColorReplacement, true);
    drag_vertically(&mut a, 40.0);
    assert!(a.session.tools.brush.hardness > 0.5, "the hardness changed");
    assert_eq!(a.ui.tool_options.cr_tolerance, 30.0, "the Tolerance stays");
}

/// Done when 4: release keeps the new Tolerance, replaces no colour and adds no history state.
#[test]
fn release_keeps_the_tolerance_and_paints_nothing() {
    let mut a = app(Tool::ColorReplacement, false);
    // A red canvas and a green foreground, so a dab would show.
    a.run("file.new", json!({"width": 200, "height": 100, "background": "#ff0000"})).unwrap();
    a.run("tools.setColors", json!({"foreground": "#00ff00", "background": "#0000ff"})).unwrap();
    a.sync_views();
    let history = a.session.active().unwrap().history.entries().len();
    drag_vertically(&mut a, 50.0);

    assert_eq!(a.ui.tool_options.cr_tolerance, 43.0, "the new Tolerance stays");
    let st = a.session.active().unwrap();
    assert_eq!(st.history.entries().len(), history, "no history state");
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    assert_eq!(surface.pixel(100, 50), surface.pixel(0, 0), "no colour replaced");
}

/// Done when 4: other tools keep today's rows, and with the preference off their drag still
/// changes the brush opacity, not the Color Replacement Tolerance.
#[test]
fn other_tools_keep_the_brush_opacity() {
    let mut pencil = app(Tool::Pencil, true);
    let got = readout(&mut pencil, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    assert_eq!(got.len(), 2, "the Pencil keeps two rows");
    readout(&mut pencil, ToolEvent::Up { x: 100.0, y: 50.0 });

    let mut brush = app(Tool::Brush, false);
    drag_vertically(&mut brush, -50.0);
    assert!(brush.session.tools.brush.opacity < 1.0, "the brush opacity changed");
    assert_eq!(brush.ui.tool_options.cr_tolerance, 30.0, "the Tolerance did not");
}
