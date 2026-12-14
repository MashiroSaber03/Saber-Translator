//! #18053: the Background Eraser's Ctrl+Alt+drag (Alt+right-drag) readout has a third row,
//! "Opacity : 50 %", after Diameter and Hardness, as the reference application does. The tool has
//! no opacity: the row reads its Tolerance, at every value, and the drag never changes it. The
//! gesture still changes only the diameter and the hardness, erases nothing and adds no history
//! state.

use serde_json::json;

use super::*;

use crate::canvas::{ToolEvent, testing};

/// A 200 x 100 white document at 100 % zoom with `tool` active and a 40 px, `hardness`, 100 % opaque
/// brush. The window is made a Mac's: off macOS the host reports Ctrl as the command key, and the
/// Ctrl+Alt chord needs Ctrl its own key.
fn app(tool: Tool, hardness: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": hardness, "opacity": 1.0}})).unwrap();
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

fn values(rows: &[(String, String)]) -> Vec<&str> {
    rows.iter().map(|(_, value)| value.as_str()).collect()
}

/// Done when 1: after Reset Tool's brush, three rows in the order Diameter, Hardness, Opacity, and
/// the Opacity row reads the Tolerance, 50 % after Reset Tool.
#[test]
fn the_background_eraser_readout_has_a_third_opacity_row() {
    let mut a = app(Tool::BackgroundEraser, 1.0);
    let got = readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    assert_eq!(
        got,
        vec![("Diameter:".to_owned(), "40 px".to_owned()), ("Hardness:".to_owned(), "100%".to_owned()), ("Opacity:".to_owned(), "50%".to_owned()),],
        "three rows, in the reference's order"
    );
    readout(&mut a, ToolEvent::Up { x: 100.0, y: 50.0 });
}

/// Done when 2: horizontal and vertical movement leave the Opacity row on the Tolerance, the
/// diameter and the hardness following their own axes.
#[test]
fn the_opacity_row_stays_on_the_tolerance_through_the_drag() {
    let mut a = app(Tool::BackgroundEraser, 0.5);
    readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    let right = readout(&mut a, ToolEvent::Move { x: 130.0, y: 50.0, pressure: 1.0 });
    assert_eq!(values(&right), vec!["100 px", "50%", "50%"], "rightward: a wider tip, the same rows");
    // 400 screen points take the hardness from 0 % to 100 %, so 20 points down add 5 %.
    let down = readout(&mut a, ToolEvent::Move { x: 130.0, y: 70.0, pressure: 1.0 });
    assert_eq!(values(&down), vec!["100 px", "55%", "50%"], "downward: a softer tip, the opacity row unchanged");
    let up = readout(&mut a, ToolEvent::Move { x: 130.0, y: 30.0, pressure: 1.0 });
    assert_eq!(values(&up), vec!["100 px", "45%", "50%"], "upward: harder, the opacity row unchanged");
    readout(&mut a, ToolEvent::Up { x: 130.0, y: 30.0 });
}

/// Done when 3: the row reads the Tolerance at every value, 0 and 100 % included, as measured in
/// the reference application, and a drag leaves it there.
#[test]
fn the_opacity_row_follows_the_tolerance() {
    for (tolerance, shown) in [(0.0, "0%"), (20.0, "20%"), (37.0, "37%"), (80.0, "80%"), (100.0, "100%")] {
        let mut a = app(Tool::BackgroundEraser, 1.0);
        a.ui.tool_options.bg_tolerance = tolerance;
        let got = readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
        assert_eq!(values(&got), vec!["40 px", "100%", shown], "Tolerance {tolerance} %: the row reads it");
        let drag = readout(&mut a, ToolEvent::Move { x: 130.0, y: 50.0, pressure: 1.0 });
        assert_eq!(values(&drag), vec!["100 px", "100%", shown], "Tolerance {tolerance} %: the drag leaves it there");
        readout(&mut a, ToolEvent::Up { x: 130.0, y: 50.0 });
    }
}

/// Done when 2: the gesture changes only the diameter and the hardness, erases nothing and adds no
/// history state.
#[test]
fn the_gesture_erases_nothing_and_adds_no_history_state() {
    let mut a = app(Tool::BackgroundEraser, 0.5);
    let history = a.session.active().unwrap().history.entries().len();
    readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    readout(&mut a, ToolEvent::Move { x: 130.0, y: 70.0, pressure: 1.0 });
    readout(&mut a, ToolEvent::Up { x: 130.0, y: 70.0 });

    assert_ne!(a.session.tools.brush.size, 40.0, "the diameter changed");
    assert!(a.session.tools.brush.hardness > 0.5, "the hardness changed");
    assert_eq!(a.session.tools.brush.opacity, 1.0, "the brush's own opacity did not");
    let st = a.session.active().unwrap();
    assert_eq!(st.history.entries().len(), history, "no history state");
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    assert_eq!(surface.pixel(100, 50)[3], 1.0, "the canvas was not erased");
}

/// Done when 1: every other painting tool keeps the framework's two rows, and with "Vary Round
/// Brush Hardness on HUD" off the Background Eraser's second row is already Opacity, so no third row
/// repeats it.
#[test]
fn only_the_background_eraser_with_the_hardness_row_gets_the_third_row() {
    let mut pencil = app(Tool::Pencil, 1.0);
    let got = readout(&mut pencil, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    assert_eq!(values(&got), vec!["40 px", "100%"], "the Pencil keeps two rows");
    readout(&mut pencil, ToolEvent::Up { x: 100.0, y: 50.0 });

    let mut eraser = app(Tool::BackgroundEraser, 1.0);
    eraser.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": false})).unwrap();
    let got = readout(&mut eraser, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    assert_eq!(values(&got), vec!["40 px", "100%"], "the level row is Opacity, and there is no second one");
    readout(&mut eraser, ToolEvent::Up { x: 100.0, y: 50.0 });
}
