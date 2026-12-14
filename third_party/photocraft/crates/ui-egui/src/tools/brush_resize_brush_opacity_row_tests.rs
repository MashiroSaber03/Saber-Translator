//! #16792: the Brush's Ctrl+Alt+drag (Alt+right-drag) readout has a third row, Opacity, after
//! Diameter and Hardness, as the reference application does. The row reads the brush's current
//! opacity in whole percents and the drag never changes it. With "Vary Round Brush Hardness on HUD"
//! off the level row is already Opacity, so the readout keeps its two rows.

use serde_json::json;

use super::*;

use crate::canvas::{ToolEvent, testing};

/// A 200 x 100 white document at 100 % zoom with the Brush active and a 40 px, 50 % hard brush of
/// `opacity`. The window is made a Mac's: off macOS the host reports Ctrl as the command key, and
/// the Ctrl+Alt chord needs Ctrl its own key.
fn brush(opacity: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
    app.run("tools.setBrush", json!({"brush": {"size": 40, "hardness": 0.5, "opacity": opacity}})).unwrap();
    app.ui.tool = Tool::Brush;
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

fn labels(rows: &[(String, String)]) -> Vec<&str> {
    rows.iter().map(|(label, _)| label.as_str()).collect()
}

/// Done when 1 and 2: three rows in the order Diameter, Hardness, Opacity; the last reads the
/// brush's opacity in whole percents, and a drag changes the diameter and the hardness but neither
/// that row nor the brush's opacity.
#[test]
fn the_brush_readout_has_a_third_row_with_the_current_opacity() {
    for opacity in [1.0_f32, 0.426] {
        let mut a = brush(opacity);
        let shown = format!("{}%", (opacity * 100.0).round());
        let first = readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
        assert_eq!(labels(&first), ["Diameter:", "Hardness:", "Opacity:"], "opacity {opacity}: three rows, in the reference's order");
        assert_eq!(first[2].1, shown, "opacity {opacity}: the third row is the brush's opacity");

        // A movement right, then one down: the Brush judges each movement on its own (#17614).
        readout(&mut a, ToolEvent::Move { x: 130.0, y: 50.0, pressure: 1.0 });
        let dragged = readout(&mut a, ToolEvent::Move { x: 130.0, y: 70.0, pressure: 1.0 });
        assert_eq!(labels(&dragged), labels(&first), "opacity {opacity}: the same rows through the drag");
        assert_ne!(dragged[0].1, first[0].1, "opacity {opacity}: the diameter followed the drag");
        assert_ne!(dragged[1].1, first[1].1, "opacity {opacity}: the hardness followed the drag");
        assert_eq!(dragged[2].1, shown, "opacity {opacity}: the opacity row did not");
        readout(&mut a, ToolEvent::Up { x: 130.0, y: 70.0 });
        assert_eq!(a.session.tools.brush.opacity, opacity, "opacity {opacity}: the brush's opacity stayed");
    }
}

/// Done when 3: with the preference off the level row is already Opacity, and no second one repeats it.
#[test]
fn with_vary_hardness_off_the_brush_keeps_two_rows() {
    let mut a = brush(0.4);
    a.run("prefs.set", json!({"path": "tools.varyRoundBrushHardnessOnHud", "value": false})).unwrap();
    let got = readout(&mut a, ToolEvent::Down { x: 100.0, y: 50.0, pressure: 1.0 });
    assert_eq!(labels(&got), ["Diameter:", "Opacity:"], "two rows, the level row Opacity");
    readout(&mut a, ToolEvent::Up { x: 100.0, y: 50.0 });
}
