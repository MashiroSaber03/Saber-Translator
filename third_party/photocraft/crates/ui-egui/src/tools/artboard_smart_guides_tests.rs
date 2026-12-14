//! #19826: the Artboard tool's smart guides in the app, on the issue's document (1000 x 800, "Artboard 1" at 100,100
//! to 400,400, Snap and Smart Guides on). Drawing a second board beside it and moving that board report the snap lines
//! of the edges and centre they share with Artboard 1 to the tool host, which draws them; snapping stays as it was.

use super::*;
use crate::canvas::{ToolEvent, tool_event, tool_event_response};
use craft::behavior::Axis;
use craft::behavior::geometry::SnapLine;

const BOARD_1: [f64; 4] = [100.0, 100.0, 400.0, 400.0];

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800})).unwrap();
    // The view fits the document, so every point these tests press lands on the canvas.
    app.sync_views();
    app.ui.extras.snap = true;
    app.ui.view.show.smart_guides = true;
    app.ui.tool = Tool::Artboard;
    let m = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: BOARD_1[0], y: BOARD_1[1], pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 250.0, y: 250.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: BOARD_1[2], y: BOARD_1[3], pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Up { x: BOARD_1[2], y: BOARD_1[3] }, m);
    assert_eq!(boards(&app).len(), 1, "Artboard 1 drawn");
    app
}

fn boards(app: &PhotocraftApp) -> Vec<photocraft_geom::Rect> {
    app.session.active().unwrap().doc.artboards().iter().map(|b| b.2.rect).collect()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// A press at `from` and moves through `path`, the button left down: the last move's snap lines.
fn hold_drag(app: &mut PhotocraftApp, from: [f64; 2], path: &[[f64; 2]]) -> Vec<SnapLine> {
    let m = egui::Modifiers::NONE;
    tool_event(app, ToolEvent::Down { x: from[0], y: from[1], pressure: 1.0 }, m);
    let mut lines = Vec::new();
    for to in path {
        lines = tool_event_response(app, ToolEvent::Move { x: to[0], y: to[1], pressure: 1.0 }, m).snapped;
    }
    lines
}

fn release(app: &mut PhotocraftApp, at: [f64; 2]) {
    tool_event(app, ToolEvent::Up { x: at[0], y: at[1] }, egui::Modifiers::NONE);
}

/// The y of every horizontal line (they line up y).
fn rows(lines: &[SnapLine]) -> Vec<f64> {
    lines.iter().filter(|line| line.along == Axis::X).map(|line| line.position).collect()
}

fn has_row(lines: &[SnapLine], y: f64) -> bool {
    rows(lines).iter().any(|at| (at - y).abs() < 1e-6)
}

/// The issue's draw, 4 px inside Artboard 1's top and bottom: the lines of the shared top, bottom and centre show
/// while the button is down, and the board lands with both y snapped, in one New Artboard step.
#[test]
fn drawing_a_board_beside_another_shows_the_lines_they_share() {
    let mut app = app();
    let before = steps(&app);
    let lines = hold_drag(&mut app, [599.0, 104.0], &[[700.0, 250.0], [799.0, 396.0]]);
    for y in [BOARD_1[1], BOARD_1[3], (BOARD_1[1] + BOARD_1[3]) / 2.0] {
        assert!(has_row(&lines, y), "a line at y={y}: {lines:?}");
    }
    release(&mut app, [799.0, 396.0]);
    let drawn = *boards(&app).last().unwrap();
    assert_eq!((f64::from(drawn.y0), f64::from(drawn.y1)), (BOARD_1[1], BOARD_1[3]), "both y snapped to Artboard 1's");
    assert_eq!(steps(&app), before + 1);
}

/// Moving the second board by its body and back to 4 px below where it was: it snaps back with no step, and the lines
/// it shares with Artboard 1 reach the host from the overlay while it moves.
#[test]
fn moving_a_board_shows_the_lines_it_shares() {
    let mut app = app();
    let m = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 599.0, y: 100.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 700.0, y: 250.0, pressure: 1.0 }, m);
    tool_event(&mut app, ToolEvent::Move { x: 799.0, y: 400.0, pressure: 1.0 }, m);
    release(&mut app, [799.0, 400.0]);
    let second = *boards(&app).last().unwrap();
    let before = steps(&app);
    // The board has no content, so it moves by its name label, just above its top-left corner (#19827).
    let zoom = crate::canvas::testing::view(&app).expect("the canvas was shown").zoom;
    let label = [f64::from(second.x0) + 8.0 / zoom, f64::from(second.y0) - 10.0 / zoom];
    let lines = hold_drag(&mut app, label, &[[label[0], label[1] + 30.0], [label[0], label[1] + 4.0]]);
    for y in [BOARD_1[1], BOARD_1[3], (BOARD_1[1] + BOARD_1[3]) / 2.0] {
        assert!(has_row(&lines, y), "a line at y={y}: {lines:?}");
    }
    release(&mut app, [label[0], label[1] + 4.0]);
    assert_eq!(*boards(&app).last().unwrap(), second, "the board snapped back to where it was");
    assert_eq!(steps(&app), before, "a move back to the start adds no step");
}
