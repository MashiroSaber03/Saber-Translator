//! #17714: the Eyedropper's sampling ring draws while the button is held, as the reference application shows it: from
//! the press, following a drag, for Alt too, with the painting tools' Alt eyedropper as well; never for a Shift press
//! (a colour sampler) or a Ctrl press (Move), and not with the Eyedropper's Show Sampling Ring off. The helpers here
//! read the ring from the frame's paint, for the other ring test files too.

use egui::{Color32, Modifiers, Pos2, Rect};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::Tool;

const NONE: Modifiers = Modifiers::NONE;
const ALT: Modifiers = Modifiers { alt: true, ctrl: false, shift: false, mac_cmd: false, command: false };
const SHIFT: Modifiers = Modifiers { alt: false, ctrl: false, shift: true, mac_cmd: false, command: false };
/// Ctrl off a Mac, where the window host reports it as ⌘ as well.
const CTRL: Modifiers = Modifiers { alt: false, ctrl: true, shift: false, mac_cmd: false, command: true };
pub(super) const RED: Color32 = Color32::from_rgb(255, 0, 0);
pub(super) const GREEN: Color32 = Color32::from_rgb(0, 255, 0);
pub(super) const BLUE: Color32 = Color32::from_rgb(0, 0, 255);

/// A 400 × 300 document with a red left half and a green right half on two layers (the green one active), a blue
/// foreground and a white background, with `tool` chosen.
pub(super) fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 400, "height": 300, "background": "transparent"})).unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [0, 0, 200, 300], "fill": "#ff0000"})).unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [200, 0, 200, 300], "fill": "#00ff00"})).unwrap();
    app.run("tools.setColors", json!({"foreground": [0.0, 0.0, 1.0, 1.0], "background": [1.0, 1.0, 1.0, 1.0]})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    app
}

/// One untextured fill or stroke of ring size round the pointer that a frame painted.
#[derive(Debug)]
pub(super) struct Part {
    /// The opaque colours it paints.
    pub colors: Vec<Color32>,
    /// Its bounds on screen.
    pub bounds: Rect,
    /// It is a stroked line, not a fill.
    pub stroke: bool,
}

/// The parts of ring size round `at` in the next frame the app paints, with no new pointer input.
pub(super) fn ring_parts(app: &mut PhotocraftApp, at: Pos2) -> Vec<Part> {
    fn flatten<'a>(shape: &'a egui::Shape, out: &mut Vec<&'a egui::Shape>) {
        match shape {
            egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
            egui::Shape::PaintChunk(chunk) => chunk.iter().for_each(|clipped| flatten(&clipped.shape, out)),
            _ => out.push(shape),
        }
    }
    let Some(frames) = app.canvas_tools.frames.as_mut() else { return Vec::new() };
    frames.record_paint();
    testing::frame(app);
    let mut paint = app.canvas_tools.frames.as_mut().and_then(|f| f.take_paint()).expect("the frame was recorded");
    paint.textures_delta.clear();
    // Ring sized (a whole ring or a half), centred across the pointer: a layer outline of a similar size is not.
    let ring_sized =
        |r: Rect| (150.0..260.0).contains(&r.width()) && r.expand(2.0).contains(at) && (r.center().x - at.x).abs() < 3.0 && r.height() <= r.width() + 3.0;
    let mut parts = Vec::new();
    for clipped in &paint.shapes {
        let mut all = Vec::new();
        flatten(&clipped.shape, &mut all);
        for shape in all {
            let part = match shape {
                egui::Shape::Path(p) => {
                    let stroke = !p.stroke.is_empty();
                    let colors = if stroke { Vec::new() } else { vec![p.fill] };
                    Part { colors, bounds: shape.visual_bounding_rect(), stroke }
                }
                egui::Shape::LineSegment { .. } => Part { colors: Vec::new(), bounds: shape.visual_bounding_rect(), stroke: true },
                egui::Shape::Mesh(m) if m.texture_id == egui::TextureId::default() => {
                    let mut colors: Vec<Color32> = m.vertices.iter().map(|v| v.color).filter(|c| c.a() == 255).collect();
                    colors.dedup();
                    Part { colors, bounds: m.calc_bounds(), stroke: false }
                }
                _ => continue,
            };
            if ring_sized(part.bounds) {
                parts.push(part);
            }
        }
    }
    parts
}

/// Whether the next frame paints a ring round `at`.
pub(super) fn ring_shown(app: &mut PhotocraftApp, at: Pos2) -> bool {
    !ring_parts(app, at).is_empty()
}

/// Whether the next frame paints a ring round `at` with a band of `color`.
pub(super) fn ring_with(app: &mut PhotocraftApp, at: Pos2, color: Color32) -> bool {
    ring_parts(app, at).iter().any(|part| part.colors.contains(&color))
}

fn press(app: &mut PhotocraftApp, at: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: at[0], y: at[1], pressure: 1.0 }, mods);
}

fn drag(app: &mut PhotocraftApp, at: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Move { x: at[0], y: at[1], pressure: 1.0 }, mods);
}

fn release(app: &mut PhotocraftApp, at: [f64; 2], mods: Modifiers) {
    tool_event(app, ToolEvent::Up { x: at[0], y: at[1] }, mods);
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn the_ring_follows_a_drag_and_ends_on_release_without_a_history_step() {
    let mut app = app(Tool::Eyedropper);
    let before = steps(&app);
    press(&mut app, [100.0, 100.0], NONE);
    let start = testing::to_screen(&app, [100.0, 100.0]);
    assert!(ring_with(&mut app, start, RED), "a press with no movement shows the ring");
    drag(&mut app, [300.0, 120.0], NONE);
    let moved = testing::to_screen(&app, [300.0, 120.0]);
    let parts = ring_parts(&mut app, moved);
    assert!(parts.iter().any(|p| p.colors.contains(&GREEN)), "the ring follows the drag with the new pick: {parts:?}");
    assert!(parts.iter().all(|p| !p.bounds.expand(2.0).contains(start) || p.bounds.contains(moved)), "and leaves the press point");
    release(&mut app, [300.0, 120.0], NONE);
    let after = ring_parts(&mut app, moved);
    assert!(after.is_empty(), "the release ends the ring: {after:?}");
    assert_eq!(app.session.tools.foreground, [0.0, 1.0, 0.0, 1.0], "sampling as before: the drag's last pick");
    assert_eq!(steps(&app), before, "the ring adds no history step");
}

#[test]
fn escape_during_the_press_ends_the_ring() {
    let mut app = app(Tool::Eyedropper);
    press(&mut app, [100.0, 100.0], NONE);
    let at = testing::to_screen(&app, [100.0, 100.0]);
    assert!(ring_shown(&mut app, at));
    testing::key(&mut app, egui::Key::Escape, NONE);
    assert!(!ring_shown(&mut app, at), "a cancelled gesture shows no ring");
    release(&mut app, [100.0, 100.0], NONE);
}

#[test]
fn alt_press_shows_the_ring_and_picks_the_background() {
    let mut app = app(Tool::Eyedropper);
    press(&mut app, [100.0, 100.0], ALT);
    let at = testing::to_screen(&app, [100.0, 100.0]);
    assert!(ring_with(&mut app, at, RED), "Alt + press shows the ring too");
    release(&mut app, [100.0, 100.0], ALT);
    assert_eq!(app.session.tools.background, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(app.session.tools.foreground, [0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn shift_and_ctrl_presses_show_no_ring_and_keep_the_foreground() {
    for (mods, what) in [(SHIFT, "Shift places a colour sampler"), (CTRL, "Ctrl is Move")] {
        let mut app = app(Tool::Eyedropper);
        press(&mut app, [100.0, 100.0], mods);
        let at = testing::to_screen(&app, [100.0, 100.0]);
        assert!(!ring_shown(&mut app, at), "{what}: no ring");
        release(&mut app, [100.0, 100.0], mods);
        assert_eq!(app.session.tools.foreground, [0.0, 0.0, 1.0, 1.0], "{what}: the foreground stays");
    }
}

#[test]
fn the_eyedropper_option_governs_the_brush_alt_ring_too() {
    let mut app = app(Tool::Brush);
    press(&mut app, [100.0, 100.0], ALT);
    let at = testing::to_screen(&app, [100.0, 100.0]);
    assert!(ring_with(&mut app, at, RED), "Brush + Alt shows the same ring");
    release(&mut app, [100.0, 100.0], ALT);
    assert_eq!(app.session.tools.foreground, [1.0, 0.0, 0.0, 1.0], "and sets the foreground");

    app.ui.tool_options.eyedropper.show_ring = false;
    for tool in [Tool::Brush, Tool::Eyedropper] {
        app.run("tools.setColors", json!({"foreground": [0.0, 0.0, 1.0, 1.0]})).unwrap();
        app.ui.tool = tool;
        let mods = if tool == Tool::Brush { ALT } else { NONE };
        press(&mut app, [100.0, 100.0], mods);
        assert!(!ring_shown(&mut app, at), "{tool:?}: the Eyedropper's Show Sampling Ring off shows none");
        release(&mut app, [100.0, 100.0], mods);
        assert_eq!(app.session.tools.foreground, [1.0, 0.0, 0.0, 1.0], "{tool:?}: sampling stays");
    }
}
