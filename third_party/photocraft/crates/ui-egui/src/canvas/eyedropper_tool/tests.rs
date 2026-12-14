use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

fn app(tool: Tool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300, "background": "transparent"})).unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [0, 0, 200, 300], "fill": "#ff0000"})).unwrap();
    app.run("shape.create", json!({"kind": "rect", "rect": [200, 0, 200, 300], "fill": "#00ff00"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("tools.setColors", json!({"foreground": [0.0, 0.0, 1.0, 1.0], "background": [1.0, 1.0, 1.0, 1.0]})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    app
}

/// Every drag pick applies, not only the release: the swatch follows the pointer.
#[test]
fn eyedropper_drag_updates_the_sampled_colour() {
    let mut app = app(Tool::Eyedropper);
    let none = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, none);
    assert_eq!(app.session.tools.foreground, [1.0, 0.0, 0.0, 1.0], "the press picked the red half");
    tool_event(&mut app, ToolEvent::Move { x: 300.0, y: 100.0, pressure: 1.0 }, none);
    assert_eq!(app.session.tools.foreground, [0.0, 1.0, 0.0, 1.0], "the drag picked the green half before the release");
    tool_event(&mut app, ToolEvent::Up { x: 300.0, y: 100.0 }, none);
    assert_eq!(app.session.tools.foreground, [0.0, 1.0, 0.0, 1.0]);
    // Alt picks the background, and leaves the foreground.
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, egui::Modifiers::ALT);
    tool_event(&mut app, ToolEvent::Up { x: 100.0, y: 100.0 }, egui::Modifiers::ALT);
    assert_eq!(app.session.tools.background, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(app.session.tools.foreground, [0.0, 1.0, 0.0, 1.0]);
}

/// Whether the frame the paint holds shows a sampling-ring band of `color`: an untextured fill, about the ring's
/// size, round `at`.
fn ring_band(paint: &egui::FullOutput, at: egui::Pos2, color: egui::Color32) -> bool {
    fn flatten<'a>(shape: &'a egui::Shape, out: &mut Vec<&'a egui::Shape>) {
        match shape {
            egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
            // egui replays an unchanged paint record as a chunk: an idle pass's ring can sit in one.
            egui::Shape::PaintChunk(chunk) => chunk.iter().for_each(|clipped| flatten(&clipped.shape, out)),
            _ => out.push(shape),
        }
    }
    let ring_sized = |r: egui::Rect| (150.0..260.0).contains(&r.width()) && r.expand(1.0).contains(at);
    paint.shapes.iter().any(|clipped| {
        let mut all = Vec::new();
        flatten(&clipped.shape, &mut all);
        all.iter().any(|s| match s {
            egui::Shape::Path(p) => p.fill == color && ring_sized(s.visual_bounding_rect()),
            egui::Shape::Mesh(m) => m.texture_id == egui::TextureId::default() && m.vertices.iter().any(|v| v.color == color) && ring_sized(m.calc_bounds()),
            _ => false,
        })
    })
}

/// The sampling ring stays while the button is held still: a pass with no pointer input paints it too, and the
/// release ends it (#17931).
#[test]
fn the_sampling_ring_stays_while_the_button_is_held_still() {
    let mut app = app(Tool::Eyedropper);
    let none = egui::Modifiers::NONE;
    tool_event(&mut app, ToolEvent::Down { x: 100.0, y: 100.0, pressure: 1.0 }, none);
    let at = crate::canvas::testing::to_screen(&app, [100.0, 100.0]);
    let red = egui::Color32::from_rgb(255, 0, 0);
    let idle_paint = |app: &mut PhotocraftApp| {
        app.canvas_tools.frames.as_mut().expect("the press ran frames").record_paint();
        crate::canvas::testing::frame(app);
        app.canvas_tools.frames.as_mut().and_then(|f| f.take_paint()).expect("the frame was recorded")
    };
    for pass in 0..3 {
        assert!(ring_band(&idle_paint(&mut app), at, red), "idle pass {pass} with the button held paints the ring");
    }
    tool_event(&mut app, ToolEvent::Up { x: 100.0, y: 100.0 }, none);
    assert!(!ring_band(&idle_paint(&mut app), at, red), "the release ends the ring");
}
