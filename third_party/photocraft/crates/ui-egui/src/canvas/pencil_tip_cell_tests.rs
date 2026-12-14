//! #21130: when the cursor of the Pencil, or the Eraser in Pencil or Block mode, hides the pointer for a pixel cell as
//! wide as the crosshair, the canvas draws the cell's outline where the pointer is, so something always shows.

use craft::behavior::{Cursor, PaintedCursor};
use egui::epaint::Shape;
use egui::{Modifiers, Pos2, Rect};
use egui_kittest::Harness;

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

fn flatten(shape: &Shape, out: &mut Vec<Shape>) {
    match shape {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| flatten(&clipped.shape, out)),
        s => out.push(s.clone()),
    }
}

/// The stroked, unfilled marks painted this frame that hold `at` and are no wider than `widest` points, each as the
/// points round it: a rect's four corners, a closed line's vertices, a circle's bounding box.
fn marks_around(h: &H, at: Pos2, widest: f32) -> Vec<Vec<Pos2>> {
    let mut all = Vec::new();
    for clipped in &h.output().shapes {
        flatten(&clipped.shape, &mut all);
    }
    let corners = |r: Rect| vec![r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()];
    all.iter()
        .filter_map(|shape| match shape {
            Shape::Rect(r) if r.stroke.width > 0.0 && r.fill.a() == 0 => Some(corners(r.rect)),
            Shape::Circle(c) if c.stroke.width > 0.0 && c.fill.a() == 0 => Some(corners(Rect::from_center_size(c.center, egui::Vec2::splat(c.radius * 2.0)))),
            Shape::Path(p) if p.closed && p.stroke.width > 0.0 && p.fill.a() == 0 => Some(p.points.clone()),
            _ => None,
        })
        .filter(|points| {
            let bounds = Rect::from_points(points);
            bounds.contains(at) && bounds.width() <= widest
        })
        .collect()
}

/// Hovers document point (100, 150) with `tool` in `eraser_mode` at `zoom`, the view turned `rotation` degrees, and a
/// `size` tip; returns the cursor the tool asked for and the outlines drawn around the pointer.
fn hovered_turned(tool: Tool, eraser_mode: &str, zoom: f32, size: f32, rotation: f32) -> (Cursor, Vec<Vec<Pos2>>) {
    hovered_in(tool, eraser_mode, zoom, size, rotation, false)
}

/// As [`hovered_turned`], with the view's pixel aspect correction at 2:1 when `anamorphic`.
fn hovered_in(tool: Tool, eraser_mode: &str, zoom: f32, size: f32, rotation: f32, anamorphic: bool) -> (Cursor, Vec<Vec<Pos2>>) {
    let mut h = harness(tool);
    if anamorphic {
        h.state_mut().ui.view.pixel_aspect_correction = true;
        h.state_mut().ui.view.pixel_aspect = "anamorphic2To1".into();
    }
    h.state_mut().ui.tool_options.eraser_mode = eraser_mode.into();
    h.state_mut().session.tools.brush.size = size;
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = zoom;
    v.center = [100.0, 150.0];
    v.rotation = rotation;
    v.clear_pending();
    h.run_steps(2);
    // After a move, so the pass is drawn fresh at the pointer.
    hover(&mut h, 99.0, 150.0, Modifiers::NONE);
    hover(&mut h, 100.0, 150.0, Modifiers::NONE);
    let cursor = h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone()).expect("the tool cursor over the canvas");
    let at = screen(&h, 100.0, 150.0);
    // The outline is no wider than the cell's own box on screen, turned or stretched as the view shows it, with the
    // outline's halo; the document's edge is far wider.
    let widest = cell_width(&h, tool) + HALO;
    (cursor, marks_around(&h, at, widest))
}

/// How far, in points, the outline's halo may reach past the cell's width in all.
const HALO: f32 = 8.0;

/// The screen width of the box round the cell `tool` fills at document point (100, 150), as `brush_cursor::cursor`
/// builds it: the Pencil's tip cell, or the Block's square that the zoom sizes, its corners through the view.
fn cell_width(h: &H, tool: Tool) -> f32 {
    let (size, block) = super::aliased(h.state(), tool).expect("a tool whose tip is a pixel cell");
    let square = if block { photocraft_engine::paint::block_square } else { photocraft_engine::paint::grid_square };
    let [x0, y0, x1, y1] = square(100.0, 150.0, size);
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|(x, y)| screen(h, x as f32, y as f32));
    Rect::from_points(&corners).width()
}

/// Hovers document point (100, 150) with `tool` in `eraser_mode` at `zoom` and a `size` tip; returns the cursor the
/// tool asked for and the outlines drawn around the pointer, each no wider than the cell with its halo.
fn hovered(tool: Tool, eraser_mode: &str, zoom: f32, size: f32) -> (Cursor, Vec<Rect>) {
    let (cursor, marks) = hovered_turned(tool, eraser_mode, zoom, size, 0.0);
    (cursor, marks.iter().map(|points| Rect::from_points(points)).collect())
}

/// At 100 % and zoomed in, for each tool whose tip is a pixel cell.
#[test]
fn a_hidden_pointer_shows_the_tip_cell_outline() {
    let cases =
        [(Tool::Pencil, "brush", 1.0, 40.0), (Tool::Pencil, "brush", 16.0, 3.0), (Tool::Eraser, "pencil", 1.0, 40.0), (Tool::Eraser, "block", 4.0, 1.0)];
    for (tool, mode, zoom, size) in cases {
        let (cursor, outlines) = hovered(tool, mode, zoom, size);
        assert_eq!(cursor, Cursor::Painted(PaintedCursor::Hidden), "{tool:?} {mode} at {zoom}x: a cell as wide as the crosshair hides the pointer");
        assert!(!outlines.is_empty(), "{tool:?} {mode} at {zoom}x, size {size}: the hidden pointer's place shows the tip cell's outline");
    }
}

/// In a view turned 45°, the outline follows the turned cell: a square's edges run along the cell's slanted edges, not
/// an upright box around it, and a disc is no wider than the cell.
#[test]
fn a_turned_view_outlines_the_turned_cell() {
    // A size 3 Pencil is a square cell; a size 40 one a disc.
    let (cursor, marks) = hovered_turned(Tool::Pencil, "brush", 16.0, 3.0, 45.0);
    assert_eq!(cursor, Cursor::Painted(PaintedCursor::Hidden), "a turned cell as wide as the crosshair still hides the pointer");
    assert!(!marks.is_empty(), "the hidden pointer's place shows the tip cell's outline");
    for points in &marks {
        let slanted = (0..points.len()).all(|i| {
            let edge = points[(i + 1) % points.len()] - points[i];
            edge.x.abs() > 1.0 && edge.y.abs() > 1.0
        });
        assert!(slanted, "every edge of the square cell's outline runs along the turned cell: {points:?}");
    }
    let (size, zoom) = (40.0, 1.0);
    let (cursor, marks) = hovered_turned(Tool::Pencil, "brush", zoom, size, 45.0);
    assert_eq!(cursor, Cursor::Painted(PaintedCursor::Hidden));
    assert!(!marks.is_empty(), "the hidden pointer's place shows the round tip cell's outline");
    for points in &marks {
        let width = Rect::from_points(points).width();
        // The halo reaches a few points past the cell; the upright box round the turned cell is √2 as wide.
        assert!(width <= size * zoom + HALO, "the disc's outline is no wider than the cell, {width} points");
    }
}

/// With 2:1 pixel aspect correction a round cell shows as an ellipse twice as wide as it is tall, and its outline follows
/// it rather than the circle round its bounding box.
#[test]
fn stretched_pixels_outline_the_stretched_disc() {
    let (cursor, marks) = hovered_in(Tool::Pencil, "brush", 1.0, 40.0, 0.0, true);
    assert_eq!(cursor, Cursor::Painted(PaintedCursor::Hidden));
    assert!(!marks.is_empty(), "the hidden pointer's place shows the round tip cell's outline");
    for points in &marks {
        let bounds = Rect::from_points(points);
        assert!(bounds.width() > bounds.height() * 1.5, "the disc's outline is stretched as the pixels are: {bounds:?}");
    }
}
