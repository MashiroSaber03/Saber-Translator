//! Smart Guides › measuring outlines what it measures and dots the extensions to the selected layer's far edges
//! (#16860): ⌘ over another layer outlines that layer, ⌘ over empty canvas the canvas, an ⌥-drag both the original
//! and the copy; the extension lines run from the measured object's edge across the measuring line to the far edge
//! of the selected layer, in dots; a distance's label sits beside the line's middle.

use craft::behavior::CanvasView;
use craft::behavior::kurbo::Point;
use egui::{Color32, Modifiers, PointerButton, Pos2, Shape, vec2};
use egui_kittest::Harness;
use serde_json::json;

use super::{PhotocraftApp, Rect, Tool};
use crate::app::framework::BuildApp as _;

const A: Rect = Rect::new(100.0, 100.0, 300.0, 260.0);
const B: Rect = Rect::new(600.0, 400.0, 750.0, 520.0);
const CANVAS: Rect = Rect::new(0.0, 0.0, 1000.0, 800.0);
const COLOR: Color32 = Color32::from_rgb(0x0b, 0xd4, 0x31);

/// The spec's test document: A, C and B (selected, top) on a white 1000 × 800 Background, the Move tool, Smart Guides
/// on in the colour `COLOR`, shown at `zoom` around the canvas's centre.
fn harness(zoom: f32) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800, "background": "white"})).unwrap();
    for (name, x, y, width, height) in [("A", 100, 100, 200, 160), ("C", 400, 100, 100, 100), ("B", 600, 400, 150, 120)] {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.session.prefs.edit(|prefs| prefs.guides_grid_and_slices.smart_guide_color = "#0bd431".into());
    app.ui.tool = Tool::Move;
    app.ui.view.extras = true;
    app.ui.view.show.smart_guides = true;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(900.0, 700.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = zoom;
    v.center = [500.0, 400.0];
    v.clear_pending();
    h.run_steps(4);
    crate::canvas::testing::shown(h.state_mut());
    h
}

fn view(h: &Harness<'static, Box<PhotocraftApp>>) -> CanvasView {
    crate::canvas::testing::view(h.state()).unwrap()
}

/// The screen point of document point (x, y), which the canvas shows.
fn screen(h: &Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Pos2 {
    let view = view(h);
    let at = view.to_screen(Point::new(x, y));
    assert!(view.rect.expand(1.0).contains(at), "({x}, {y}) shows: {view:?}");
    at
}

/// What the overlay painted in `COLOR`: hairline rules, the dots of the dotted lines and the label fills.
#[derive(Default, Debug)]
struct Painted {
    rules: Vec<[Pos2; 2]>,
    dots: Vec<egui::Rect>,
    labels: Vec<egui::Rect>,
}

fn collect(shape: &Shape, out: &mut Painted) {
    match shape {
        Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, out)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| collect(&shape.shape, out)),
        Shape::LineSegment { points, stroke } if stroke.color == COLOR => out.rules.push(*points),
        // A label is a square fill with a notch at each corner, painted as bands that touch: they join into one.
        Shape::Rect(rect) if rect.fill == COLOR => match out.labels.iter_mut().find(|label| label.intersects(rect.rect)) {
            Some(label) => *label = label.union(rect.rect),
            None => out.labels.push(rect.rect),
        },
        Shape::Mesh(mesh) if !mesh.vertices.is_empty() && mesh.vertices.iter().all(|v| v.color == COLOR) => {
            out.dots.extend(mesh.vertices.chunks(4).map(|quad| egui::Rect::from_points(&quad.iter().map(|v| v.pos).collect::<Vec<_>>())));
        }
        _ => {}
    }
}

fn painted(h: &Harness<'static, Box<PhotocraftApp>>) -> Painted {
    let mut out = Painted::default();
    for shape in &h.output().shapes {
        collect(&shape.shape, &mut out);
    }
    // A label's fill is several square-cornered rects that leave its corners out (#19847): a label is the union of the
    // fill rects that touch.
    let mut labels: Vec<egui::Rect> = Vec::new();
    for part in out.labels {
        match labels.iter_mut().find(|label| label.expand(0.01).intersects(part)) {
            Some(label) => *label = label.union(part),
            None => labels.push(part),
        }
    }
    out.labels = labels;
    out
}

/// Rests the pointer on document point (x, y) with ⌘ held and no button down.
fn command_hover(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Painted {
    let at = screen(h, x, y);
    h.event(egui::Event::ModifiersChanged(Modifiers::COMMAND));
    h.event(egui::Event::PointerMoved(at));
    h.run_steps(3);
    painted(h)
}

/// The centre of the physical pixel a coordinate (points) falls in, at 1 point per pixel.
fn pixel_centre(v: f32) -> f32 {
    v.floor() + 0.5
}

/// Whether `rules` holds a level rule on the pixel row of `y` running at least from `x0` to `x1`, or an upright one on
/// the pixel column of `x` from `y0` to `y1`.
fn has_level(rules: &[[Pos2; 2]], y: f32, x0: f32, x1: f32) -> bool {
    rules.iter().any(|[a, b]| (a.y - b.y).abs() < 1e-3 && (a.y - pixel_centre(y)).abs() < 1e-3 && a.x.min(b.x) <= x0 + 0.5 && a.x.max(b.x) >= x1)
}

fn has_upright(rules: &[[Pos2; 2]], x: f32, y0: f32, y1: f32) -> bool {
    rules.iter().any(|[a, b]| (a.x - b.x).abs() < 1e-3 && (a.x - pixel_centre(x)).abs() < 1e-3 && a.y.min(b.y) <= y0 + 0.5 && a.y.max(b.y) >= y1)
}

/// The outline of document box `r`: a rule on the pixels each edge's coordinate falls in, closed at the corners.
fn outlined(h: &Harness<'static, Box<PhotocraftApp>>, rules: &[[Pos2; 2]], r: Rect) -> bool {
    let (p0, p1) = (screen(h, r.x0, r.y0), screen(h, r.x1, r.y1));
    has_level(rules, p0.y, p0.x, p1.x + 1.0)
        && has_level(rules, p1.y, p0.x, p1.x + 1.0)
        && has_upright(rules, p0.x, p0.y, p1.y + 1.0)
        && has_upright(rules, p1.x, p0.y, p1.y + 1.0)
}

#[test]
fn command_over_a_layer_outlines_it_and_dots_its_edges_to_the_selected_layers_far_edges() {
    let mut h = harness(0.5);
    assert_eq!(h.ctx.pixels_per_point(), 1.0);
    let out = command_hover(&mut h, 200.0, 180.0);
    assert!(outlined(&h, &out.rules, A), "A is outlined: {:?}", out.rules);
    assert!(!outlined(&h, &out.rules, CANVAS), "only what is measured: {:?}", out.rules);

    // A's right edge x=300 dotted down from A's bottom (y 260) past the measuring line (y 460) to B's bottom (y 520);
    // A's bottom edge y=260 dotted right from A's right (x 300) past the line (x 675) to B's right (x 750).
    let (right, bottom) = (screen(&h, 300.0, 260.0), screen(&h, 750.0, 520.0));
    let column: Vec<_> = out.dots.iter().filter(|d| d.center().x.floor() == right.x.floor() && d.top() >= right.y).map(|d| (d.top(), d.bottom())).collect();
    let row: Vec<_> = out.dots.iter().filter(|d| d.center().y.floor() == right.y.floor() && d.left() >= right.x).map(|d| (d.left(), d.right())).collect();
    assert!(out.dots.iter().all(|dot| dot.width() == 1.0 && dot.height() == 1.0), "one-pixel dots: {:?}", out.dots);
    for (mut dots, line, far) in [(column, screen(&h, 0.0, 460.0).y, bottom.y), (row, screen(&h, 675.0, 0.0).x, bottom.x)] {
        dots.sort_by(|a, b| a.0.total_cmp(&b.0));
        let reach = dots.last().map_or(f32::MIN, |dot| dot.1);
        assert!(reach > line + 2.0 && reach >= far - 2.0 && reach <= far + 1.0, "the dots run past the line to the far edge {far}: {dots:?}");
        // One pixel on, one pixel off.
        assert!(dots.len() > 50 && dots.windows(2).all(|pair| pair[1].0 - pair[0].0 == 2.0), "{dots:?}");
    }
    assert_eq!(h.state().session.active().unwrap().doc.layers.len(), 4, "only an overlay");
}

#[test]
fn command_over_empty_canvas_outlines_the_canvas() {
    let mut h = harness(0.5);
    let out = command_hover(&mut h, 300.0, 600.0);
    assert!(outlined(&h, &out.rules, CANVAS), "the canvas is outlined: {:?}", out.rules);
    assert!(!outlined(&h, &out.rules, A));
    assert_eq!(out.labels.len(), 4, "the four distances to the canvas edges stay: {:?}", out.labels);
}

#[test]
fn a_distance_label_sits_beside_the_middle_of_its_line() {
    let mut h = harness(1.0);
    let out = command_hover(&mut h, 300.0, 600.0);
    // B's left midpoint (600,460) to the canvas's left edge: a level line, middle x 300. B's top midpoint (675,400) to
    // the canvas's top edge: an upright line at x 675, middle y 200.
    let (level_middle, upright_middle) = (screen(&h, 300.0, 460.0), screen(&h, 675.0, 200.0));
    let near =
        |p: Pos2| out.labels.iter().copied().filter(|l| (l.center().y - p.y).abs() < 12.0 && l.left() > p.x && l.left() < p.x + 20.0).collect::<Vec<_>>();
    let ([level], [upright]) = (&near(level_middle)[..], &near(upright_middle)[..]) else { panic!("{:?}", out.labels) };
    for (label, middle) in [(level, level_middle), (upright, upright_middle)] {
        // Reference at 100 %: 19 px tall, centred on the line's pixel row, its left edge 9 px right of the middle's.
        let row = middle.y.floor();
        assert_eq!((row - label.top(), label.bottom() - row - 1.0), (9.0, 9.0), "centred on the row: {label:?}");
        assert_eq!(label.left() - middle.x.floor(), 9.0, "beside the middle: {label:?}");
    }
}

#[test]
fn an_alt_drag_outlines_the_original_and_the_copy() {
    let mut h = harness(1.0);
    let (from, to) = (screen(&h, 675.0, 460.0), screen(&h, 500.0, 460.0));
    h.event(egui::Event::ModifiersChanged(Modifiers::ALT));
    h.event(egui::Event::PointerMoved(from));
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::ALT });
    h.run_steps(1);
    for i in 1..=8 {
        h.event(egui::Event::PointerMoved(from.lerp(to, i as f32 / 8.0)));
        h.run_steps(1);
    }
    h.run_steps(2);
    let out = painted(&h);
    let copy = Rect::new(425.0, 400.0, 575.0, 520.0);
    assert!(outlined(&h, &out.rules, copy) && outlined(&h, &out.rules, B), "the copy and the original are outlined: {:?}", out.rules);
    assert!(!out.labels.is_empty(), "the gap is measured");
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::ALT });
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
    let out = painted(&h);
    assert!(!outlined(&h, &out.rules, copy) && !outlined(&h, &out.rules, B), "the outlines go with the drag: {:?}", out.rules);
}

#[test]
fn smart_guides_off_draw_no_outline_nor_dots() {
    let mut h = harness(0.5);
    h.state_mut().ui.view.show.smart_guides = false;
    let out = command_hover(&mut h, 200.0, 180.0);
    assert!(out.rules.is_empty() && out.dots.is_empty() && out.labels.is_empty(), "{out:?}");
}
