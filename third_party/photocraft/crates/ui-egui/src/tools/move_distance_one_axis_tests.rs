//! Smart Guides › measuring to a layer beside the selected one on one axis only (#19835): ⌘ over a layer above the
//! selected one whose x range lies inside the selected layer's draws only the gap between them, no like-edge
//! distances across the shared range; the hovered layer's left edge is dotted down to the selected layer's far edge and
//! its near edge dotted back to the selected layer's left edge.

use craft::behavior::CanvasView;
use craft::behavior::kurbo::Point;
use egui::{Color32, Modifiers, Pos2, Shape, vec2};
use egui_kittest::Harness;
use serde_json::json;

use super::{PhotocraftApp, Tool};
use crate::app::framework::BuildApp as _;

const COLOR: Color32 = Color32::from_rgb(0x0b, 0xd4, 0x31);

/// The spec's test document: B (selected) and F above it, F's x range inside B's, on a white 1000 × 800 Background;
/// the Move tool, Smart Guides on in `COLOR`, at 50 % around the canvas's centre.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800, "background": "white"})).unwrap();
    for (name, x, y, width, height) in [("F", 650, 150, 50, 100), ("B", 600, 400, 150, 120)] {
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
    v.zoom = 0.5;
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
        Shape::Rect(rect) if rect.fill == COLOR => out.labels.push(rect.rect),
        Shape::Mesh(mesh) if !mesh.vertices.is_empty() && mesh.vertices.iter().all(|v| v.color == COLOR) => {
            out.dots.extend(mesh.vertices.chunks(4).map(|quad| egui::Rect::from_points(&quad.iter().map(|v| v.pos).collect::<Vec<_>>())));
        }
        _ => {}
    }
}

/// Rests the pointer on document point (x, y) with ⌘ held and no button down, and collects what was painted.
fn command_hover(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Painted {
    let at = screen(h, x, y);
    h.event(egui::Event::ModifiersChanged(Modifiers::COMMAND));
    h.event(egui::Event::PointerMoved(at));
    h.run_steps(3);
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

/// The span the dots on the screen column (`upright`) or row of `at` cover, from `from` on: (first, last).
fn dotted(dots: &[egui::Rect], upright: bool, at: f32, from: f32, to: f32) -> Option<(f32, f32)> {
    let on = |d: &&egui::Rect| if upright { d.center().x.floor() == at.floor() } else { d.center().y.floor() == at.floor() };
    let along = |d: &egui::Rect| if upright { (d.top(), d.bottom()) } else { (d.left(), d.right()) };
    let (lo, hi) = (from.min(to) - 1.0, from.max(to) + 1.0);
    let spans: Vec<_> = dots.iter().filter(on).map(along).filter(|(a, b)| *a >= lo && *b <= hi).collect();
    (spans.len() > 10).then(|| (spans.iter().map(|s| s.0).fold(f32::MAX, f32::min), spans.iter().map(|s| s.1).fold(f32::MIN, f32::max)))
}

#[test]
fn command_over_a_narrower_layer_above_measures_only_the_gap() {
    let mut h = harness();
    let out = command_hover(&mut h, 675.0, 200.0);

    // One distance: the gap from B's top (y 400) up to F's bottom (y 250), upright through x 675.
    assert_eq!(out.labels.len(), 1, "one measuring line: {:?}", out.labels);
    let (top, bottom) = (screen(&h, 675.0, 250.0), screen(&h, 675.0, 400.0));
    let label = out.labels[0];
    assert!(label.center().y > top.y && label.center().y < bottom.y, "the label sits beside the gap: {label:?}");
    let level = |y: f64| out.rules.iter().any(|[a, b]| (a.y - b.y).abs() < 1e-3 && (a.y - screen(&h, 0.0, y).y).abs() <= 1.0 && (a.x - b.x).abs() > 4.0);
    assert!(!level(460.0), "no like-edge distances through B's middle: {:?}", out.rules);

    // F's left edge x=650 dotted from F's bottom down to B's bottom (y 520); F's bottom y=250 dotted left to B's left
    // edge (x 600). Nothing along F's right edge.
    let (f_corner, b_far, b_left) = (screen(&h, 650.0, 250.0), screen(&h, 650.0, 520.0), screen(&h, 600.0, 250.0));
    let down = dotted(&out.dots, true, f_corner.x, f_corner.y, b_far.y).expect("F's left edge is dotted down");
    assert!(down.0 <= f_corner.y + 2.0 && down.1 >= b_far.y - 2.0, "from F's bottom to B's far edge: {down:?}");
    let left = dotted(&out.dots, false, f_corner.y, b_left.x, f_corner.x).expect("F's bottom edge is dotted left");
    assert!(left.0 <= b_left.x + 2.0 && left.1 >= f_corner.x - 2.0, "from F's left to B's left edge: {left:?}");
    let right_edge = screen(&h, 700.0, 250.0);
    assert!(dotted(&out.dots, true, right_edge.x, right_edge.y + 2.0, b_far.y).is_none(), "F's right edge is not dotted");
    assert_eq!(h.state().session.active().unwrap().doc.layers.len(), 3, "only an overlay");
}
