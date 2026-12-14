//! Smart Guides › measuring to the canvas (#19848): with the Move tool and ⌘ held over empty canvas, each measuring line
//! that runs to a canvas edge ends there in an open arrowhead in the Smart Guides colour, its tip on the edge, the
//! same size on screen at every zoom. Distances to another layer and an ⌥-drag's distance keep their end caps.

use craft::behavior::kurbo::Point;
use egui::{Color32, Modifiers, PointerButton, Pos2, Shape, Vec2, vec2};
use egui_kittest::Harness;
use serde_json::json;

use super::{PhotocraftApp, Tool};
use crate::app::framework::BuildApp as _;

const COLOR: Color32 = Color32::from_rgb(0x0b, 0xd4, 0x31);

/// The issue's test document: A, C and B (selected, top) on a white 1000 × 800 Background, the Move tool, Smart Guides
/// on in the colour `COLOR`, shown at `zoom` around the canvas's centre.
fn harness(zoom: f32) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800, "background": "white"})).unwrap();
    for (name, x, y, width, height) in [("A", 100, 50, 200, 100), ("C", 120, 250, 100, 60), ("B", 600, 400, 150, 120)] {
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

/// The screen point of document point (x, y), which the canvas shows.
fn screen(h: &Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Pos2 {
    let view = crate::canvas::testing::view(h.state()).unwrap();
    let at = view.to_screen(Point::new(x, y));
    assert!(view.rect.expand(1.0).contains(at), "({x}, {y}) shows: {view:?}");
    at
}

fn collect(shape: &Shape, segments: &mut Vec<[Pos2; 2]>) {
    match shape {
        Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, segments)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| collect(&shape.shape, segments)),
        Shape::LineSegment { points, stroke } if stroke.color == COLOR => segments.push(*points),
        _ => {}
    }
}

fn segments(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<[Pos2; 2]> {
    let mut segments = Vec::new();
    for shape in &h.output().shapes {
        collect(&shape.shape, &mut segments);
    }
    segments
}

/// Slanted strokes are arrowheads; rules, caps and outlines run level or upright.
fn legs(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<[Pos2; 2]> {
    segments(h).into_iter().filter(|[a, b]| (*b - *a).abs().min_elem() > 0.5).collect()
}

/// A horizontal measure spans the two endpoints and has a short vertical cap at each.
fn assert_horizontal_measure(h: &Harness<'static, Box<PhotocraftApp>>, from: Pos2, to: Pos2) {
    let rules = segments(h);
    let near = |a: f32, b: f32| (a - b).abs() <= 1.0;
    let line = rules.iter().find(|[a, b]| near(a.y, from.y) && near(b.y, from.y) && near(a.x.min(b.x), from.x) && near(a.x.max(b.x), to.x));
    let Some([left, right]) = line else { panic!("missing measuring line from {from:?} to {to:?}: {rules:?}") };
    let line_y = (left.y + right.y) * 0.5;
    for end in [from, to] {
        let cap = rules.iter().any(|[a, b]| {
            let (top, bottom) = (a.y.min(b.y), a.y.max(b.y));
            // Compact caps are two points tall. Pixel alignment can put the line
            // half a point away from the center of a cap.
            near(a.x, end.x) && near(b.x, end.x) && (1.99..=12.0).contains(&(bottom - top)) && ((top + bottom) * 0.5 - line_y).abs() <= 0.51
        });
        // The long box outlines must not count as caps, even when they share the same column.
        assert!(cap, "missing end cap at {end:?}: {rules:?}");
    }
}

/// Rests the pointer on document point (x, y) with ⌘ held and no button down; the arrowhead legs painted then.
fn command_hover(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Vec<[Pos2; 2]> {
    let at = screen(h, x, y);
    h.event(egui::Event::ModifiersChanged(Modifiers::COMMAND));
    h.event(egui::Event::PointerMoved(at));
    h.run_steps(3);
    legs(h)
}

/// The two legs from `tip` among `legs`, each as the step from the tip to its open end.
fn head_at(legs: &[[Pos2; 2]], tip: Pos2) -> Vec<Vec2> {
    legs.iter()
        .filter_map(|[a, b]| {
            if a.distance(tip) <= 1.0 {
                Some(*b - *a)
            } else if b.distance(tip) <= 1.0 {
                Some(*a - *b)
            } else {
                None
            }
        })
        .collect()
}

#[test]
fn each_distance_to_the_canvas_ends_at_the_edge_in_an_open_arrowhead_of_one_size_at_every_zoom() {
    let mut sizes = Vec::new();
    for zoom in [0.5, 0.5996, 0.65] {
        let mut h = harness(zoom);
        let legs = command_hover(&mut h, 300.0, 600.0);
        assert_eq!(legs.len(), 8, "two legs at each of the four canvas edges at {zoom}: {legs:?}");
        // B (600,400 to 750,520) measures to the canvas through its middle: level lines along y 460, upright ones down
        // x 675. Each head's tip is on the edge and it opens back into the canvas, one leg each side of the line.
        for (edge, into) in
            [((0.0, 460.0), vec2(1.0, 0.0)), ((1000.0, 460.0), vec2(-1.0, 0.0)), ((675.0, 0.0), vec2(0.0, 1.0)), ((675.0, 800.0), vec2(0.0, -1.0))]
        {
            let tip = screen(&h, edge.0, edge.1);
            let head = head_at(&legs, tip);
            let [one, two] = head[..] else { panic!("an arrowhead with its tip on the edge {edge:?} at {zoom}: {legs:?}") };
            let across = vec2(-into.y, into.x);
            assert!(one.dot(into) > 0.0 && two.dot(into) > 0.0, "it opens into the canvas at {edge:?}: {head:?}");
            assert!(one.dot(across) * two.dot(across) < 0.0, "one leg each side of the line at {edge:?}: {head:?}");
            sizes.extend(head.iter().map(|leg| (leg.dot(into), leg.dot(across).abs())));
        }
    }
    let (depth, half) = sizes[0];
    assert!((depth - half).abs() < 0.05 && depth >= 3.0, "about as deep as half its width: {sizes:?}");
    assert!(sizes.iter().all(|(d, h)| (d - depth).abs() < 0.05 && (h - half).abs() < 0.05), "the same size on screen at every zoom: {sizes:?}");
}

#[test]
fn distances_to_another_layer_and_an_alt_drag_copy_keep_their_caps() {
    let mut h = harness(0.5);
    assert!(!command_hover(&mut h, 300.0, 600.0).is_empty(), "the canvas case draws arrowheads");
    // ⌘ over A: B's distances to A end in caps, no arrowheads.
    assert_eq!(command_hover(&mut h, 200.0, 100.0), Vec::<[Pos2; 2]>::new(), "no arrowheads between two layers");
    // The gap from A's right edge to B's left edge runs through B's vertical midpoint.
    assert_horizontal_measure(&h, screen(&h, 300.0, 460.0), screen(&h, 600.0, 460.0));

    // An ⌥-drag of B to the left: the distance from the original to the copy keeps its caps.
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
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
    assert!(crate::move_mods::duplicated(h.state()), "the drag duplicates B");
    let (original, copy) = super::current(h.state_mut(), None, false, true).expect("the original and copy are measured");
    assert!(copy.x1 < original.x0, "the copy leaves a horizontal gap");
    let y = (original.y0 + original.y1) * 0.5;
    assert_horizontal_measure(&h, screen(&h, copy.x1, y), screen(&h, original.x0, y));
    assert_eq!(legs(&h), Vec::<[Pos2; 2]>::new(), "no arrowheads on an ⌥-drag's distance");
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::ALT });
    h.run_steps(2);
}
