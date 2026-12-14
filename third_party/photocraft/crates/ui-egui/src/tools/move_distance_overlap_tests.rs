//! Smart Guides › measuring to a layer that overlaps the selected one (#19834): ⌘ over a layer whose bounds partly
//! overlap the selected layer's draws the like-edge distances through the selected layer's centre, as for a layer that
//! encloses it, not through the middle of the overlap, and draws no dotted extension lines.

use craft::behavior::kurbo::Point;
use egui::{Color32, Modifiers, Pos2, Shape, vec2};
use egui_kittest::Harness;
use serde_json::json;

use super::{PhotocraftApp, Tool};
use crate::app::framework::BuildApp as _;

const COLOR: Color32 = Color32::from_rgb(0x0b, 0xd4, 0x31);

/// The issue's test document on a white 1000 × 800 Background: E (encloses B), A, C, D (overlaps B) and B on top and
/// selected, B `b_width` × `b_height` px at (600, 400); the Move tool, Smart Guides on in `COLOR`, at 100 %.
fn harness(b_width: u32, b_height: u32) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 1000, "height": 800, "background": "white"})).unwrap();
    let layers =
        [("E", 550, 350, 300, 260), ("A", 100, 100, 200, 160), ("C", 400, 100, 100, 100), ("D", 700, 480, 200, 200), ("B", 600, 400, b_width, b_height)];
    for (name, x, y, width, height) in layers {
        app.run("layer.new.layer", json!({"name": name})).unwrap();
        app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.session.prefs.edit(|prefs| prefs.guides_grid_and_slices.smart_guide_color = "#0bd431".into());
    app.ui.tool = Tool::Move;
    app.ui.view.extras = true;
    app.ui.view.show.smart_guides = true;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1200.0, 1000.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [650.0, 450.0];
    v.clear_pending();
    h.run_steps(4);
    crate::canvas::testing::shown(h.state_mut());
    assert_eq!(h.ctx.pixels_per_point(), 1.0);
    h
}

/// The screen point of document point (x, y), which the canvas shows.
fn screen(h: &Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Pos2 {
    let view = crate::canvas::testing::view(h.state()).unwrap();
    let at = view.to_screen(Point::new(x, y));
    assert!(view.rect.expand(1.0).contains(at), "({x}, {y}) shows: {view:?}");
    at
}

/// What the overlay painted in `COLOR` (hairline rules and the dots of dotted lines) and the texts on screen.
#[derive(Default, Debug)]
struct Painted {
    rules: Vec<[Pos2; 2]>,
    dots: usize,
    texts: Vec<String>,
}

fn collect(shape: &Shape, out: &mut Painted) {
    match shape {
        Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, out)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| collect(&shape.shape, out)),
        Shape::LineSegment { points, stroke } if stroke.color == COLOR => out.rules.push(*points),
        Shape::Mesh(mesh) if !mesh.vertices.is_empty() && mesh.vertices.iter().all(|v| v.color == COLOR) => out.dots += mesh.vertices.len() / 4,
        Shape::Text(text) => out.texts.push(text.galley.text().to_string()),
        _ => {}
    }
}

/// Rests the pointer on document point (x, y) with ⌘ held and no button down, and returns what that painted.
fn command_hover(h: &mut Harness<'static, Box<PhotocraftApp>>, x: f64, y: f64) -> Painted {
    let at = screen(h, x, y);
    h.event(egui::Event::ModifiersChanged(Modifiers::COMMAND));
    h.event(egui::Event::PointerMoved(at));
    h.run_steps(3);
    let mut out = Painted::default();
    for shape in &h.output().shapes {
        collect(&shape.shape, &mut out);
    }
    out
}

/// The screen row of the level rule that runs from document x `x0` to `x1` (within a pixel and a half at each end).
fn level(h: &Harness<'static, Box<PhotocraftApp>>, out: &Painted, x0: f64, x1: f64) -> Option<f32> {
    let (s0, s1) = (screen(h, x0, 460.0).x, screen(h, x1, 460.0).x);
    let spans = |a: f32, b: f32| (a.min(b) - s0).abs() <= 1.5 && (a.max(b) - s1).abs() <= 1.5;
    out.rules.iter().find(|[a, b]| a.y == b.y && spans(a.x, b.x)).map(|[a, _]| a.y)
}

/// The screen column of the upright rule that runs from document y `y0` to `y1` (within a pixel and a half at each end).
fn upright(h: &Harness<'static, Box<PhotocraftApp>>, out: &Painted, y0: f64, y1: f64) -> Option<f32> {
    let (s0, s1) = (screen(h, 675.0, y0).y, screen(h, 675.0, y1).y);
    let spans = |a: f32, b: f32| (a.min(b) - s0).abs() <= 1.5 && (a.max(b) - s1).abs() <= 1.5;
    out.rules.iter().find(|[a, b]| a.x == b.x && spans(a.y, b.y)).map(|[a, _]| a.x)
}

/// Whether a rule at screen coordinate `at` lies on the physical pixel screen coordinate `on` falls in (at 1 point per
/// pixel).
fn on_pixel_of(at: Option<f32>, on: f32) -> bool {
    at.is_some_and(|at| at.floor() == on.floor())
}

#[test]
fn command_over_an_overlapping_layer_measures_through_the_selected_layers_centre() {
    let mut h = harness(150, 120);
    let centre = screen(&h, 675.0, 460.0);
    let (centre_x, centre_y) = (centre.x, centre.y);
    // Over D (700, 480 to 900, 680), clear of B and E.
    let out = command_hover(&mut h, 850.0, 650.0);
    for (x0, x1) in [(600.0, 700.0), (750.0, 900.0)] {
        assert!(on_pixel_of(level(&h, &out, x0, x1), centre_y), "{x0} to {x1} at y 460: {:?}", out.rules);
    }
    for (y0, y1) in [(400.0, 480.0), (520.0, 680.0)] {
        assert!(on_pixel_of(upright(&h, &out, y0, y1), centre_x), "{y0} to {y1} at x 675: {:?}", out.rules);
    }
    for label in ["100 px", "150 px", "80 px", "160 px"] {
        assert!(out.texts.iter().any(|t| t == label), "{label}: {:?}", out.texts);
    }
    assert_eq!(out.dots, 0, "no extension lines");
}

#[test]
fn an_enclosing_layer_and_a_layer_apart_keep_their_lines() {
    let mut h = harness(150, 120);
    let centre = screen(&h, 675.0, 460.0);
    let (centre_x, centre_y) = (centre.x, centre.y);
    // Over E (550, 350 to 850, 610), which encloses B: like edges through B's centre, no extensions.
    let out = command_hover(&mut h, 560.0, 360.0);
    assert!(on_pixel_of(level(&h, &out, 550.0, 600.0), centre_y) && on_pixel_of(level(&h, &out, 750.0, 850.0), centre_y), "{:?}", out.rules);
    assert!(on_pixel_of(upright(&h, &out, 350.0, 400.0), centre_x) && on_pixel_of(upright(&h, &out, 520.0, 610.0), centre_x), "{:?}", out.rules);
    for label in ["50 px", "100 px", "90 px"] {
        assert!(out.texts.iter().any(|t| t == label), "{label}: {:?}", out.texts);
    }
    assert_eq!(out.dots, 0);
    // Over C (400, 100 to 500, 200), apart from B on both axes: the gaps, through B's centre, with dotted extensions.
    let out = command_hover(&mut h, 450.0, 190.0);
    assert!(on_pixel_of(level(&h, &out, 500.0, 600.0), centre_y), "{:?}", out.rules);
    assert!(on_pixel_of(upright(&h, &out, 200.0, 400.0), centre_x), "{:?}", out.rules);
    assert!(out.dots > 0, "a layer apart keeps its dotted extensions");
}

#[test]
fn a_half_pixel_centre_draws_on_the_enclosing_layers_pixels() {
    // B 151 × 121 px: its centre (675.5, 460.5) falls on a pixel boundary.
    let mut h = harness(151, 121);
    let enclosing = command_hover(&mut h, 560.0, 360.0);
    let overlapping = command_hover(&mut h, 850.0, 650.0);
    let rows = [level(&h, &enclosing, 550.0, 600.0), level(&h, &overlapping, 600.0, 700.0)];
    let columns = [upright(&h, &enclosing, 350.0, 400.0), upright(&h, &overlapping, 400.0, 480.0)];
    assert!(rows[0].is_some() && rows[0] == rows[1], "the row the enclosing layer's lines take: {rows:?}");
    assert!(columns[0].is_some() && columns[0] == columns[1], "the column the enclosing layer's lines take: {columns:?}");
}
