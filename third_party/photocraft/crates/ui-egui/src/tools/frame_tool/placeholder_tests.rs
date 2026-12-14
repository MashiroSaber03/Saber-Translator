//! #13872: an empty frame's placeholder is its box with an X over it, whatever its shape, drawn
//! over the canvas only (the composite pixels stay as they are).
use super::*;

/// A 600 × 400 white document with one empty frame of `shape` at 100,80 sized 200 × 120.
fn app(shape: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 600, "height": 400, "background": "white"})).unwrap();
    app.run("layer.new.frame", json!({"x": 100, "y": 80, "width": 200, "height": 120, "shape": shape})).unwrap();
    app.sync_views();
    app
}

/// The placeholder lines the canvas paints for `app` (in the faint text colour), with their points in document
/// pixels.
fn overlay(app: Box<PhotocraftApp>) -> Vec<egui::Shape> {
    let ctx = app.ctx().clone();
    let mut h = egui_kittest::Harness::builder()
        .with_context(ctx)
        .with_size(egui::vec2(1000., 700.))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::canvas::testing::document_area(app, ui), app);
    h.run_steps(4);
    let view = crate::canvas::document_display::active_view(h.state()).expect("the canvas is shown");
    let faint = Tokens::get(&h.ctx).text_faint;
    fn flat(s: egui::Shape, out: &mut Vec<egui::Shape>) {
        match s {
            egui::Shape::Vec(v) => v.into_iter().for_each(|s| flat(s, out)),
            egui::Shape::PaintChunk(chunk) => chunk.iter().for_each(|c| flat(c.shape.clone(), out)),
            s => out.push(s),
        }
    }
    let mut shapes = Vec::new();
    h.output().shapes.iter().for_each(|c| flat(c.shape.clone(), &mut shapes));
    let doc = |p: egui::Pos2| {
        let d = view.to_doc(p);
        egui::pos2(d.x as f32, d.y as f32)
    };
    shapes
        .into_iter()
        .filter_map(|s| match s {
            egui::Shape::Path(mut p) if p.stroke.color == egui::epaint::ColorMode::Solid(faint) => {
                p.points.iter_mut().for_each(|q| *q = doc(*q));
                Some(egui::Shape::Path(p))
            }
            egui::Shape::LineSegment { points, stroke } if stroke.color == faint => Some(egui::Shape::LineSegment { points: points.map(doc), stroke }),
            _ => None,
        })
        .collect()
}

/// The polylines and segments painted, as point lists. A closed path ends on its first point again, so
/// its closing side is a segment like any other; an open path does not get one (`PathShape::closed`).
fn lines(shapes: &[egui::Shape]) -> Vec<Vec<[f32; 2]>> {
    shapes
        .iter()
        .filter_map(|s| match s {
            egui::Shape::Path(p) => {
                let mut points: Vec<[f32; 2]> = p.points.iter().map(|p| [p.x, p.y]).collect();
                if p.closed
                    && let Some(first) = points.first().copied()
                {
                    points.push(first);
                }
                Some(points)
            }
            egui::Shape::LineSegment { points, .. } => Some(points.iter().map(|p| [p.x, p.y]).collect()),
            _ => None,
        })
        .collect()
}

const BOX: [[f32; 2]; 4] = [[100.0, 80.0], [300.0, 80.0], [300.0, 200.0], [100.0, 200.0]];

fn on_box(p: [f32; 2]) -> bool {
    BOX.iter().any(|q| near(*q, p))
}

/// The same point, within the screen round trip's float error.
fn near(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01
}

#[test]
fn every_shape_shows_its_box_and_an_x() {
    for shape in ["rectangle", "ellipse", "triangle", "polygon"] {
        let drawn = lines(&overlay(app(shape)));
        // Only corner-to-corner lines: the box's four sides and the two diagonals.
        assert!(drawn.iter().all(|l| l.iter().all(|p| on_box(*p))), "{shape}: no shape outline, {drawn:?}");
        let has = |a: [f32; 2], b: [f32; 2]| drawn.iter().any(|l| l.windows(2).any(|w| (near(w[0], a) && near(w[1], b)) || (near(w[0], b) && near(w[1], a))));
        for (a, b) in [(0, 1), (1, 2), (2, 3)] {
            assert!(has(BOX[a], BOX[b]), "{shape}: side {a}-{b}");
        }
        assert!(has(BOX[3], BOX[0]), "{shape}: the box is closed (its fourth side, 3-0, is drawn)");
        assert!(has(BOX[0], BOX[2]) && has(BOX[1], BOX[3]), "{shape}: both diagonals");
    }
}

#[test]
fn the_placeholder_is_not_in_the_pixels() {
    for shape in ["rectangle", "ellipse"] {
        let app = app(shape);
        let doc = &app.session.active().unwrap().doc;
        // On the X's lines and the box's edge.
        for (x, y) in [(200, 140), (150, 110), (100, 140), (250, 80)] {
            let px = photocraft_compose::render(doc, photocraft_geom::Rect::new(x, y, x + 1, y + 1)).px[0];
            assert_eq!(px, [1.0, 1.0, 1.0, 1.0], "{shape} at ({x},{y})");
        }
    }
}

/// CodeRabbit on #15149: an open path with the box's four corners has no fourth side, and the closure check
/// says so (the first three sides and both diagonals alone do not make the box).
#[test]
fn an_open_four_corner_path_does_not_pass_for_a_closed_box() {
    let open = egui::Shape::Path(egui::epaint::PathShape::line(BOX.iter().map(|p| egui::pos2(p[0], p[1])).collect(), egui::Stroke::NONE));
    let drawn = lines(&[open]);
    let has = |a: [f32; 2], b: [f32; 2]| drawn.iter().any(|l| l.windows(2).any(|w| (w[0] == a && w[1] == b) || (w[0] == b && w[1] == a)));
    assert!(has(BOX[0], BOX[1]) && has(BOX[1], BOX[2]) && has(BOX[2], BOX[3]), "its three sides");
    assert!(!has(BOX[3], BOX[0]), "no fourth side for an open path");
    let closed = egui::Shape::Path(egui::epaint::PathShape::closed_line(BOX.iter().map(|p| egui::pos2(p[0], p[1])).collect(), egui::Stroke::NONE));
    let drawn = lines(&[closed]);
    assert!(drawn.iter().any(|l| l.windows(2).any(|w| w[0] == BOX[3] && w[1] == BOX[0])), "a closed one has it");
}
