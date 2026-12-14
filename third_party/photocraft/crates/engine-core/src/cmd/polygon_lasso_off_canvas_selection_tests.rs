//! #18117: a lasso polygon with points on the pasteboard keeps the part of its selection past the
//! canvas edge, as the reference application does, instead of being cut at the canvas.

use photocraft_algo::selection as sel;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::Session;

fn session(width: u32, height: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": width, "height": height})).unwrap();
    s
}

fn selection(s: &Session) -> Surface {
    s.active().unwrap().doc.selection.clone().expect("a selection")
}

fn bounds(s: &Session) -> Rect {
    selection(s).content_bounds()
}

fn polygonal(s: &mut Session, points: Value) {
    s.execute("select.lasso", json!({"points": points, "polygonal": true})).unwrap();
}

#[test]
fn a_polygon_with_points_on_the_pasteboard_keeps_its_part_outside_the_canvas() {
    let mut s = session(400, 300);
    polygonal(&mut s, json!([[200, 200], [-150, 200], [200, -150]]));
    let b = bounds(&s);
    assert!(b.x0 <= -150 && b.y0 <= -150, "reaches left of and above the canvas: {b:?}");
    assert!(b.x1 >= 200 && b.y1 >= 200, "{b:?}");
    assert_eq!(s.active().unwrap().history.entries().last().map(String::as_str), Some("Polygonal Lasso"));

    // The first click may be on the pasteboard too.
    let mut s = session(400, 400);
    polygonal(&mut s, json!([[-150, -150], [300, 100], [200, 300]]));
    let b = bounds(&s);
    assert!(b.x0 <= -150 && b.y0 <= -150 && b.x1 >= 300 && b.y1 >= 300, "{b:?}");
}

/// Moved back over the canvas, the part that was outside comes in: the selection equals the same
/// triangle drawn there.
#[test]
fn moving_the_selection_onto_the_canvas_brings_the_outside_part_in() {
    let mut s = session(500, 450);
    polygonal(&mut s, json!([[200, 200], [-150, 200], [200, -150]]));
    s.execute("select.transformSelection", json!({"dx": 200, "dy": 200, "stepName": "Move Selection"})).unwrap();
    let moved = selection(&s);

    let mut s = session(500, 450);
    polygonal(&mut s, json!([[400, 400], [50, 400], [400, 50]]));
    let there = selection(&s);
    let b = there.content_bounds();
    assert!(b.x0 >= 0 && b.y0 >= 0, "the whole triangle is on the canvas: {b:?}");
    assert_eq!(moved.content_bounds(), b);
    // Pixel for pixel, up to one 8-bit level on anti-aliased edges: the two are rasterised from
    // different origins, so their float edge coverage rounds apart now and then.
    let (a, e) = (moved.read_region(b), there.read_region(b));
    let worst = a.iter().zip(&e).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
    assert!(worst <= 1.0 / 255.0 + 1e-6, "worst difference {worst}");
}

/// A polygon inside the canvas covers exactly what the rasteriser gives over the canvas.
#[test]
fn a_polygon_inside_the_canvas_selects_as_before() {
    let pts = [(20.25f32, 30.5f32), (350.75, 60.0), (180.5, 270.25)];
    let canvas = Rect::new(0, 0, 400, 300);
    let mut s = session(400, 300);
    s.execute("select.lasso", json!({"points": pts.map(|(x, y)| [x, y])})).unwrap();
    let expected = sel::polygon(&pts, canvas, true);
    let got = selection(&s).read_region(canvas);
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert!((g - e).abs() <= 0.5 / 255.0 + 1e-6, "pixel {i}: {g} vs {e}");
    }
}

/// Past the left or top edge, the part of the selection on the canvas is exactly the one the canvas-only
/// rasterisation gave before #18117, so Fill and Delete keep today's result on the canvas.
#[test]
fn past_the_left_and_top_edges_the_canvas_part_is_unchanged() {
    let canvas = Rect::new(0, 0, 400, 300);
    for pts in [
        [(250.3f32, 220.7f32), (-140.6, 180.2), (190.9, -130.4)],
        [(-60.35, 40.15), (330.65, 90.45), (120.25, 280.85)],
        [(30.45, -70.55), (370.15, 140.35), (10.75, 260.65)],
    ] {
        let mut s = session(400, 300);
        s.execute("select.lasso", json!({"points": pts.map(|(x, y)| [x, y]), "polygonal": true})).unwrap();
        let got = selection(&s);
        assert!(!canvas.contains_rect(&got.content_bounds()), "{pts:?} reaches past the canvas");

        let band = super::polygon_rows(&pts, canvas);
        let before = super::combine_band(None, &sel::polygon(&pts, band, true), band, sel::SelectionMode::Replace).expect("a selection");
        assert!(got.read_region(canvas) == before.read_region(canvas), "{pts:?}: the canvas part changed");
    }
}

/// Delete acts on canvas pixels only: on the Background it paints the background colour into the
/// same canvas pixels as the selection cut at the canvas edge.
#[test]
fn delete_changes_the_canvas_as_the_clipped_selection_does() {
    let run = |clip: bool| {
        let mut s = session(300, 200);
        s.tools.background = [0.0, 0.0, 0.0, 1.0];
        polygonal(&mut s, json!([[150, 150], [-200, 150], [150, -200]]));
        if clip {
            s.execute("select.rect", json!({"x": 0, "y": 0, "width": 300, "height": 200, "mode": "intersect"})).unwrap();
            let b = bounds(&s);
            assert!(b.x0 >= 0 && b.y0 >= 0, "the clipped selection stays on the canvas: {b:?}");
        }
        let before = photocraft_compose::flatten(&s.active().unwrap().doc).px.clone();
        s.execute("edit.clear", json!({})).unwrap();
        let after = photocraft_compose::flatten(&s.active().unwrap().doc).px.clone();
        assert_ne!(before, after, "Delete changed the canvas");
        after
    };
    assert_eq!(run(false), run(true));
}

/// A polygon reaching far past the canvas is kept only up to a bounded distance from it, so its
/// mask stays small.
#[test]
fn a_huge_polygon_far_past_the_canvas_stays_bounded() {
    let mut s = session(200, 100);
    polygonal(&mut s, json!([[-1.0e9, -1.0e9], [1.0e9, -1.0e9], [1.0e9, 1.0e9], [-1.0e9, 1.0e9]]));
    let b = bounds(&s);
    assert!(b.x0 < 0 && b.y0 < 0 && b.x1 > 200 && b.y1 > 100, "past every edge: {b:?}");
    let limit = Rect::new(0, 0, 200, 100).inflate(super::LASSO_REACH_MAX);
    assert!(limit.contains_rect(&b), "{b:?} inside {limit:?}");
}
