//! Tests of the Selection Brush's closed-stroke fill (#20338): in Add mode a stroke that ends near
//! its start also selects its inside. Reference values measured in the reference application on an
//! 800 x 600 document, Hardness 100 and Opacity 100 unless noted.

use std::f64::consts::PI;

use photocraft_geom::Rect;
use serde_json::{Value, json};

use super::selection_brush_cmds::StrokeCoverage;
use crate::Session;

const CMD: &str = "select.brush";

fn doc(w: u32, h: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": h, "background": "white"})).unwrap();
    s
}

fn at(s: &Session, x: i32, y: i32) -> i32 {
    s.active().unwrap().doc.selection.as_ref().map_or(0, |m| (m.sample_channel(x, y, 0) * 255.0).round() as i32)
}

fn bounds(s: &Session) -> [i32; 4] {
    let r = s.active().unwrap().doc.selection.as_ref().expect("a selection").content_bounds();
    [r.x0, r.y0, r.x1, r.y1]
}

fn assert_bounds(got: [i32; 4], want: [i32; 4]) {
    assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1), "bounds {got:?}, measured {want:?}");
}

/// Points along a circle of `radius` around `c`, every degree from `from` to `to` (degrees).
fn arc(c: (f64, f64), radius: f64, from: f64, to: f64) -> Vec<[f64; 2]> {
    let steps = (to - from).abs().ceil() as usize;
    (0..=steps)
        .map(|i| from + (to - from) * i as f64 / steps as f64)
        .map(|a| [c.0 + radius * (a * PI / 180.0).cos(), c.1 + radius * (a * PI / 180.0).sin()])
        .collect()
}

fn stroke(s: &mut Session, pts: &[[f64; 2]], extra: Value) -> Value {
    let mut p = json!({"points": pts, "hardness": 100});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    s.execute(CMD, p).unwrap()
}

#[test]
fn a_closed_circle_selects_its_inside() {
    let mut s = doc(800, 600);
    stroke(&mut s, &arc((400.0, 300.0), 150.0, 0.0, 360.0), json!({"size": 20}));
    for (x, y) in [(400, 300), (400, 200), (550, 300)] {
        assert_eq!(at(&s, x, y), 255, "({x},{y}) is inside");
    }
    assert_eq!(at(&s, 600, 300), 0, "outside");
    assert_bounds(bounds(&s), [238, 138, 561, 461]);
}

#[test]
fn a_closed_square_selects_its_inside() {
    let mut s = doc(800, 600);
    let square = [[200.0, 150.0], [600.0, 150.0], [600.0, 450.0], [200.0, 450.0], [200.0, 150.0]];
    stroke(&mut s, &square, json!({"size": 20}));
    assert_eq!(at(&s, 400, 300), 255);
    assert_bounds(bounds(&s), [188, 138, 611, 461]);
}

#[test]
fn the_gap_closes_with_a_straight_line_and_the_corner_beyond_stays_empty() {
    let mut s = doc(800, 600);
    // A square with its bottom-left corner cut: the closing line runs (250,450) to (200,400).
    let open_corner = [[200.0, 400.0], [200.0, 150.0], [600.0, 150.0], [600.0, 450.0], [250.0, 450.0]];
    stroke(&mut s, &open_corner, json!({"size": 20}));
    assert_eq!(at(&s, 400, 300), 255, "filled");
    assert_eq!(at(&s, 210, 440), 0, "the corner beyond the closing line");
    // The closing line is a brush stroke: one radius (10 px) past it is selected, not more.
    assert_eq!(at(&s, 220, 431), 255, "8 px past the closing line");
    assert_eq!(at(&s, 215, 434), 0, "13 px past the closing line");
}

#[test]
fn soft_loop_is_full_inside_and_like_an_open_stroke_outside() {
    let pts = arc((400.0, 300.0), 150.0, 0.0, 360.0);
    let mut s = doc(800, 600);
    stroke(&mut s, &pts, json!({"size": 100, "hardness": 0}));
    let open = StrokeCoverage::new(&pts, 100.0, 0.0, false, Rect::new(0, 0, 800, 600));
    for r in [0, 20, 60, 100, 149] {
        assert_eq!(at(&s, 400 + r, 300), 255, "{r} px from the centre, inside the path");
    }
    for d in [5, 15, 30, 45, 60, 75] {
        let x = 550 + d;
        let want = (open.values(Rect::new(x, 300, x + 1, 301))[0] * 255.0).round() as i32;
        assert!((at(&s, x, 300) - want).abs() <= 5, "{d} px outside: {} vs open stroke {want}", at(&s, x, 300));
    }
}

#[test]
fn the_fill_takes_the_strokes_opacity_and_composites_like_it() {
    let pts = arc((400.0, 300.0), 150.0, 0.0, 360.0);
    let mut s = doc(800, 600);
    stroke(&mut s, &pts, json!({"size": 20, "opacity": 50}));
    let (inside, ring) = (at(&s, 400, 300), at(&s, 550, 300));
    assert!((127..=128).contains(&inside) && (127..=128).contains(&ring), "inside {inside}, ring {ring}");

    let mut s = doc(800, 600);
    s.execute("select.rect", json!({"x": 300, "y": 200, "width": 100, "height": 200})).unwrap();
    stroke(&mut s, &pts, json!({"size": 20, "opacity": 50}));
    assert_eq!(at(&s, 350, 300), 255, "over a selected area");
    assert!((127..=128).contains(&at(&s, 450, 300)), "over nothing");
}

#[test]
fn self_crossing_paths_fill_even_odd() {
    // A pentagram in one stroke: its points are filled, its centre pentagon is not.
    let star: Vec<[f64; 2]> = [0, 2, 4, 1, 3, 0]
        .iter()
        .map(|&i| f64::from(i) * 72.0 - 90.0)
        .map(|a| [400.0 + 200.0 * (a * PI / 180.0).cos(), 300.0 + 200.0 * (a * PI / 180.0).sin()])
        .collect();
    let mut s = doc(800, 600);
    stroke(&mut s, &star, json!({"size": 10}));
    assert_eq!(at(&s, 400, 300), 0, "centre pentagon");
    assert_eq!(at(&s, 400, 150), 255, "top point");
    assert_eq!(at(&s, 400 + 120, 300 - 39), 255, "right point");

    // A figure 8: both lobes.
    let mut eight = arc((300.0, 300.0), 100.0, 0.0, 360.0);
    eight.extend(arc((500.0, 300.0), 100.0, 180.0, -180.0));
    let mut s = doc(800, 600);
    stroke(&mut s, &eight, json!({"size": 10}));
    assert_eq!(at(&s, 300, 300), 255, "left lobe");
    assert_eq!(at(&s, 500, 300), 255, "right lobe");
}

#[test]
fn subtract_never_fills_and_out_and_back_selects_only_the_line() {
    let pts = arc((400.0, 300.0), 150.0, 0.0, 360.0);
    let mut s = doc(800, 600);
    s.execute("select.all", json!({})).unwrap();
    stroke(&mut s, &pts, json!({"size": 20, "mode": "subtract"}));
    assert_eq!(at(&s, 550, 300), 0, "the ring is removed");
    assert_eq!(at(&s, 400, 300), 255, "the inside stays selected");

    let mut s = doc(800, 600);
    stroke(&mut s, &[[200.0, 300.0], [600.0, 300.0], [200.0, 300.0]], json!({"size": 20}));
    assert_eq!(at(&s, 400, 300), 255);
    assert_eq!(at(&s, 400, 330), 0);
}

#[test]
fn gap_limit_follows_the_measured_table() {
    // Loop radius, size, largest gap that filled, smallest that did not.
    let table: [(f64, f64, f64, f64); 6] = [
        (60.0, 20.0, 34.5, 39.3),
        (60.0, 50.0, 55.8, 58.4),
        (150.0, 20.0, 83.9, 86.7),
        (150.0, 50.0, 102.9, 107.6),
        (150.0, 100.0, 143.8, 148.2),
        (250.0, 20.0, 128.5, 133.4),
    ];
    for (radius, size, fills, not) in table {
        for (gap, want) in [(fills - 5.0, true), (not + 5.0, false)] {
            // The gap is centred at 45 degrees, between the loop's extreme points.
            let missing = 2.0 * (gap / (2.0 * radius)).asin() * 180.0 / PI;
            let pts = arc((400.0, 300.0), radius, 45.0 + missing / 2.0, 405.0 - missing / 2.0);
            let mut s = doc(800, 600);
            stroke(&mut s, &pts, json!({"size": size}));
            assert_eq!(at(&s, 400, 300) == 255, want, "radius {radius}, size {size}, gap {gap:.1}: filled {}", !want);
        }
    }
}

#[test]
fn one_history_step_for_stroke_and_fill() {
    let mut s = doc(800, 600);
    let steps = s.active().unwrap().history.past_len();
    stroke(&mut s, &arc((400.0, 300.0), 150.0, 0.0, 360.0), json!({"size": 20}));
    assert_eq!(s.active().unwrap().history.past_len(), steps + 1);
}

#[test]
fn a_loop_around_a_huge_canvas_stays_bounded() {
    let mut s = doc(10_000, 10_000);
    let around = [[0.0, 0.0], [10_000.0, 0.0], [10_000.0, 10_000.0], [0.0, 10_000.0], [0.0, 0.0]];
    stroke(&mut s, &around, json!({"size": 200}));
    assert_eq!(at(&s, 5000, 5000), 255);
}
