//! #17377: the Diagonal symmetry preset follows the canvas, not a fixed 45° line.
//! The measured rows come from the issue's specification of the reference application; the
//! geometry itself (the diagonal of the centred 75 % box) is ours.

use crate::{
    StrokePoint,
    symmetry::{PresetSymmetry, SymmetryMode, diagonal_start_angle},
};

const TOL: f64 = 1.0e-9;

fn near(a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
    (a[0] - b[0]).abs() < tol && (a[1] - b[1]).abs() < tol
}

fn mirrored(p: PresetSymmetry, x: f64, y: f64) -> [f64; 2] {
    let r = p.reflected_passes(&[StrokePoint::new(x, y, 1.0)])[0][0];
    [r.x, r.y]
}

#[test]
fn on_800x600_the_diagonal_axis_is_the_canvas_diagonal() {
    let s = PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [400.0, 300.0], 0.0, [800, 600]).unwrap();
    let d = s.directions()[0];
    // The spec's axis runs (100,75)-(700,525): slope 450/600, so its direction is (0.8, 0.6).
    assert!(near(d, [0.8, 0.6], 1.0e-9), "expected the (100,75)-(700,525) direction, got {d:?}");
    let angle = diagonal_start_angle([800, 600]).unwrap();
    assert!((angle - 36.87).abs() < 0.01, "the axis sits at 36.87 degrees, not 45: {angle}");
    // The drawn axis stays inside the canvas and keeps that slope end to end.
    let [[a, b]] = s.segments([800.0, 600.0])[..].try_into().expect("one diagonal segment");
    assert!(near(a, [0.0, 0.0], 1.0e-9) && near(b, [800.0, 600.0], 1.0e-9), "clipped to the canvas diagonal: {a:?} {b:?}");
}

#[test]
fn on_800x600_a_dot_at_170_142_mirrors_to_about_184_123() {
    let s = PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [400.0, 300.0], 0.0, [800, 600]).unwrap();
    let got = mirrored(s, 170.0, 142.0);
    assert!(near(got, [184.0, 123.0], 0.5), "the spec mirrors (170,142) to about (184,123), got {got:?}");
}

#[test]
fn the_axis_slope_follows_the_canvas_aspect() {
    for canvas in [[1000u32, 400u32], [300, 900], [640, 480], [800, 600]] {
        let (w, h) = (f64::from(canvas[0]), f64::from(canvas[1]));
        let s = PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [w / 2.0, h / 2.0], 0.0, canvas).unwrap();
        let [dx, dy] = s.directions()[0];
        assert!((dy / dx - h / w).abs() < 1.0e-9, "{canvas:?}: the axis follows the canvas aspect, got slope {}", dy / dx);
    }
}

#[test]
fn a_square_canvas_keeps_the_45_degree_axis() {
    let s = PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [400.0, 400.0], 0.0, [800, 800]).unwrap();
    let [dx, dy] = s.directions()[0];
    assert!((dx - dy).abs() < TOL, "a square canvas stays at 45 degrees: {dx} {dy}");
    assert!((diagonal_start_angle([800, 800]).unwrap() - 45.0).abs() < TOL, "45 degrees on a square canvas");
    // A 45° axis through the centre swaps the point's offsets, which is today's result.
    assert!(near(mirrored(s, 170.0, 142.0), [142.0, 170.0], 1.0e-9), "the square mirror is unchanged");
}

#[test]
fn transform_symmetry_can_still_rotate_the_axis() {
    let s = PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [400.0, 300.0], 90.0, [800, 600]).unwrap();
    let d = s.directions()[0];
    let dot = d[0] * 0.8 + d[1] * 0.6;
    assert!(dot.abs() < 1.0e-9, "a 90 degree turn is perpendicular to the canvas diagonal: {d:?} dot {dot}");
    let s45 = PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [400.0, 300.0], 45.0, [800, 600]).unwrap();
    let turned = s45.directions()[0];
    assert!(
        (turned[1] / turned[0] - (diagonal_start_angle([800, 600]).unwrap() + 45.0).to_radians().tan()).abs() < 1.0e-9,
        "the turn adds to the canvas angle: {turned:?}"
    );
}

#[test]
fn vertical_horizontal_and_dual_are_unchanged_on_a_non_square_canvas() {
    for mode in [SymmetryMode::Vertical, SymmetryMode::Horizontal, SymmetryMode::Dual] {
        let plain = PresetSymmetry::new(mode, [400.0, 300.0], 0.0).unwrap();
        let on_canvas = PresetSymmetry::for_canvas(mode, [400.0, 300.0], 0.0, [800, 600]).unwrap();
        assert_eq!(plain.directions(), on_canvas.directions(), "{mode:?} keeps its own start angle");
        assert_eq!(plain.mirror_count(), on_canvas.mirror_count(), "{mode:?} keeps its pass count");
        for (a, b) in
            plain.reflected_passes(&[StrokePoint::new(170.0, 142.0, 1.0)]).iter().zip(on_canvas.reflected_passes(&[StrokePoint::new(170.0, 142.0, 1.0)]))
        {
            assert!(near([a[0].x, a[0].y], [b[0].x, b[0].y], TOL), "{mode:?} mirrors the same way");
        }
    }
    let dual = PresetSymmetry::for_canvas(SymmetryMode::Dual, [400.0, 300.0], 0.0, [800, 600]).unwrap();
    let axes = dual.directions();
    assert_eq!(axes.len(), 2, "dual keeps two axes");
    assert!((axes[0][0] * axes[1][0] + axes[0][1] * axes[1][1]).abs() < TOL, "the dual axes stay perpendicular");
}

#[test]
fn a_canvas_without_area_has_no_diagonal_angle() {
    assert!(diagonal_start_angle([0, 600]).is_none(), "a zero width has no diagonal");
    assert!(diagonal_start_angle([800, 0]).is_none(), "a zero height has no diagonal");
    assert!(PresetSymmetry::for_canvas(SymmetryMode::Diagonal, [400.0, 300.0], 0.0, [0, 600]).is_none(), "and so no diagonal preset");
    assert!(PresetSymmetry::for_canvas(SymmetryMode::Vertical, [400.0, 300.0], 0.0, [0, 600]).is_some(), "the other modes need no angle");
}
