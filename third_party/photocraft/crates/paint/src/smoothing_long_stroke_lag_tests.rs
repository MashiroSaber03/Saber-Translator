//! Long timed strokes and stationary catch-up measured for #17732.

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use super::{Smoother, StrokePoint, smooth_points, smoothing_pull};
use crate::brush::{BrushSettings, Smoothing};
use crate::render_stroke;

fn straight(step_ms: f64, hold_ms: f64) -> Vec<StrokePoint> {
    let point = |x: f64| StrokePoint { time: (x - 100.0) * step_ms / 6.0, ..StrokePoint::new(x, 300.0, 1.0) };
    let mut points: Vec<_> = (0..=83).map(|i| point(100.0 + f64::from(i) * 6.0)).collect();
    let last = point(600.0);
    points.push(last);
    let mut elapsed = 0.0;
    while elapsed < hold_ms {
        elapsed = (elapsed + 16.0_f64).min(hold_ms);
        points.push(StrokePoint { time: last.time + elapsed, ..last });
    }
    points
}

fn lag(points: &[StrokePoint], amount: f32, catch_up: bool) -> f64 {
    let cfg = Smoothing { amount, catch_up, catch_up_on_end: false, ..Default::default() };
    600.0 - smooth_points(&cfg, 1.0, points).last().expect("the stroke starts at its first point").x
}

#[test]
fn long_timed_strokes_cover_the_measured_lag_by_speed_and_amount() {
    // Distance behind the unsmoothed endpoint, so the tip radius cancels when comparing the rendered edges.
    let cases = [
        (0.10, 8.0, 42.0),
        (0.10, 30.0, 25.0),
        (0.10, 60.0, 7.0),
        (0.25, 8.0, 77.0),
        (0.50, 8.0, 169.0),
        (0.50, 30.0, 95.0),
        (0.50, 60.0, 51.0),
        (0.75, 8.0, 213.0),
        (1.0, 8.0, 213.0),
        (1.0, 30.0, 121.0),
        (1.0, 60.0, 60.0),
    ];
    for (amount, step_ms, expected) in cases {
        let points = straight(step_ms, 0.0);
        assert_eq!(lag(&points, 0.0, false), 0.0);
        let actual = lag(&points, amount, false);
        assert!((actual - expected).abs() <= expected * 0.25, "{:.0}% at {step_ms} ms: {actual} px short, measured {expected}", amount * 100.0);
    }
    let fast = straight(8.0, 0.0);
    assert!((lag(&fast, 0.75, false) - lag(&fast, 1.0, false)).abs() < 20.0);
}

#[test]
fn a_long_timed_stroke_eases_in_place_only_with_catch_up_enabled() {
    let early = straight(8.0, 300.0);
    let late = straight(8.0, 2000.0);
    assert!(lag(&early, 0.50, true) > 60.0);
    assert!(lag(&late, 0.50, true) < 20.0);
    assert_eq!(lag(&late, 0.50, false), lag(&straight(8.0, 0.0), 0.50, false));
}

#[test]
fn the_rendered_dabs_keep_the_start_and_end_with_the_measured_lag() {
    let bounds = |amount, points: &[StrokePoint]| {
        let brush = BrushSettings {
            size: 35.0,
            hardness: 0.0,
            smoothing: Smoothing { amount, catch_up: false, catch_up_on_end: false, ..Default::default() },
            ..BrushSettings::default()
        };
        let mut surface = Surface::new(PixelFormat::RGBA8);
        render_stroke(&mut surface, &brush, points, None, false, 1.0);
        surface.content_bounds()
    };
    for (step_ms, band) in [(8.0, 150..=175), (30.0, 70..=110), (60.0, 38..=64)] {
        let points = straight(step_ms, 0.0);
        let unsmoothed = bounds(0.0, &points);
        let smoothed = bounds(0.5, &points);
        assert_eq!(smoothed.x0, unsmoothed.x0, "smoothing leaves the stroke start in place");
        let trailing = unsmoothed.x1 - smoothed.x1;
        assert!(band.contains(&trailing), "a {step_ms} ms stroke trails by {trailing} px");
    }
}

#[test]
fn only_a_direction_break_in_a_same_time_report_ends_the_straight_run() {
    let cfg = Smoothing { amount: 0.5, catch_up: true, catch_up_on_end: false, ..Default::default() };
    let points = straight(8.0, 0.0);
    let last = *points.last().expect("the timed straight run has an endpoint");
    let calibrated_pull = 1.0 - (1.0 - smoothing_pull(0.5)).sqrt();
    for (label, dx, dy, turn) in [("stationary", 0.0, 0.0, false), ("straight", 6.0, 0.0, false), ("turn", 0.0, 100.0, true)] {
        let mut smoother = Smoother::new(&cfg, 1.0);
        let mut painted = Vec::new();
        for &point in &points {
            smoother.push(point, &mut painted);
        }
        let before = painted.last().expect("the straight run painted").x;
        let count = painted.len();
        let same_time = StrokePoint { x: last.x + dx, y: last.y + dy, ..last };
        smoother.push(same_time, &mut painted);
        assert_eq!(painted.len(), count, "{label}: no time passed");

        let next = StrokePoint { x: same_time.x + 6.0, time: last.time + 8.0, ..same_time };
        smoother.push(next, &mut painted);
        assert_eq!(painted.len(), count + 1, "{label}: the next timed report painted");
        let actual_pull = (painted[count].x - before) / (next.x - before);
        if turn {
            assert!((actual_pull - calibrated_pull).abs() < 1e-10, "the turn restores the short-stroke response");
        } else {
            assert!(actual_pull > 0.0 && actual_pull < calibrated_pull, "{label}: a duplicate does not interrupt measured long-stroke lag");
        }
    }
}

#[test]
fn the_measured_repeated_turns_keep_the_short_stroke_filter() {
    for (amplitude, period) in [(30.0, 100.0), (15.0, 40.0)] {
        let points: Vec<_> = (0..=125)
            .map(|i| {
                let x = f64::from(i) * 4.0;
                let y = amplitude * (std::f64::consts::TAU * x / period).sin();
                StrokePoint { time: f64::from(i) * 8.0, ..StrokePoint::new(x, y, 1.0) }
            })
            .collect();
        let cfg = Smoothing { amount: 0.5, catch_up_on_end: false, ..Default::default() };
        let actual = smooth_points(&cfg, 1.0, &points);
        let step = 1.0 - (1.0 - smoothing_pull(0.5)).sqrt();
        let mut y = 0.0;
        assert_eq!(actual.len(), points.len());
        for (point, filtered) in points.iter().zip(&actual) {
            y += (point.y - y) * step;
            assert!((filtered.y - y).abs() < 1e-8, "{period} px period: {}", filtered.y);
        }
    }
}
