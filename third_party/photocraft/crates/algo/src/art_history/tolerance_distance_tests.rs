//! #18227: per-stroke Tolerance measures Euclidean colour distance.

use super::*;

fn written(source: [f32; 4], current: [f32; 4], tolerance: f32) -> u32 {
    let source = source.repeat(16 * 16);
    let mut dest = current.repeat(16 * 16);
    let dab = Dab { x: 8.5, y: 8.5, theta: 0.0, radius: 1.0, pressure: 1.0 };
    stamp(&mut StampParams {
        dest: &mut dest,
        dest_w: 16,
        dest_h: 16,
        dest_origin: (0, 0),
        src: &source,
        src_w: 16,
        src_h: 16,
        src_origin: (0, 0),
        ch: 4,
        dabs: std::slice::from_ref(&dab),
        hardness: 1.0,
        opacity: 1.0,
        flow: 1.0,
        tolerance,
        tile: 0,
        selection: None,
        lock_transparent: false,
        alpha: Some(3),
    })
    .unwrap()
}

fn grey(value: f32) -> [f32; 4] {
    [value, value, value, 1.0]
}

#[test]
fn a_single_changed_channel_has_the_same_weight_in_rgb() {
    let source = grey(128.0 / 255.0);
    for channel in 0..3 {
        for (delta, tolerance, paints) in
            [(20.0, 0.05, true), (28.0, 0.10, true), (56.0, 0.20, true), (80.0, 0.30, true), (104.0, 0.40, true), (96.0, 0.40, false)]
        {
            let mut current = source;
            current[channel] += delta / 255.0;
            assert_eq!(written(source, current, tolerance) > 0, paints, "channel {channel}, delta {delta}, Tolerance {tolerance}");
        }
    }
}

#[test]
fn measured_greys_and_red_cross_the_euclidean_threshold() {
    let source = grey(128.0 / 255.0);
    for (levels, tolerance, paints) in
        [(188.0, 0.40, true), (68.0, 0.40, true), (184.0, 0.40, false), (72.0, 0.40, false), (1.0, 0.80, true), (1.0, 0.90, false)]
    {
        assert_eq!(written(source, grey(levels / 255.0), tolerance) > 0, paints, "grey {levels}, Tolerance {tolerance}");
    }
    assert!(written(source, [1.0, 0.0, 0.0, 1.0], 0.86) > 0);
    assert_eq!(written(source, [1.0, 0.0, 0.0, 1.0], 0.87), 0);
}

#[test]
fn colour_requires_strictly_more_than_tolerance_and_zero_always_starts() {
    let source = grey(0.0);
    assert_eq!(written(source, [0.5, 0.0, 0.0, 1.0], 0.5), 0);
    assert!(written(source, [0.5, 0.0, 0.0, 1.0], 0.49) > 0);
    assert!(written(source, source, 0.0) > 0);
}

#[test]
fn alpha_keeps_its_existing_scale_and_inclusive_threshold() {
    let source = grey(0.5);
    assert!(written(source, [0.5, 0.5, 0.5, 0.4], 1.0) > 0);
    assert!(written(source, [0.5, 0.5, 0.5, 0.6], 0.5) > 0);
    assert_eq!(written(source, [0.5, 0.5, 0.5, 0.8], 0.5), 0);
}

#[test]
fn fully_transparent_source_samples_still_do_not_paint() {
    for tolerance in [0.0, 0.1, 1.0] {
        assert_eq!(written([1.0, 0.0, 0.0, 0.0], grey(0.0), tolerance), 0);
    }
}
