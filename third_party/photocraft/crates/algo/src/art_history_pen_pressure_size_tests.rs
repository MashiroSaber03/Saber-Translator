//! #18333: a lighter pen press paints smaller Art History Brush dabs.

use super::{PressureFor, RNG_SEED, StampParams, Style, place_dabs_with_pressure_for, stamp};

const SIZE_ONLY: PressureFor = PressureFor { size: true, opacity: false };

#[test]
fn a_tap_scales_its_dab_diameter_by_pressure_and_keeps_full_strength() {
    let tap = |pressure: f32| {
        let dabs = place_dabs_with_pressure_for(&[[50.5, 50.5, pressure]], 41.0, 0.0, Style::LooseLong, RNG_SEED, SIZE_ONLY).unwrap();
        assert_eq!(dabs.len(), 1);
        dabs[0]
    };
    let full = tap(1.0);
    for pressure in [0.5, 0.25, 0.1] {
        let light = tap(pressure);
        assert!((light.radius - full.radius * pressure).abs() < 1.0e-4, "pressure {pressure}: radius {} against {}", light.radius, full.radius);
        assert_eq!((light.x, light.y, light.theta), (full.x, full.y, full.theta), "pressure {pressure}: only the size changes");
        assert_eq!(light.pressure, 1.0, "pressure {pressure}: size pressure alone leaves the opacity full");
    }
}

#[test]
fn each_event_sizes_the_dabs_it_emits() {
    let ramp = [[8.5, 30.5, 0.1], [40.5, 30.5, 0.4], [72.5, 30.5, 0.7], [104.5, 30.5, 1.0]];
    let sized = place_dabs_with_pressure_for(&ramp, 12.0, 0.0, Style::Dab, RNG_SEED, SIZE_ONLY).unwrap();
    let flat = place_dabs_with_pressure_for(&ramp, 12.0, 0.0, Style::Dab, RNG_SEED, PressureFor::default()).unwrap();
    assert_eq!(sized.len(), flat.len(), "spacing stays the full tip's");
    assert!(sized.windows(2).all(|w| w[0].radius <= w[1].radius), "dabs grow along a rising press");
    assert!(sized.first().unwrap().radius < sized.last().unwrap().radius);
    for (a, b) in sized.iter().zip(&flat) {
        assert_eq!((a.x, a.y, a.theta), (b.x, b.y, b.theta), "positions and angles stay as without pressure");
        assert!(a.radius <= b.radius);
    }
}

/// The columns and rows a soft single tap at `pressure` changes, blue onto black: the mark's
/// width and its length (a tap is one dab).
fn painted_extent(pressure: f32) -> (usize, usize) {
    const SIDE: usize = 64;
    let source = [0.0, 0.0, 1.0, 1.0].repeat(SIDE * SIDE);
    let mut dest = [0.0, 0.0, 0.0, 1.0].repeat(SIDE * SIDE);
    let dabs = place_dabs_with_pressure_for(&[[32.5, 32.5, pressure]], 41.0, 0.0, Style::TightShort, RNG_SEED, SIZE_ONLY).unwrap();
    stamp(&mut StampParams {
        dest: &mut dest,
        dest_w: SIDE,
        dest_h: SIDE,
        dest_origin: (0, 0),
        src: &source,
        src_w: SIDE,
        src_h: SIDE,
        src_origin: (0, 0),
        ch: 4,
        dabs: &dabs,
        hardness: 0.0,
        opacity: 1.0,
        flow: 1.0,
        tolerance: 0.0,
        tile: 16,
        selection: None,
        lock_transparent: false,
        alpha: Some(3),
    })
    .unwrap();
    let painted = |x: usize, y: usize| dest[(y * SIDE + x) * 4 + 2] > 0.0;
    let columns = (0..SIDE).filter(|&x| (0..SIDE).any(|y| painted(x, y))).count();
    let rows = (0..SIDE).filter(|&y| (0..SIDE).any(|x| painted(x, y))).count();
    (columns, rows)
}

#[test]
fn a_half_press_paints_a_mark_about_half_as_wide_and_half_as_long() {
    let (full, half, light) = (painted_extent(1.0), painted_extent(0.5), painted_extent(0.1));
    for (what, full, half, light) in [("width", full.0, half.0, light.0), ("length", full.1, half.1, light.1)] {
        assert!(light < half && half < full, "{what}: {light} < {half} < {full}");
        assert!(half.abs_diff(full / 2) <= 2, "{what}: half press {half} px against full {full} px");
    }
}
