//! #18334: Art History Brush dabs take opacity pressure from their generating event.

use super::{RNG_SEED, StampParams, Style, place_dabs, place_dabs_with_pressure, stamp};

#[test]
fn an_event_uses_one_pressure_for_all_its_dabs_without_changing_geometry() {
    let points = [[12.5, 16.5, 0.25], [68.5, 16.5, 0.5], [96.5, 16.5, 1.5]];
    let dabs = place_dabs_with_pressure(&points, 20.0, 187.5, Style::TightShort, RNG_SEED).unwrap();
    assert_eq!(dabs.iter().map(|dab| dab.pressure).collect::<Vec<_>>(), [0.25, 0.5, 0.5, 1.0]);

    let xy = points.map(|[x, y, _]| [x, y]);
    let previous = place_dabs(&xy, 20.0, 187.5, Style::TightShort, RNG_SEED).unwrap();
    assert_eq!(dabs.len(), previous.len());
    for (with_pressure, full_strength) in dabs.into_iter().zip(previous) {
        assert_eq!(super::Dab { pressure: 1.0, ..with_pressure }, full_strength);
    }
}

/// Stamp a single hard dab from blue onto opaque black and read three inner pixels.
fn blue_values(pressure: f32, opacity: f32) -> [u8; 3] {
    const SIDE: usize = 24;
    let source = [0.0, 0.0, 1.0, 1.0].repeat(SIDE * SIDE);
    let mut dest = [0.0, 0.0, 0.0, 1.0].repeat(SIDE * SIDE);
    let dabs = place_dabs_with_pressure(&[[12.5, 12.5, pressure]], 12.0, 0.0, Style::TightShort, RNG_SEED).unwrap();
    assert_eq!(dabs.len(), 1);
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
        hardness: 1.0,
        opacity,
        flow: 1.0,
        tolerance: 0.0,
        tile: 8,
        selection: None,
        lock_transparent: false,
        alpha: Some(3),
    })
    .unwrap();
    [11, 12, 13].map(|x| (dest[(12 * SIDE + x) * 4 + 2] * 255.0).round() as u8)
}

#[test]
fn hard_dabs_multiply_opacity_by_pressure() {
    for (pressure, opacity, blue) in [(0.5, 0.5, 64), (0.25, 0.5, 32), (1.0, 0.5, 128), (1.5, 0.5, 128), (0.5, 1.0, 128), (0.0, 0.5, 0)] {
        assert_eq!(blue_values(pressure, opacity), [blue; 3], "pressure {pressure}, opacity {opacity}");
    }
}
