use photocraft_geom::Rect;

use super::{ellipse_surface, feather};

#[test]
fn feathered_ellipse_matches_measured_edge_coverage() {
    const WIDTH: usize = 400;
    const HEIGHT: usize = 350;
    let area = Rect::new(0, 0, WIDTH as i32, HEIGHT as i32);
    let mask = ellipse_surface(Rect::new(100, 100, 300, 250), area, true).read_region(area);
    for (radius, x, expected) in [
        (0.2, 99, &[9_u8, 244][..]),
        (0.5, 99, &[54, 198][..]),
        (1.0, 97, &[2, 20, 78, 173, 234, 253][..]),
        (2.0, 95, &[2, 9, 25, 55, 96, 154, 197, 228, 245, 253][..]),
    ] {
        let output = feather(&mask, WIDTH, HEIGHT, radius);
        let level = |v: f32| (v * 255.0).round() as u8;
        for (offset, expected) in expected.iter().enumerate() {
            let got = level(output[175 * WIDTH + x + offset]);
            assert!(got.abs_diff(*expected) <= 5, "radius {radius}, x {}: {got} vs {expected}", x + offset);
        }
        if radius == 0.2 {
            let mut bounds = Rect::EMPTY;
            for (i, sample) in output.into_iter().enumerate() {
                if level(sample) != 0 {
                    let x = (i % WIDTH) as i32;
                    let y = (i / WIDTH) as i32;
                    bounds = bounds.union(&Rect::new(x, y, x + 1, y + 1));
                }
            }
            assert_eq!(bounds, Rect::new(99, 99, 301, 251));
        }
    }
}
