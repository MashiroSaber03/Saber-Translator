//! #17758: a 2 or 3 px Pencil tip is always the full square, whatever angle, roundness and hardness.
//! The tests run on an 8-bit target; a 32-bit RGB target follows the measured #17560 rule instead.

use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use crate::StrokePoint;
use crate::brush::BrushSettings;
use crate::render::render_stroke;

fn paint(size: f32, angle_deg: f32, roundness: f32, hardness: f32) -> (Surface, Rect) {
    paint_in(PixelFormat::RGBA8, size, angle_deg, roundness, hardness)
}

fn paint_in(format: PixelFormat, size: f32, angle_deg: f32, roundness: f32, hardness: f32) -> (Surface, Rect) {
    let b = BrushSettings {
        aliased: true,
        size,
        angle: angle_deg,
        roundness,
        hardness,
        pressure_size: false,
        spacing: 1.0,
        spacing_enabled: false,
        ..BrushSettings::default()
    };
    let mut s = Surface::new(format);
    // Even sizes snap to a corner; centre the dab so the square lands on integer pixels.
    let (x, y) = if (size.round() as i32) % 2 == 0 { (8.0, 8.0) } else { (8.5, 8.5) };
    let damage = render_stroke(&mut s, &b, &[StrokePoint::new(x, y, 1.0)], None, false, 1.0);
    (s, damage)
}

fn painted_count(s: &Surface, r: Rect) -> usize {
    let mut n = 0;
    for y in r.y0..r.y1 {
        for x in r.x0..r.x1 {
            let a = s.rgba(x, y)[3];
            if a > 0.0 {
                assert!((a - 1.0).abs() < 1e-5, "partial alpha at ({x},{y}): {a}");
                n += 1;
            }
        }
    }
    n
}

#[test]
fn size_2_and_3_fill_the_full_square_for_every_shape_and_hardness() {
    let shapes = [(0.0, 1.0), (45.0, 1.0), (0.0, 0.5), (45.0, 0.5), (30.0, 0.25)];
    for hardness in [1.0, 0.5, 0.0] {
        for (angle, roundness) in shapes {
            let (s2, r2) = paint(2.0, angle, roundness, hardness);
            assert_eq!(painted_count(&s2, r2), 4, "size 2 angle={angle} roundness={roundness} hardness={hardness}");
            let (s3, r3) = paint(3.0, angle, roundness, hardness);
            assert_eq!(painted_count(&s3, r3), 9, "size 3 angle={angle} roundness={roundness} hardness={hardness}");
        }
    }
}

#[test]
fn size_2_at_roundness_50_leaves_a_mark() {
    let (s, r) = paint(2.0, 0.0, 0.5, 1.0);
    assert!(painted_count(&s, r) > 0);
}

#[test]
fn size_2_and_4_paint_nothing_on_a_32_bit_target() {
    // #17560: the reference's 32-bit aliased round tip is two and a half pixels smaller, so these sizes leave no pixel.
    for size in [2.0, 4.0] {
        let (s, r) = paint_in(PixelFormat::RGBA32F, size, 0.0, 1.0, 1.0);
        assert_eq!(painted_count(&s, r), 0, "size {size} on 32-bit");
    }
}
