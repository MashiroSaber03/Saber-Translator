use std::cmp::Ordering;

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use super::{BlendMode, FillMode, GradientShape, Rect, paint_gradient};

#[test]
fn gradient_hard_mix_matches_all_u8_pairs_and_uses_each_rgb_channel() {
    let mut surface = Surface::new(PixelFormat::RGBA8);
    for base in 0..256 {
        let gray = base as f32 / 255.0;
        surface.fill_rect(Rect::new(0, base, 256, base + 1), &[gray, gray, gray, 1.0]);
    }
    let blue = 200.0 / 255.0;
    paint_gradient(
        &mut surface,
        Rect::new(0, 0, 256, 256),
        (-0.5, 0.0),
        (254.5, 0.0),
        GradientShape::Linear,
        &[(0.0, [0.0, 1.0, blue, 1.0]), (1.0, [1.0, 0.0, blue, 1.0])],
        false,
        1.0,
        FillMode::Blend(BlendMode::HardMix),
        false,
        None,
        false,
    );
    for base in 0..256 {
        for source in 0..256 {
            let expected = [source, 255 - source, 200].map(|channel| match (base + channel).cmp(&255) {
                Ordering::Less => 0.0,
                Ordering::Greater => 1.0,
                Ordering::Equal => f32::from(u8::from(channel < 128)),
            });
            let actual = surface.pixel(source, base);
            assert_eq!(actual[..3], expected, "base {base}, red source {source}");
            assert_eq!(actual[3], 1.0);
        }
    }
}

#[test]
fn gradient_hard_mix_preserves_source_over_and_locked_alpha() {
    for locked in [false, true] {
        let mut surface = Surface::new(PixelFormat::RGBA8);
        surface.write_pixel(1, 0, &[127.0 / 255.0, 127.0 / 255.0, 127.0 / 255.0, 128.0 / 255.0]);
        let color = [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0];
        paint_gradient(
            &mut surface,
            Rect::new(0, 0, 2, 1),
            (0.0, 0.0),
            (1.0, 0.0),
            GradientShape::Linear,
            &[(0.0, color), (1.0, color)],
            false,
            0.5,
            FillMode::Blend(BlendMode::HardMix),
            false,
            None,
            locked,
        );
        let byte = |x, channel: usize| (surface.pixel(x, 0)[channel] * 255.0).round() as u8;
        if locked {
            assert_eq!(byte(0, 3), 0);
            assert_eq!((byte(1, 0), byte(1, 3)), (64, 128));
        } else {
            assert_eq!((byte(0, 0), byte(0, 3)), (128, 128));
            assert_eq!((byte(1, 0), byte(1, 3)), (85, 192));
        }
    }
}
