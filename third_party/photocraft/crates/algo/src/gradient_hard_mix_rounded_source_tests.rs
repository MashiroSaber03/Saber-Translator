use photocraft_color::{PixelFormat, blend, dither_noise};
use photocraft_raster::Surface;

use super::{BlendMode, FillMode, GradientShape, Rect, paint_gradient, sample_stops, tool_gradient_t};

const WIDTH: i32 = 2560;
const STOPS: [(f32, [f32; 4]); 2] = [(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])];

fn row(format: PixelFormat, base: u8, mode: BlendMode, dither: bool) -> Surface {
    let mut surface = Surface::new(format);
    let area = Rect::new(0, 0, WIDTH, 1);
    let gray = f32::from(base) / 255.0;
    surface.fill_rect(area, &[gray, gray, gray, 1.0]);
    paint_gradient(&mut surface, area, (0.0, 0.0), (WIDTH as f32, 0.0), GradientShape::Linear, &STOPS, false, 1.0, FillMode::Blend(mode), dither, None, false);
    surface
}

#[test]
fn gradient_hard_mix_switches_at_the_normal_ramp_byte_boundary() {
    let normal = row(PixelFormat::RGBA8, 0, BlendMode::Normal, false);
    for (base, first_white) in [(128, 127), (100, 156)] {
        let hard_mix = row(PixelFormat::RGBA8, base, BlendMode::HardMix, false);
        let mut saw = [0usize; 2];
        for x in 0..WIDTH {
            let normal_level = (normal.pixel(x, 0)[0] * 255.0).round() as u8;
            let white = normal_level >= first_white;
            assert_eq!(hard_mix.pixel(x, 0)[0], f32::from(u8::from(white)), "base {base}, x={x}, normal {normal_level}");
            if normal_level == first_white - 1 || normal_level == first_white {
                saw[usize::from(white)] += 1;
            }
        }
        assert!(saw.into_iter().all(|pixels| pixels > 1), "both tested colour runs have more than one pixel");
    }
}

#[test]
fn dithering_deep_rgb_and_other_modes_keep_the_existing_float_composite() {
    for (format, mode, dither) in [
        (PixelFormat::RGBA8, BlendMode::HardMix, true),
        (PixelFormat::RGBA16, BlendMode::HardMix, false),
        (PixelFormat::RGBA32F, BlendMode::HardMix, false),
        (PixelFormat::RGBA8, BlendMode::Multiply, false),
    ] {
        let actual = row(format, 100, mode, dither);
        let mut expected = Surface::new(format);
        expected.write_pixel(0, 0, &[100.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0, 1.0]);
        let base = expected.rgba(0, 0);
        for x in 0..WIDTH {
            let t = tool_gradient_t(GradientShape::Linear, (0.0, 0.0), (WIDTH as f32, 0.0), x as f32 - 0.5, -0.5);
            let mut color = sample_stops(&STOPS, t);
            if dither {
                let noise = (dither_noise(x, 0) - 0.5) / 255.0;
                for channel in &mut color[..3] {
                    *channel = (*channel + noise).clamp(0.0, 1.0);
                }
            }
            expected.write_pixel(x, 0, &blend::composite(mode, base, color, 1.0));
            assert_eq!(actual.pixel(x, 0), expected.pixel(x, 0), "{format:?} {mode:?}, dither={dither}, x={x}");
        }
    }
}
