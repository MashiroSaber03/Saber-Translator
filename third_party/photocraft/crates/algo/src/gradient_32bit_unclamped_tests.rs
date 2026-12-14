//! #18661: in a 32-bit RGB document the gradient's blend modes are the plain formulas on the stored floats, with nothing
//! clamped: Linear Dodge `b + s`, Subtract `b − s`, Divide `b / s` (a source of exactly 0 gives `b × 2^39`, a base of 0
//! gives 0), and Hue, Saturation, Color and Luminosity without ClipColor. 8-bit documents keep today's clamped results.

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use super::{BlendMode, FillMode, GradientShape, Rect, paint_gradient};

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREY: [f32; 4] = [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0];
/// G1, black to white.
const G1: [[f32; 4]; 2] = [[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]];
/// G2, (30,120,220) to (240,200,40).
const G2: [[f32; 4]; 2] = [[30.0 / 255.0, 120.0 / 255.0, 220.0 / 255.0, 1.0], [240.0 / 255.0, 200.0 / 255.0, 40.0 / 255.0, 1.0]];

/// Band A (red) on row 0 and band B (grey 128) on row 1, 800 px wide, with `gradient` drawn from x 100 to x 700 in `mode`.
fn drawn(format: PixelFormat, mode: BlendMode, gradient: [[f32; 4]; 2]) -> Surface {
    let mut surface = Surface::new(format);
    surface.fill_rect(Rect::new(0, 0, 800, 1), &RED);
    surface.fill_rect(Rect::new(0, 1, 800, 2), &GREY);
    let stops = [(0.0, gradient[0]), (1.0, gradient[1])];
    paint_gradient(
        &mut surface,
        Rect::new(0, 0, 800, 2),
        (100.0, 0.0),
        (700.0, 0.0),
        GradientShape::Linear,
        &stops,
        false,
        1.0,
        FillMode::Blend(mode),
        false,
        None,
        false,
    );
    surface
}

fn rgb(s: &Surface, x: i32, y: i32) -> [f32; 3] {
    let p = s.pixel(x, y);
    [p[0], p[1], p[2]]
}

fn assert_near(actual: [f32; 3], expected: [f32; 3], tolerance: f32, case: &str) {
    for i in 0..3 {
        let scale = expected[i].abs().max(1.0);
        assert!((actual[i] - expected[i]).abs() <= tolerance * scale, "{case}: {actual:?}, expected {expected:?}");
    }
}

#[test]
fn add_subtract_and_divide_keep_values_outside_0_to_1() {
    let f = PixelFormat::RGBA32F;
    let add = drawn(f, BlendMode::LinearDodge, G1);
    assert_near(rgb(&add, 750, 0), [2.0, 1.0, 1.0], 1e-5, "Linear Dodge, band A, x 750");
    assert_near(rgb(&add, 750, 1), [1.502; 3], 1e-3, "Linear Dodge, band B, x 750");
    let sub = drawn(f, BlendMode::Subtract, G1);
    assert_near(rgb(&sub, 750, 0), [0.0, -1.0, -1.0], 1e-5, "Subtract, band A, x 750");
    assert_near(rgb(&sub, 750, 1), [-0.498; 3], 1e-3, "Subtract, band B, x 750");
    let div = drawn(f, BlendMode::Divide, G1);
    // A source of exactly 0 (G1's black before the start): b × 2^39; a base of 0 stays 0.
    let big = 2f32.powi(39);
    assert_near(rgb(&div, 50, 0), [big, 0.0, 0.0], 1e-3, "Divide by 0, band A, x 50");
    assert_near(rgb(&div, 50, 1), [GREY[0] * big; 3], 1e-3, "Divide by 0, band B, x 50");
    // Inside the ramp each channel is b / s on the source the same draw lays in Normal.
    let normal = drawn(f, BlendMode::Normal, G2);
    let (div, add) = (drawn(f, BlendMode::Divide, G2), drawn(f, BlendMode::LinearDodge, G2));
    for x in [150, 280, 400, 650] {
        let s = rgb(&normal, x, 0);
        assert_near(rgb(&div, x, 0), [RED[0] / s[0], 0.0, 0.0], 1e-5, &format!("Divide, band A, x {x}"));
        let expected: [f32; 3] = std::array::from_fn(|i| RED[i] + s[i]);
        assert_near(rgb(&add, x, 0), expected, 1e-5, &format!("Linear Dodge, band A, x {x}"));
    }
}

#[test]
fn hue_saturation_color_and_luminosity_skip_clip_color() {
    let f = PixelFormat::RGBA32F;
    let cases = [
        (BlendMode::Hue, [-0.089, 0.384, 0.911], [0.528, 0.328, -0.472]),
        (BlendMode::Saturation, [0.822, 0.076, 0.076], [0.849, 0.065, 0.065]),
        (BlendMode::Color, [0.010, 0.363, 0.755], [0.479, 0.322, -0.305]),
        (BlendMode::Luminosity, [1.108, 0.108, 0.108], [1.462, 0.462, 0.462]),
    ];
    for (mode, at_50, at_750) in cases {
        let s = drawn(f, mode, G2);
        assert_near(rgb(&s, 50, 0), at_50, 0.002, &format!("{mode:?}, band A, x 50"));
        assert_near(rgb(&s, 750, 0), at_750, 0.002, &format!("{mode:?}, band A, x 750"));
    }
}

#[test]
fn eight_bit_documents_stay_clamped() {
    let f = PixelFormat::RGBA8;
    assert_eq!(rgb(&drawn(f, BlendMode::LinearDodge, G1), 750, 0), [1.0, 1.0, 1.0]);
    assert_eq!(rgb(&drawn(f, BlendMode::Subtract, G1), 750, 0), [0.0, 0.0, 0.0]);
    let hue = rgb(&drawn(f, BlendMode::Hue, G2), 50, 0);
    assert!(hue.iter().all(|v| (0.0..=1.0).contains(v)), "{hue:?}");
}

#[test]
fn a_transparent_backdrop_takes_the_gradient_colour() {
    // A fully transparent pixel can still hold a huge colour; Divide by the gradient overflows it, and the
    // source-over must not carry that into the opaque result.
    let mut surface = Surface::new(PixelFormat::RGBA32F);
    surface.fill_rect(Rect::new(0, 0, 800, 1), &[f32::MAX, 1.0, 1.0, 0.0]);
    let stops = [(0.0, G2[0]), (1.0, G2[1])];
    let mut normal = Surface::new(PixelFormat::RGBA32F);
    for (s, mode) in [(&mut surface, BlendMode::Divide), (&mut normal, BlendMode::Normal)] {
        paint_gradient(
            s,
            Rect::new(0, 0, 800, 1),
            (100.0, 0.0),
            (700.0, 0.0),
            GradientShape::Linear,
            &stops,
            false,
            1.0,
            FillMode::Blend(mode),
            false,
            None,
            false,
        );
    }
    for x in [50, 400, 750] {
        let p = surface.pixel(x, 0);
        assert!(p.iter().all(|v| v.is_finite()), "x {x}: {p:?}");
        assert_near(rgb(&surface, x, 0), rgb(&normal, x, 0), 1e-5, &format!("Divide over transparent, x {x}"));
        assert_eq!(p[3], 1.0, "x {x}");
    }
}

#[test]
fn a_locked_transparent_backdrop_keeps_a_finite_hidden_colour() {
    // Lock Transparent Pixels keeps the alpha at 0 and still writes a colour: Divide by the gradient overflows the huge
    // hidden one, and the stored colour must stay finite or it becomes NaN once the pixel is flattened.
    let mut surface = Surface::new(PixelFormat::RGBA32F);
    surface.fill_rect(Rect::new(0, 0, 800, 1), &[f32::MAX, 1.0, 1.0, 0.0]);
    let stops = [(0.0, G2[0]), (1.0, G2[1])];
    paint_gradient(
        &mut surface,
        Rect::new(0, 0, 800, 1),
        (100.0, 0.0),
        (700.0, 0.0),
        GradientShape::Linear,
        &stops,
        false,
        1.0,
        FillMode::Blend(BlendMode::Divide),
        false,
        None,
        true,
    );
    for x in [50, 400, 750] {
        let p = surface.pixel(x, 0);
        assert!(p.iter().all(|v| v.is_finite()), "x {x}: {p:?}");
        assert_eq!(p[3], 0.0, "x {x}: the locked alpha stays");
    }
}
