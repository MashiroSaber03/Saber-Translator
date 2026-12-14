//! #18662: in CMYK the Gradient tool blends on the inks (`v = 1 − ink`, all four channels), not
//! through RGB and a new separation.

use photocraft_color::blend::{blend_channel, blend_rgb};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_raster::Surface;

use super::{BlendMode, FillMode, GradientShape, Rect, paint_gradient};

const W: i32 = 48;

/// Base inks, one row each: red, grey, a warm colour, a green, rich black, white paper.
const BASES: [[f32; 4]; 6] = [[0.0, 1.0, 1.0, 0.0], [0.4, 0.3, 0.3, 0.1], [0.1, 0.55, 0.8, 0.05], [0.75, 0.1, 0.65, 0.2], [0.7, 0.6, 0.5, 0.9], [0.0; 4]];

fn format(sample: SampleType) -> PixelFormat {
    PixelFormat { mode: ColorMode::Cmyk, sample, alpha: true }
}

fn gradient(s: &mut Surface, mode: BlendMode, locked: bool) {
    let a = [30.0 / 255.0, 120.0 / 255.0, 220.0 / 255.0, 1.0];
    let b = [240.0 / 255.0, 200.0 / 255.0, 40.0 / 255.0, 1.0];
    let rows = BASES.len() as i32;
    paint_gradient(
        s,
        Rect::new(0, 0, W, rows),
        (0.0, 0.0),
        (W as f32, 0.0),
        GradientShape::Linear,
        &[(0.0, a), (1.0, b)],
        false,
        1.0,
        FillMode::Blend(mode),
        false,
        None,
        locked,
    );
}

fn base(sample: SampleType, alpha: f32) -> Surface {
    let mut s = Surface::new(format(sample));
    for (y, inks) in BASES.iter().enumerate() {
        s.fill_rect(Rect::new(0, y as i32, W, y as i32 + 1), &[inks[0], inks[1], inks[2], inks[3], alpha]);
    }
    s
}

/// The gradient's own inks: the same gradient laid in Normal on transparency.
fn source(sample: SampleType) -> Surface {
    let mut s = Surface::new(format(sample));
    gradient(&mut s, BlendMode::Normal, false);
    s
}

fn inks(s: &Surface, x: i32, y: i32) -> [f32; 4] {
    let p = s.pixel(x, y);
    [p[0], p[1], p[2], p[3]]
}

fn v(inks: [f32; 4]) -> [f32; 4] {
    inks.map(|i| 1.0 - i)
}

fn tolerance(sample: SampleType) -> f32 {
    if sample == SampleType::U8 { 0.01 } else { 1e-4 }
}

/// Runs `mode` over every base row in 8 and 16 bit and checks each pixel's inks against
/// `expected(base v, source v)` (in `v`).
fn check(mode: BlendMode, expected: impl Fn([f32; 4], [f32; 4]) -> [f32; 4]) {
    for sample in [SampleType::U8, SampleType::U16] {
        let src = source(sample);
        let before = base(sample, 1.0);
        let mut out = before.clone();
        gradient(&mut out, mode, false);
        for y in 0..BASES.len() as i32 {
            for x in 0..W {
                let want = expected(v(inks(&before, x, y)), v(inks(&src, x, y))).map(|c| 1.0 - c.clamp(0.0, 1.0));
                let got = inks(&out, x, y);
                for c in 0..4 {
                    assert!((got[c] - want[c]).abs() <= tolerance(sample), "{mode:?} {sample:?} at ({x}, {y}) channel {c}: {got:?}, want {want:?}");
                }
                assert_eq!(out.pixel(x, y)[4], 1.0);
            }
        }
    }
}

#[test]
fn separable_modes_use_the_rgb_formula_on_each_ink() {
    use BlendMode::*;
    for mode in [
        Darken,
        Multiply,
        ColorBurn,
        LinearBurn,
        Lighten,
        Screen,
        ColorDodge,
        LinearDodge,
        Overlay,
        SoftLight,
        HardLight,
        VividLight,
        LinearLight,
        PinLight,
        Difference,
        Exclusion,
        Subtract,
        Divide,
    ] {
        check(mode, |b, s| std::array::from_fn(|i| blend_channel(mode, b[i], s[i])));
    }
    check(HardMix, |b, s| std::array::from_fn(|i| if b[i] + s[i] > 1.0 + 1e-6 { 1.0 } else { 0.0 }));
}

#[test]
fn hue_saturation_and_color_keep_the_base_k_and_luminosity_takes_the_source_k() {
    let cmy = |c: [f32; 4]| [c[0], c[1], c[2]];
    for mode in [BlendMode::Hue, BlendMode::Saturation, BlendMode::Color, BlendMode::Luminosity] {
        check(mode, |b, s| {
            let out = blend_rgb(mode, cmy(b), cmy(s));
            let k = if mode == BlendMode::Luminosity { s[3] } else { b[3] };
            [out[0], out[1], out[2], k]
        });
    }
}

#[test]
fn darker_and_lighter_color_pick_the_whole_pixel_by_ink_luminosity() {
    let lum = |c: [f32; 4]| (0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]) * c[3];
    check(BlendMode::DarkerColor, |b, s| if lum(s) < lum(b) { s } else { b });
    check(BlendMode::LighterColor, |b, s| if lum(s) > lum(b) { s } else { b });
}

#[test]
fn hard_mix_tie_gives_full_ink_in_16_bit() {
    let sample = SampleType::U16;
    let src = source(sample);
    // Each base pixel is the exact complement of the gradient's inks there: b + s is full in v.
    let mut out = Surface::new(format(sample));
    for x in 0..W {
        let s = inks(&src, x, 0);
        out.write_pixel(x, 0, &[1.0 - s[0], 1.0 - s[1], 1.0 - s[2], 1.0 - s[3], 1.0]);
    }
    gradient(&mut out, BlendMode::HardMix, false);
    for x in 0..W {
        assert_eq!(inks(&out, x, 0), [1.0; 4], "at x {x}");
    }
}

/// Source-over: `(1 − αb) · s + αb · B(b, s)` in v and an opaque result; with Lock Transparent
/// Pixels the colour is `B(b, s)` and the alpha stays.
#[test]
fn half_transparent_base_mixes_the_source_and_the_blend_in_v() {
    let sample = SampleType::U16;
    let ab = 0.5;
    let src = source(sample);
    for locked in [false, true] {
        let before = base(sample, ab);
        let mut out = before.clone();
        gradient(&mut out, BlendMode::Multiply, locked);
        let weight = if locked { 1.0 } else { ab };
        for y in 0..BASES.len() as i32 {
            for x in 0..W {
                let (b, s) = (v(inks(&before, x, y)), v(inks(&src, x, y)));
                let want: [f32; 4] = std::array::from_fn(|i| 1.0 - ((1.0 - weight) * s[i] + weight * b[i] * s[i]));
                let got = inks(&out, x, y);
                for c in 0..4 {
                    assert!((got[c] - want[c]).abs() <= 1e-4, "locked {locked} at ({x}, {y}) channel {c}: {got:?}, want {want:?}");
                }
                assert_eq!(out.pixel(x, y)[4], if locked { before.pixel(x, y)[4] } else { 1.0 });
            }
        }
    }
}
