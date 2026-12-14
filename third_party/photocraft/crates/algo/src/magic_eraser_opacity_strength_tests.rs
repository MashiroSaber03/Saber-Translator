//! #18069: in 8-bit RGB the Magic Eraser's Opacity percent becomes a strength in 255 steps, round(percent × 2.55) / 255,
//! as measured in the reference application. Three clicks at 50 % leave alpha 127, 63, 31, where percent / 100 left
//! 128, 64, 32. The values below are the measured ones, with Anti-alias off.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use super::{magic_erase, opacity_strength};
use crate::selection::Region;

/// The background colour of the measurements, as 8-bit RGB.
const BACKGROUND: [u8; 3] = [0, 255, 128];

fn block_rect() -> Rect {
    Rect::new(0, 0, 8, 8)
}

fn unit(v: u8) -> f32 {
    f32::from(v) / 255.0
}

/// An 8-bit RGB layer whose block is `rgba`.
fn block(rgba: [u8; 4]) -> Surface {
    let mut s = Surface::new(PixelFormat::RGBA8);
    s.fill_rect(block_rect(), &rgba.map(unit));
    s
}

/// One click at `percent` Opacity that takes the whole block: the wand's region with Anti-alias off. With `locked`,
/// the layer has Lock transparent pixels on and the click paints toward [`BACKGROUND`].
fn click(s: &mut Surface, percent: f32, locked: bool) {
    let region = Region { bbox: block_rect(), mask: vec![255; 64] };
    let lock = locked.then(|| BACKGROUND.map(unit));
    let strength = opacity_strength(percent, ColorMode::Rgb, SampleType::U8);
    magic_erase(s, &region, strength, None, lock.as_ref().map(|c| c.as_slice()));
}

/// A pixel of the block, as the layer's bytes.
fn pixel(s: &Surface) -> [u8; 4] {
    let bytes = s.to_interleaved(Rect::new(3, 3, 4, 4));
    [bytes[0], bytes[1], bytes[2], bytes[3]]
}

#[test]
fn three_clicks_step_alpha_in_255ths_and_keep_the_colour() {
    for (percent, alphas) in [(50.0, [127, 63, 31]), (25.0, [191, 143, 107])] {
        let mut s = block([200, 40, 40, 255]);
        for (n, alpha) in alphas.into_iter().enumerate() {
            click(&mut s, percent, false);
            assert_eq!(pixel(&s), [200, 40, 40, alpha], "Opacity {percent}, click {}", n + 1);
        }
    }
}

#[test]
fn under_the_lock_the_colour_steps_toward_the_background_and_alpha_stays() {
    let at_25 = (25.0, [200, 40, 40], [[150, 94, 62], [112, 134, 79], [84, 164, 91]]);
    let at_50 = (50.0, [220, 30, 30], [[110, 143, 79], [55, 199, 104], [27, 227, 116]]);
    for (percent, [r, g, b], clicks) in [at_25, at_50] {
        let mut s = block([r, g, b, 255]);
        for (n, [r, g, b]) in clicks.into_iter().enumerate() {
            click(&mut s, percent, true);
            assert_eq!(pixel(&s), [r, g, b, 255], "Opacity {percent}, click {}", n + 1);
        }
    }
    // A half-transparent pixel keeps its alpha too.
    let mut s = block([200, 40, 40, 128]);
    click(&mut s, 50.0, true);
    assert_eq!(pixel(&s)[3], 128);
}

#[test]
fn full_opacity_still_erases_to_nothing_or_fills_the_background() {
    let mut s = block([200, 40, 40, 255]);
    click(&mut s, 100.0, false);
    assert_eq!(pixel(&s)[3], 0);
    let mut s = block([200, 40, 40, 255]);
    click(&mut s, 100.0, true);
    let [r, g, b] = BACKGROUND;
    assert_eq!(pixel(&s), [r, g, b, 255]);
}

/// Only 8-bit RGB is measured: the other depths and colour modes keep the strength they had, percent / 100.
#[test]
fn unmeasured_depths_and_modes_keep_the_plain_percent() {
    let unmeasured = [
        (ColorMode::Rgb, SampleType::U16),
        (ColorMode::Rgb, SampleType::F32),
        (ColorMode::Grayscale, SampleType::U8),
        (ColorMode::Cmyk, SampleType::U8),
        (ColorMode::Lab, SampleType::U8),
    ];
    for (mode, depth) in unmeasured {
        for percent in [25.0, 50.0, 70.0] {
            assert_eq!(opacity_strength(percent, mode, depth), percent / 100.0, "{mode:?} {depth:?} at {percent}");
        }
    }
}
