//! #17739: the Paint Bucket matches two opaque colours by every channel and by each channel
//! pair's half-difference, as the reference application does, with Lock Transparency off and on.
//! Semi-transparent and transparent seeds and pixels, the other modes and depths, the Magic Wand
//! and the Magic Eraser keep their rule.

use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba};

use super::{BucketAlpha, ColorDistance, Region, wand_region, wand_region_bucket, wand_region_by};
use crate::paint::bucket_fill;

const SEED: [u8; 4] = [100, 100, 100, 255];

/// The issue's colours around the seed at Tolerance 32, each with whether the reference fills it.
const AT_32: [([u8; 4], bool); 12] = [
    ([132, 68, 100, 255], false),
    ([120, 80, 100, 255], false),
    ([116, 100, 83, 255], false),
    ([100, 83, 116, 255], false),
    ([132, 100, 99, 255], false),
    ([116, 83, 100, 255], true),
    ([100, 116, 83, 255], true),
    ([84, 100, 117, 255], true),
    ([132, 99, 100, 255], true),
    ([120, 120, 120, 255], true),
    ([132, 132, 132, 255], true),
    ([101, 99, 100, 255], true),
];

/// The rule as the issue measured it: whether the reference fills `p` from `seed` at Tolerance
/// `t`. Every channel within `t`, and each channel pair's half-difference within `t / 2`, the
/// halves rounded towards minus infinity.
fn reference_fills(p: [i32; 3], seed: [i32; 3], t: i32) -> bool {
    let half = |a: i32, b: i32| (a - b).div_euclid(2);
    let pairs = [(0, 1), (1, 2), (2, 0)].iter().all(|&(i, j)| (half(p[i], p[j]) - half(seed[i], seed[j])).abs() <= t / 2);
    pairs && p.iter().zip(seed).all(|(a, b)| (a - b).abs() <= t)
}

fn bucket(img: &[[u8; 4]], seed: (i32, i32), tolerance: i32, contiguous: bool, anti_alias: bool) -> Region {
    wand_region_bucket(img, Rect::new(0, 0, img.len() as i32, 1), seed, tolerance as f32, contiguous, anti_alias, BucketAlpha::Visible)
        .expect("the seed is in the image")
}

fn filled(region: &Region, x: i32) -> bool {
    region.at(x, 0) == 1.0
}

/// Every colour within ±36 of the seed per channel, in one row: r, g and b each 64..=136, so a
/// colour is at ((r − 64) · 73 + (g − 64)) · 73 + (b − 64).
fn cube() -> Vec<[u8; 4]> {
    let mut img = Vec::with_capacity(73 * 73 * 73);
    for r in 64..=136u8 {
        for g in 64..=136u8 {
            for b in 64..=136u8 {
                img.push([r, g, b, 255]);
            }
        }
    }
    img
}

fn cube_x(colour: [i32; 3]) -> i32 {
    (colour[0] - 64) * 73 * 73 + (colour[1] - 64) * 73 + (colour[2] - 64)
}

#[test]
fn two_opaque_colours_match_by_every_channel_and_by_each_channel_pair() {
    // Contiguous off: the colours in a row beside the seed, each on its own.
    let mut img = vec![SEED];
    img.extend(AT_32.iter().map(|(p, _)| *p));
    let region = bucket(&img, (0, 0), 32, false, false);
    for (i, (p, fills)) in AT_32.iter().enumerate() {
        assert_eq!(filled(&region, 1 + i as i32), *fills, "not contiguous: {p:?}");
    }
    // Contiguous on: each colour next to the seed in its own image, so nothing lies between.
    for (p, fills) in AT_32 {
        let region = bucket(&[SEED, p], (0, 0), 32, true, false);
        assert_eq!(filled(&region, 1), fills, "contiguous: {p:?}");
    }
    // Anti-alias gives a colour outside the rules a fringe at most, never the fill.
    let region = bucket(&[SEED, [132, 68, 100, 255]], (0, 0), 32, false, true);
    assert!(region.at(1, 0) < 1.0, "anti-aliased: {}", region.at(1, 0));
}

#[test]
fn the_bucket_is_the_reference_rule_over_the_whole_cube() {
    // Contiguous off, so the fill of the cube is the rule itself: every colour of the cube, from
    // an even and an odd seed, at even and odd tolerances.
    let img = cube();
    for seed in [[100, 100, 100], [101, 100, 100]] {
        for tolerance in [0, 1, 7, 10, 32, 33, 50, 64] {
            let region = bucket(&img, (cube_x(seed), 0), tolerance, false, false);
            for (i, p) in img.iter().enumerate() {
                let colour = [i32::from(p[0]), i32::from(p[1]), i32::from(p[2])];
                assert_eq!(filled(&region, i as i32), reference_fills(colour, seed, tolerance), "{colour:?} from {seed:?} at Tolerance {tolerance}");
            }
        }
    }
}

#[test]
fn the_cube_fills_as_many_colours_as_the_reference_did() {
    let img = cube();
    for (tolerance, measured) in [(1, 3), (10, 4_941), (32, 140_417), (50, 304_273)] {
        let region = bucket(&img, (cube_x([100, 100, 100]), 0), tolerance, false, false);
        let count = region.mask.iter().filter(|&&m| m == 255).count();
        assert_eq!(count, measured, "Tolerance {tolerance}");
    }
    assert_eq!(
        bucket(&img, (cube_x([101, 100, 100]), 0), 32, false, false).mask.iter().filter(|&&m| m == 255).count(),
        140_481,
        "the odd seed at Tolerance 32"
    );
}

#[test]
fn the_magic_wand_keeps_its_own_rule_on_the_same_cube() {
    // Every channel within Tolerance, as before: 27, 9 261 and 274 625 colours, each more than
    // the Paint Bucket fills.
    let img = cube();
    let area = Rect::new(0, 0, img.len() as i32, 1);
    for (tolerance, wand_count, bucket_count) in [(1, 27, 3), (10, 9_261, 4_941), (32, 274_625, 140_417)] {
        let region = wand_region(&img, area, (cube_x([100, 100, 100]), 0), tolerance as f32, false, false).expect("the seed is in the image");
        assert_eq!(region.mask.iter().filter(|&&m| m == 255).count(), wand_count, "Tolerance {tolerance}");
        assert!(bucket_count < wand_count, "Tolerance {tolerance}: the bucket fills less than the wand");
    }
}

#[test]
fn tolerance_zero_fills_the_exact_colour_and_a_grey_ramp_keeps_its_band() {
    let img = [[100, 100, 100, 255], [100, 100, 101, 255], [99, 100, 100, 255], [100, 100, 100, 255], [101, 101, 101, 255]];
    let region = bucket(&img, (0, 0), 0, false, false);
    for (x, same) in [(0, true), (1, false), (2, false), (3, true), (4, false)] {
        assert_eq!(filled(&region, x), same, "Tolerance 0 at {x}");
    }
    // Grey on grey moves every channel alike, so the channel pairs stay where they were.
    let ramp: Vec<[u8; 4]> = (90..=140).map(|v| [v, v, v, 255]).collect();
    for tolerance in [0, 5, 32] {
        let region = bucket(&ramp, (10, 0), tolerance, false, false);
        for (x, v) in (90..=140i32).enumerate() {
            assert_eq!(filled(&region, x as i32), (v - 100).abs() <= tolerance, "Tolerance {tolerance}, grey {v}");
        }
    }
}

/// Whether a rule fills `pixel` next to `seed` at Tolerance 32, with the fill contiguous and not.
fn fills_next_to(seed: [u8; 4], pixel: [u8; 4], rule: impl Fn(&[[u8; 4]], (i32, i32), bool) -> Option<Region>) -> [bool; 2] {
    let mut out = [false; 2];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = filled(&rule(&[seed, pixel], (0, 0), i != 0).expect("the seed is in the image"), 1);
    }
    out
}

#[test]
fn the_unmeasured_cases_keep_the_largest_channel_difference() {
    // Every channel within 32 of the seed, but red and green 32 apart: the Paint Bucket's opaque
    // rule leaves it. The cases that were not measured keep filling it.
    let opposite = [132, 68, 100, 255];
    let measured = |img: &[[u8; 4]], seed: (i32, i32), contiguous: bool| Some(bucket(img, seed, 32, contiguous, false));
    assert_eq!(fills_next_to(SEED, opposite, measured), [false; 2], "two opaque colours");

    let band =
        |img: &[[u8; 4]], seed: (i32, i32), contiguous: bool| wand_region_bucket(img, Rect::new(0, 0, 2, 1), seed, 32.0, contiguous, false, BucketAlpha::Band);
    assert_eq!(fills_next_to(SEED, opposite, band), [true; 2], "the other modes and depths");
    assert_eq!(fills_next_to([100, 100, 100, 60], [132, 68, 100, 200], measured), [true; 2], "a semi-transparent seed");
    assert_eq!(fills_next_to(SEED, [132, 68, 100, 128], measured), [true; 2], "a semi-transparent pixel");
    // The Magic Wand and the Magic Eraser keep their rules: the wand fills it; the eraser's spread
    // of {0, 32, −32, 0} is 64, past the Tolerance, while {0, 20, 20, 20} is within it.
    let wand = |img: &[[u8; 4]], seed: (i32, i32), contiguous: bool| wand_region(img, Rect::new(0, 0, 2, 1), seed, 32.0, contiguous, false);
    assert_eq!(fills_next_to(SEED, opposite, wand), [true; 2], "the Magic Wand");
    let eraser = |img: &[[u8; 4]], seed: (i32, i32), contiguous: bool| {
        wand_region_by(img, Rect::new(0, 0, 2, 1), seed, 32.0, contiguous, false, None, ColorDistance::Spread)
    };
    assert_eq!(fills_next_to(SEED, opposite, eraser), [false; 2], "the Magic Eraser");
    assert_eq!(fills_next_to(SEED, [120, 120, 120, 255], eraser), [true; 2], "a colour the eraser does fill");
}

/// Whether each pixel of the `width`-wide `img` took the fill of a Paint Bucket click at `seed`
/// with Tolerance `tolerance`, with Lock Transparency as `lock`.
fn took_the_fill(format: PixelFormat, width: usize, img: &[[u8; 4]], seed: (i32, i32), tolerance: i32, lock: bool) -> Vec<bool> {
    let mut s = Surface::new(format);
    for (i, c) in img.iter().enumerate() {
        s.write_pixel((i % width) as i32, (i / width) as i32, &from_rgba(&format, c.map(|v| f32::from(v) / 255.0)));
    }
    let before: Vec<[f32; 4]> = (0..img.len()).map(|i| pixel_at(&s, width, i)).collect();
    assert!(bucket_fill(
        &mut s,
        Rect::new(0, 0, width as i32, (img.len() / width) as i32),
        seed,
        tolerance as f32,
        false,
        false,
        [1.0, 0.0, 0.0, 1.0],
        1.0,
        None,
        lock
    ));
    (0..img.len()).map(|i| pixel_at(&s, width, i) != before[i]).collect()
}

/// Pixel `i` of the `width`-wide surface, in reading order.
fn pixel_at(s: &Surface, width: usize, i: usize) -> [f32; 4] {
    s.rgba((i % width) as i32, (i / width) as i32)
}

#[test]
fn a_locked_fill_matches_opaque_colours_as_an_unlocked_fill_does() {
    // With Lock Transparency on, an opaque image fills as it does with it off, at 8 and at 16
    // bits: the issue's colours at Tolerance 32.
    let mut img = vec![SEED];
    img.extend(AT_32.iter().map(|(p, _)| *p));
    for format in [PixelFormat::RGBA8, PixelFormat::RGBA16] {
        let unlocked = took_the_fill(format, img.len(), &img, (0, 0), 32, false);
        let locked = took_the_fill(format, img.len(), &img, (0, 0), 32, true);
        assert_eq!(locked, unlocked, "{format:?}");
        for (i, (p, fills)) in AT_32.iter().enumerate() {
            assert_eq!(locked[1 + i], *fills, "locked, {format:?}: {p:?}");
        }
    }
}

#[test]
fn a_locked_fill_keeps_the_alpha_band_of_a_semi_transparent_seed() {
    // #17733's image: pixel (x, y) is grey 100 + (x − 60) at alpha y. A locked fill with a
    // semi-transparent seed was not measured, so it matches as the unmeasured class does.
    let width = 121;
    let img: Vec<[u8; 4]> = (0..=255u8).flat_map(|y| (0..width).map(move |x| [(40 + x) as u8, (40 + x) as u8, (40 + x) as u8, y])).collect();
    let area = Rect::new(0, 0, width as i32, 256);
    for alpha in [1, 40, 128, 254] {
        let seed = (60, alpha);
        let band = wand_region_bucket(&img, area, seed, 32.0, false, false, BucketAlpha::Band).expect("the seed is in the image");
        let locked = wand_region_bucket(&img, area, seed, 32.0, false, false, BucketAlpha::Locked).expect("the seed is in the image");
        assert_eq!(locked.mask, band.mask, "seed alpha {alpha}: the two classes match alike");
        // Through the fill as well: a locked RGB/8 fill takes the pixels of the band.
        let expected: Vec<bool> = (0..img.len()).map(|i| band.at((i % width) as i32, (i / width) as i32) == 1.0).collect();
        assert_eq!(took_the_fill(PixelFormat::RGBA8, width, &img, seed, 32, true), expected, "seed alpha {alpha}");
    }
}
