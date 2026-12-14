use photocraft_geom::Rect;

use super::{BucketAlpha, ColorDistance, WandBound, WandMatch, WandPixels, wand_region, wand_region_bucket, wand_region_by, wand_region_on};

const AREA: Rect = Rect { x0: 0, y0: 0, x1: 121, y1: 256 };

fn grid() -> Vec<[u8; 4]> {
    (0..256).flat_map(|alpha| (0..121).map(move |x| [(40 + x) as u8, (40 + x) as u8, (40 + x) as u8, alpha as u8])).collect()
}

fn expected(x: i32, y: i32, seed_alpha: i32, tolerance: i32) -> bool {
    if seed_alpha == 0 { y == 0 } else { y != 0 && (x - 60).abs() <= tolerance }
}

#[test]
fn visible_seeds_cross_all_nonzero_alpha_rows_with_the_same_colour_tolerance() {
    let pixels = grid();
    for contiguous in [false, true] {
        for (alpha, tolerance) in [(1, 32), (40, 32), (128, 32), (255, 32), (1, 0), (128, 0), (128, 1), (128, 255)] {
            let region = wand_region_bucket(&pixels, AREA, (60, alpha), tolerance as f32, contiguous, false, BucketAlpha::Visible).unwrap();
            for y in 0..256 {
                for x in 0..121 {
                    assert_eq!(
                        region.at(x, y) == 1.0,
                        expected(x, y, alpha, tolerance),
                        "seed {alpha}, tolerance {tolerance}, contiguous {contiguous}, ({x}, {y})"
                    );
                }
            }
        }
    }
}

#[test]
fn transparent_seeds_keep_their_own_class_at_every_tolerance() {
    let pixels = grid();
    for contiguous in [false, true] {
        for tolerance in [0, 32, 255] {
            let region = wand_region_bucket(&pixels, AREA, (60, 0), tolerance as f32, contiguous, false, BucketAlpha::Visible).unwrap();
            for y in 0..256 {
                for x in 0..121 {
                    assert_eq!(region.at(x, y) == 1.0, y == 0);
                }
            }
        }
    }
}

#[test]
fn varying_visible_alpha_gives_the_same_colour_cube_region() {
    let mut pixels = vec![[61, 200, 91, 60]];
    for r in [-40, -32, -1, 0, 1, 32, 40] {
        for g in [-40, -32, -1, 0, 1, 32, 40] {
            for b in [-40, -32, -1, 0, 1, 32, 40] {
                let alpha = (pixels.len() * 73 + 19) % 255 + 1;
                pixels.push([(61 + r) as u8, (200 + g) as u8, (91 + b) as u8, alpha as u8]);
            }
        }
    }
    // The cube's colours move in opposite directions, which two opaque colours match by the Paint
    // Bucket's own rule (#17739, `paint_bucket_colour_distance_tests`), not by a semi-transparent
    // seed's. So the pixels of every visible alpha are compared with pixels of one visible alpha:
    // the candidates' alpha plays no part.
    let uniform: Vec<_> = pixels.iter().map(|p| [p[0], p[1], p[2], 60]).collect();
    let area = Rect::new(0, 0, pixels.len() as i32, 1);
    let region = wand_region_bucket(&pixels, area, (0, 0), 32.0, false, false, BucketAlpha::Visible).unwrap();
    let uniform_region = wand_region_bucket(&uniform, area, (0, 0), 32.0, false, false, BucketAlpha::Visible).unwrap();
    assert_eq!(region, uniform_region);
}

#[test]
fn visible_seeds_give_alpha_zero_neighbours_no_antialias_fringe() {
    let pixels = [[100, 100, 100, 128], [100, 100, 100, 0], [101, 101, 101, 255]];
    let area = Rect::new(0, 0, 3, 1);
    for contiguous in [false, true] {
        for tolerance in [0.0, 32.0, 255.0] {
            let region = wand_region_bucket(&pixels, area, (0, 0), tolerance, contiguous, true, BucketAlpha::Visible).unwrap();
            assert_eq!(region.at(0, 0), 1.0);
            assert_eq!(region.at(1, 0), 0.0);
        }
    }
}

#[test]
fn wand_and_magic_eraser_keep_their_alpha_band() {
    let pixels = [[100, 100, 100, 128], [101, 101, 101, 1], [100, 100, 100, 0]];
    let area = Rect::new(0, 0, 3, 1);
    let wand = wand_region(&pixels, area, (0, 0), 32.0, false, false).unwrap();
    let eraser = wand_region_by(&pixels, area, (0, 0), 32.0, false, false, None, ColorDistance::Spread).unwrap();
    assert_eq!(wand.at(1, 0), 0.0);
    assert_eq!(wand.at(2, 0), 0.0);
    assert_eq!(wand, eraser);
    assert_eq!(wand_region(&pixels, area, (2, 0), 255.0, false, false).unwrap().at(0, 0), 1.0);
}

#[test]
fn the_channel_generic_wand_keeps_its_alpha_band() {
    for channels in [2, 5] {
        let mut data = vec![100; channels * 2];
        data[channels - 1] = 128;
        data[channels * 2 - 1] = 1;
        data[channels] = 101;
        let pixels = WandPixels { area: Rect::new(0, 0, 2, 1), data: &data, channels, alpha: Some(channels - 1) };
        let region = wand_region_on(&pixels, (0, 0), &WandMatch::new(32.0, false, false, WandBound::AtMost)).unwrap();
        assert_eq!(region.at(0, 0), 1.0);
        assert_eq!(region.at(1, 0), 0.0);
    }
}

#[test]
fn the_legacy_bucket_rule_keeps_its_band_and_same_colour_exception() {
    let pixels = [[100, 100, 100, 40], [120, 120, 120, 197], [100, 100, 100, 253], [120, 120, 120, 50]];
    let region = wand_region_bucket(&pixels, Rect::new(0, 0, 4, 1), (0, 0), 32.0, false, false, BucketAlpha::Band).unwrap();
    assert_eq!(region.at(0, 0), 1.0);
    assert_eq!(region.at(1, 0), 0.0);
    assert_eq!(region.at(2, 0), 1.0);
    assert_eq!(region.at(3, 0), 1.0);
}

// Surface-backed checks also exercise bucket_fill_inks and the source-format seam.
#[cfg(test)]
mod surfaces {
    use photocraft_color::{ColorMode, PixelFormat, SampleType, blend::BlendMode};
    use photocraft_raster::Surface;

    use super::*;
    use crate::paint::{FillMode, bucket_fill_inks};
    use crate::selection::rgba8_image;

    fn fill(surface: &mut Surface, area: Rect, seed: (i32, i32), tolerance: f32, contiguous: bool, locked: bool) {
        assert!(bucket_fill_inks(
            surface,
            area,
            seed,
            tolerance,
            contiguous,
            false,
            1.0,
            None,
            locked,
            |_, _| [0.0, 1.0, 0.0, 1.0],
            None,
            FillMode::Blend(BlendMode::Normal)
        ));
    }

    #[test]
    fn eight_and_sixteen_bit_bucket_fills_the_measured_grid_and_keeps_every_other_pixel() {
        let pixels = grid();
        let bytes: Vec<u8> = pixels.iter().flatten().copied().collect();
        let original = Surface::from_interleaved(PixelFormat::RGBA8, AREA, &bytes);
        for depth in [SampleType::U8, SampleType::U16] {
            for contiguous in [false, true] {
                for (alpha, tolerance) in [(1, 32), (40, 32), (128, 32), (255, 32), (128, 0), (128, 1), (128, 255), (0, 32), (0, 255)] {
                    let mut surface = original.convert(PixelFormat::new(ColorMode::Rgb, depth, true));
                    fill(&mut surface, AREA, (60, alpha), tolerance as f32, contiguous, false);
                    for (index, pixel) in rgba8_image(&surface, AREA).iter().enumerate() {
                        let (x, y) = ((index % 121) as i32, (index / 121) as i32);
                        let wanted = if expected(x, y, alpha, tolerance) { [0, 255, 0, 255] } else { pixels[index] };
                        assert_eq!(*pixel, wanted, "{depth:?}, seed {alpha}, tolerance {tolerance}, contiguous {contiguous}, ({x}, {y})");
                    }
                }
            }
        }
    }

    #[test]
    fn intermediate_sixteen_bit_alpha_keeps_the_legacy_match_and_contiguous_barrier() {
        let area = Rect::new(0, 0, 3, 1);
        let mut original = Surface::new(PixelFormat::new(ColorMode::Rgb, SampleType::U16, true));
        original.write_region(
            area,
            &[
                100.0 / 255.0,
                100.0 / 255.0,
                100.0 / 255.0,
                40.0 / 255.0,
                120.0 / 255.0,
                120.0 / 255.0,
                120.0 / 255.0,
                (197.0 * 257.0 + 1.0) / 65535.0,
                120.0 / 255.0,
                120.0 / 255.0,
                120.0 / 255.0,
                197.0 / 255.0,
            ],
        );
        for contiguous in [false, true] {
            let mut surface = original.clone();
            fill(&mut surface, area, (0, 0), 32.0, contiguous, false);
            assert_eq!(surface.pixel(1, 0), original.pixel(1, 0), "intermediate candidate retains its alpha band");
            assert_eq!(surface.pixel(2, 0) == vec![0.0, 1.0, 0.0, 1.0], !contiguous);
        }
        original.write_pixel(0, 0, &[100.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0, (40.0 * 257.0 + 1.0) / 65535.0]);
        let mut surface = original.clone();
        fill(&mut surface, area, (0, 0), 32.0, false, false);
        assert_eq!(surface.pixel(2, 0), original.pixel(2, 0), "intermediate seed retains the alpha band");
    }

    #[test]
    fn opaque_seed_distinguishes_rounded_zero_from_exact_zero_at_maximum_tolerance() {
        let area = Rect::new(-2, -1, 2, 0);
        let mut surface = Surface::new(PixelFormat::new(ColorMode::Rgb, SampleType::U16, true));
        for (x, alpha) in [1.0, 1.0 / 65535.0, 0.0, 1.0].into_iter().enumerate() {
            surface.write_pixel(area.x0 + x as i32, area.y0, &[0.5, 0.25, 0.75, alpha]);
        }
        let img = rgba8_image(&surface, area);
        assert_eq!((img[1][3], img[2][3]), (0, 0));
        for contiguous in [false, true] {
            for anti_alias in [false, true] {
                let region = wand_region_bucket(&img, area, (-2, -1), 255.0, contiguous, anti_alias, BucketAlpha::Stepped16(&surface)).unwrap();
                assert_eq!(region.at(-1, -1), 1.0, "off-step alpha uses the legacy band");
                assert_eq!(region.at(0, -1), 0.0, "exact zero is a barrier and has no fringe");
                assert_eq!(region.at(1, -1), if contiguous { 0.0 } else { 1.0 }, "only the global fill reaches across the barrier");
            }
        }
    }

    #[test]
    fn unmeasured_modes_float_depth_and_a_semi_transparent_locked_fill_keep_the_previous_rule() {
        let area = Rect::new(0, 0, 2, 1);
        let bytes = [100, 100, 100, 40, 120, 120, 120, 197];
        let rgb = Surface::from_interleaved(PixelFormat::RGBA8, area, &bytes);
        for format in [
            PixelFormat::new(ColorMode::Rgb, SampleType::F32, true),
            PixelFormat::GRAYA8,
            PixelFormat::CMYKA8,
            PixelFormat::new(ColorMode::Lab, SampleType::U16, true),
        ] {
            let original = rgb.convert(format);
            let before = rgba8_image(&original, area);
            assert_ne!(before[0][..3], before[1][..3]);
            assert!(before[0][..3].iter().zip(&before[1][..3]).all(|(a, b)| a.abs_diff(*b) <= 32));
            let mut surface = original.clone();
            fill(&mut surface, area, (0, 0), 32.0, false, false);
            assert_eq!(surface.pixel(1, 0), original.pixel(1, 0), "{format:?}");
        }
        let mut locked = rgb.clone();
        fill(&mut locked, area, (0, 0), 32.0, false, true);
        assert_eq!(locked.pixel(1, 0), rgb.pixel(1, 0));
    }
}
