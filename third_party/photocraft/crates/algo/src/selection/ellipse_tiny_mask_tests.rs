//! Tiny Elliptical Marquee selections against the reference measurements of #18105: a
//! one-pixel axis selects nothing, the measured 2 to 4 px sizes get the measured levels, and
//! every other size keeps the coverage it had.

use super::{Rect, ellipse_surface, tests::old_ellipse, tiny_levels};

/// The selection level at `(x, y)`, 0 to 255.
fn level(mask: &photocraft_raster::Surface, x: i32, y: i32) -> u8 {
    (mask.pixel(x, y).first().copied().unwrap_or(0.0) * 255.0).round() as u8
}

/// The levels of the ellipse's own rectangle, row by row.
fn grid(mask: &photocraft_raster::Surface, r: Rect) -> Vec<u8> {
    (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).map(move |x| (x, y))).map(|(x, y)| level(mask, x, y)).collect()
}

/// The reference with Anti-alias on, as the issue lists it.
const SOFT: [(u32, u32, &[u8]); 6] = [
    (2, 2, &[128, 128, 128, 128]),
    (3, 3, &[112, 224, 112, 224, 255, 224, 112, 224, 112]),
    (2, 3, &[120, 120, 227, 227, 120, 120]),
    (3, 2, &[120, 227, 120, 120, 227, 120]),
    (2, 4, &[110, 110, 204, 204, 204, 204, 110, 110]),
    (4, 4, &[85, 192, 192, 85, 192, 255, 255, 192, 192, 255, 255, 192, 85, 192, 192, 85]),
];

/// The reference with Anti-alias off.
const HARD: [(u32, u32, &[u8]); 5] = [
    (2, 2, &[255; 4]),
    (3, 3, &[0, 255, 0, 255, 255, 255, 0, 255, 0]),
    (2, 3, &[0, 0, 255, 255, 0, 0]),
    (3, 2, &[0, 255, 0, 0, 255, 0]),
    (4, 4, &[0, 255, 255, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 0]),
];

/// Corners on the canvas, off its top-left and across a tile corner.
const AT: [(i32, i32); 3] = [(3, 3), (-1, -2), (255, 254)];

#[test]
fn measured_anti_aliased_sizes_get_the_reference_levels() {
    let clip = Rect::new(-512, -512, 512, 512);
    for (w, h, want) in SOFT {
        for (x, y) in AT {
            let r = Rect::from_xywh(x, y, w, h);
            let got = grid(&ellipse_surface(r, clip, true), r);
            assert!(got.iter().zip(want).all(|(g, w)| g.abs_diff(*w) <= 2), "{r:?}: {got:?} vs reference {want:?}");
        }
    }
}

#[test]
fn measured_hard_edges_match_the_reference() {
    let clip = Rect::new(-512, -512, 512, 512);
    for (w, h, want) in HARD {
        for (x, y) in AT {
            let r = Rect::from_xywh(x, y, w, h);
            assert_eq!(grid(&ellipse_surface(r, clip, false), r), want, "{r:?}");
        }
    }
}

#[test]
fn measured_sizes_select_nothing_outside_their_rectangle_and_clip_cleanly() {
    let r = Rect::from_xywh(255, 255, 4, 4);
    let whole = ellipse_surface(r, Rect::new(0, 0, 512, 512), true);
    let around = Rect::new(250, 250, 265, 265);
    let total: f32 = whole.read_region(around).iter().sum();
    let inside: f32 = whole.read_region(r).iter().sum();
    assert!(total == inside && inside > 0.0, "nothing outside the ellipse's rectangle");
    // Cut by the canvas to its right half, the visible pixels keep their levels.
    let clip = Rect::new(257, 0, 512, 512);
    let cut = ellipse_surface(r, clip, true);
    let seen = r.intersect(&clip);
    assert_eq!(cut.read_region(seen), whole.read_region(seen));
    assert!(cut.read_region(Rect::new(255, 255, 257, 259)).iter().all(|v| *v == 0.0), "nothing past the cut");
}

#[test]
fn a_one_pixel_axis_is_empty_in_both_modes() {
    let clip = Rect::new(-512, -512, 512, 512);
    for (x, y) in [(3, 3), (-1, -1), (255, 255)] {
        for length in [1, 2, 3, 4, 8, 200] {
            for (w, h) in [(1, length), (length, 1)] {
                let rect = Rect::from_xywh(x, y, w, h);
                for aa in [false, true] {
                    let mask = ellipse_surface(rect, clip, aa);
                    assert_eq!(mask.tiles().count(), 0, "{rect:?}, aa={aa}: no stored selection");
                    assert!(mask.read_region(rect).iter().all(|v| *v == 0.0), "{rect:?}, aa={aa}");
                }
            }
        }
    }
}

#[test]
fn clipping_a_wider_ellipse_to_one_pixel_does_not_erase_it() {
    let rect = Rect::from_xywh(3, 3, 8, 8);
    for aa in [false, true] {
        for clip in [Rect::new(6, 3, 7, 11), Rect::new(3, 6, 11, 7), Rect::new(6, 6, 7, 7)] {
            let mask = ellipse_surface(rect, clip, aa);
            let legacy = old_ellipse(rect, clip, aa);
            assert_eq!(mask.read_region(clip), legacy.read_region(clip), "{clip:?}, aa={aa}");
            assert!(mask.read_region(clip).iter().any(|v| *v > 0.0), "{clip:?}, aa={aa}");
        }
    }
}

#[test]
fn wider_ellipses_keep_the_previous_coverage() {
    let clip = Rect::new(-16, -16, 300, 300);
    // Every 2–8 px pairing #18105 did not measure (5–8 px among them), long narrow shapes,
    // and the existing large-edge fixture's dimensions.
    for (w, h) in (2..=8).flat_map(|w| (2..=8).map(move |h| (w, h))).chain([(2, 200), (200, 2), (200, 150)]) {
        for (x, y) in [(3, 3), (-3, -3), (255, 255)] {
            let rect = Rect::from_xywh(x, y, w, h);
            let area = rect.intersect(&clip);
            for aa in [false, true].into_iter().filter(|aa| tiny_levels(rect, *aa).is_none()) {
                let mask = ellipse_surface(rect, clip, aa);
                let legacy = old_ellipse(rect, clip, aa);
                assert_eq!(mask.read_region(area), legacy.read_region(area), "{rect:?}, aa={aa}");
            }
        }
    }
}

#[test]
fn empty_or_inverted_bounds_remain_empty() {
    let clip = Rect::new(0, 0, 16, 16);
    for rect in [Rect::EMPTY, Rect::new(3, 3, 3, 8), Rect::new(3, 3, 8, 3), Rect::new(8, 8, 3, 3), Rect::new(20, 20, 21, 24)] {
        for aa in [false, true] {
            assert_eq!(ellipse_surface(rect, clip, aa).tiles().count(), 0, "{rect:?}, aa={aa}");
        }
    }
}
