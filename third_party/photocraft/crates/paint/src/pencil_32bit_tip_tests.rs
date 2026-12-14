//! #17560: the Pencil's hard round tip in 32-bit RGB and Grayscale documents. The reference paints
//! a smaller disc there: its radius is two and a half pixels less than the tip's, so sizes 2 and 4
//! paint nothing, 1 and 3 one pixel, and 9, 13, 21 and 50 discs 5, 9, 17 and 44 px across, with a
//! one-pixel spike at the top and bottom. 8 and 16 bit, and the sizes the reference wasn't
//! measured at, are unchanged.
//!
//! The click lands in pixel (499, 299), left of its centre: where the reference's click at
//! (500, 300) puts odd tips (centred on that pixel) and even ones (on its top-left corner).

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_geom::{Point, Rect};
use photocraft_raster::Surface;

use crate::brush::BrushSettings;
use crate::render::{BrushContext, render_stroke};
use crate::{Dab, StrokePoint};

const RGB32: PixelFormat = PixelFormat::RGBA32F;
const GRAY32: PixelFormat = PixelFormat { mode: ColorMode::Grayscale, sample: SampleType::F32, alpha: true };
const GRAY16: PixelFormat = PixelFormat { mode: ColorMode::Grayscale, sample: SampleType::U16, alpha: true };

fn pencil(size: f32) -> BrushSettings {
    BrushSettings { aliased: true, hardness: 1.0, size, pressure_size: false, spacing: 0.25, ..Default::default() }
}

fn click(fmt: PixelFormat, size: f32) -> Surface {
    let mut s = Surface::new(fmt);
    render_stroke(&mut s, &pencil(size), &[StrokePoint::new(499.4, 299.4, 1.0)], None, false, 1.0);
    s
}

fn painted(s: &Surface, x: i32, y: i32) -> bool {
    s.rgba(x, y)[3] > 0.0
}

/// The painted pixels' bounds (right and bottom exclusive), or `None` for nothing painted.
fn bounds(s: &Surface) -> Option<[i32; 4]> {
    let mut b: Option<[i32; 4]> = None;
    for y in 250..350 {
        for x in 450..550 {
            if painted(s, x, y) {
                let r = b.get_or_insert([x, y, x + 1, y + 1]);
                *r = [r[0].min(x), r[1].min(y), r[2].max(x + 1), r[3].max(y + 1)];
            }
        }
    }
    b
}

/// The rows of `s` over `x0..x1`, `y0..y1`, as `#` and `.`.
fn rows(s: &Surface, x0: i32, x1: i32, y0: i32, y1: i32) -> Vec<String> {
    (y0..y1).map(|y| (x0..x1).map(|x| if painted(s, x, y) { '#' } else { '.' }).collect()).collect()
}

/// The reference's bounds per size in 32 bit (`None`: nothing painted).
const BOUNDS_32: [(f32, Option<[i32; 4]>); 8] = [
    (1.0, Some([499, 299, 500, 300])),
    (2.0, None),
    (3.0, Some([499, 299, 500, 300])),
    (4.0, None),
    (9.0, Some([497, 297, 502, 302])),
    (13.0, Some([495, 295, 504, 304])),
    (21.0, Some([491, 291, 508, 308])),
    (50.0, Some([477, 277, 521, 321])),
];

/// The reference's bounds per size in 8 and 16 bit, which this change keeps.
const BOUNDS_8: [(f32, [i32; 4]); 8] = [
    (1.0, [499, 299, 500, 300]),
    (2.0, [498, 298, 500, 300]),
    (3.0, [498, 298, 501, 301]),
    (4.0, [497, 297, 501, 301]),
    (9.0, [495, 295, 504, 304]),
    (13.0, [493, 293, 506, 306]),
    (21.0, [489, 289, 510, 310]),
    (50.0, [474, 274, 524, 324]),
];

#[test]
fn thirty_two_bit_click_bounds_match_the_reference() {
    for fmt in [RGB32, GRAY32] {
        for (size, want) in BOUNDS_32 {
            assert_eq!(bounds(&click(fmt, size)), want, "{fmt:?} size {size}");
        }
    }
}

#[test]
fn thirty_two_bit_shapes_match_the_reference() {
    for fmt in [RGB32, GRAY32] {
        let s = click(fmt, 9.0);
        assert_eq!(rows(&s, 494, 507, 297, 302), [".....#.......", "....###......", "...#####.....", "....###......", ".....#......."], "{fmt:?} size 9");
        let s = click(fmt, 13.0);
        assert_eq!(
            rows(&s, 492, 509, 295, 304),
            [
                ".......#.........",
                ".....#####.......",
                "....#######......",
                "....#######......",
                "...#########.....",
                "....#######......",
                "....#######......",
                ".....#####.......",
                ".......#.........",
            ],
            "{fmt:?} size 13"
        );
        let s = click(fmt, 21.0);
        let widths: Vec<usize> = rows(&s, 480, 520, 291, 308).iter().map(|r| r.matches('#').count()).collect();
        assert_eq!(widths, [1, 7, 11, 13, 13, 15, 15, 15, 17, 15, 15, 15, 13, 13, 11, 7, 1], "{fmt:?} size 21");
        assert!(painted(&s, 499, 291) && painted(&s, 499, 307), "{fmt:?}: the spikes are at x 499");
        assert!((491..508).all(|x| painted(&s, x, 299)), "{fmt:?}: the wide row is y 299, x 491..507");
    }
}

#[test]
fn thirty_two_bit_pixels_take_the_full_value() {
    let s = click(RGB32, 21.0);
    for y in 285..315 {
        for x in 485..515 {
            let a = s.rgba(x, y)[3];
            assert!(a == 0.0 || a == 1.0, "({x},{y}) = {a}");
        }
    }
}

#[test]
fn thirty_two_bit_drags_along_a_row() {
    // Along pixel row 299, where the reference's drag along y 300 lands (see the module docs).
    for (size, rows_painted) in [(1.0, Some((299, 300))), (9.0, Some((297, 302))), (2.0, None), (4.0, None)] {
        let mut s = Surface::new(RGB32);
        render_stroke(&mut s, &pencil(size), &[StrokePoint::new(450.4, 299.4, 1.0), StrokePoint::new(650.4, 299.4, 1.0)], None, false, 1.0);
        let b = s.content_bounds();
        match rows_painted {
            Some((y0, y1)) => assert_eq!((b.y0, b.y1), (y0, y1), "size {size}: {b:?}"),
            None => assert!(b.is_empty() || (b.y0..b.y1).all(|y| (440..660).all(|x| !painted(&s, x, y))), "size {size}: {b:?}"),
        }
    }
}

#[test]
fn eight_and_sixteen_bit_are_unchanged() {
    for fmt in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::GRAYA8, GRAY16] {
        for (size, want) in BOUNDS_8 {
            assert_eq!(bounds(&click(fmt, size)), Some(want), "{fmt:?} size {size}");
        }
    }
}

/// One dab of `b` rasterized for a target of `fmt` (`None`: no format, as before #17560).
fn dab(b: &BrushSettings, d: &Dab, fmt: Option<PixelFormat>) -> (Rect, Vec<f32>) {
    let ctx = BrushContext::new(b).for_format(fmt);
    let r = ctx.dab_rect(d, false);
    let mut v = Vec::new();
    ctx.rasterize(d, false, r, &mut v);
    (r, v)
}

/// Not measured, so unchanged in 32 bit: a soft (anti-aliased) brush, a pencil tip at 50 %
/// roundness or at an angle, and a square pencil tip. Lab and CMYK aren't 32-bit modes here.
#[test]
fn other_tips_keep_their_size_in_32_bit() {
    let at = Dab::round(Point::new(499.4, 299.4), 4.5, 1.0);
    let cases = [
        (BrushSettings { aliased: false, ..pencil(9.0) }, at),
        (pencil(9.0), Dab { roundness: 0.5, ..at }),
        // A 3 px tip is forced square at any roundness (#17758); that must not make it count as round.
        (pencil(3.0), Dab { roundness: 0.5, ..Dab::round(Point::new(499.4, 299.4), 1.5, 1.0) }),
        (pencil(9.0), Dab { angle: 0.3, ..at }),
        (BrushSettings { square: true, ..pencil(9.0) }, at),
    ];
    for (b, d) in cases {
        for fmt in [RGB32, GRAY32] {
            assert_eq!(dab(&b, &d, Some(fmt)), dab(&b, &d, None), "{fmt:?}");
        }
    }
    // The round pencil tip itself does change.
    assert_ne!(dab(&pencil(9.0), &at, Some(RGB32)), dab(&pencil(9.0), &at, None));
}

/// Not measured, so unchanged in 32 bit: sizes other than 1, 2, 3, 4, 9, 13, 21 and 50 paint the
/// same footprint as in 8 bit (size 6 kept its 6 px block instead of painting nothing).
#[test]
fn unmeasured_sizes_keep_their_size_in_32_bit() {
    for size in [5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 20.0, 30.0, 49.0, 51.0, 64.0] {
        let want = bounds(&click(PixelFormat::RGBA8, size));
        assert!(want.is_some(), "size {size} paints in 8 bit");
        for fmt in [RGB32, GRAY32] {
            assert_eq!(bounds(&click(fmt, size)), want, "{fmt:?} size {size}");
        }
    }
}
