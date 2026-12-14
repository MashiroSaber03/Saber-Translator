//! Background Eraser, Limits Contiguous (#18063): what lies behind a partly matching line is erased
//! only as strongly as the line itself. Expected values are the reference application's
//! single-click measurements from the issue (8-bit RGB, 40 px hard round tip, Tolerance 50,
//! Sampling Continuous): the line (200,60,40) keeps alpha 29 and so does the sampled colour
//! (200,40,40) beyond it.

use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba};

use crate::bg_erase::{BgEraseSettings, apply_background_eraser};
use crate::replace::{Limits, Sampling};
use crate::{BrushSettings, Stroke, StrokePoint};

const BLOCK: [i32; 3] = [200, 40, 40];
const LINE: [i32; 3] = [200, 60, 40];
/// The measured alpha of the line, and of the block beyond it with Contiguous.
const LINE_ALPHA: i32 = 29;
const LEVELS: i32 = 5;

fn rgb(c: [i32; 3]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0]
}

fn settings(limits: Limits) -> BgEraseSettings {
    BgEraseSettings { sampling: Sampling::Continuous, limits, tolerance: 0.5, ..Default::default() }
}

/// One click with a 40 px hard round tip at `at`.
fn click(s: &mut Surface, at: (f64, f64), limits: Limits) {
    let stroke = Stroke {
        brush: BrushSettings { size: 40.0, hardness: 1.0, spacing: 0.25, pressure_size: false, ..Default::default() },
        points: vec![StrokePoint::new(at.0, at.1, 1.0)],
    };
    apply_background_eraser(s, &stroke, &settings(limits), None).unwrap();
}

/// A 100 x 200 block of [`BLOCK`] with a 2 px column of [`LINE`] at x 50-51 over `line_rows`.
fn block_with_line(line_rows: (i32, i32)) -> Surface {
    let fmt = PixelFormat::RGBA8;
    let mut s = Surface::new(fmt);
    s.fill_rect(Rect::new(0, 0, 100, 200), &from_rgba(&fmt, rgb(BLOCK)));
    s.fill_rect(Rect::new(50, line_rows.0, 52, line_rows.1), &from_rgba(&fmt, rgb(LINE)));
    s
}

fn alpha(s: &Surface, x: i32, y: i32) -> i32 {
    (s.rgba(x, y)[3] * 255.0).round() as i32
}

#[test]
fn contiguous_erases_beyond_a_partly_matching_line_only_as_strongly_as_the_line() {
    let mut s = block_with_line((0, 200));
    click(&mut s, (38.0, 100.0), Limits::Contiguous);
    assert_eq!(alpha(&s, 38, 100), 0, "the sampled colour before the line is erased fully");
    for x in 50..52 {
        let got = alpha(&s, x, 100);
        assert!((got - LINE_ALPHA).abs() <= LEVELS, "line x {x}: alpha {got}, measured {LINE_ALPHA}");
    }
    for x in 52..57 {
        let got = alpha(&s, x, 100);
        assert!((got - LINE_ALPHA).abs() <= LEVELS, "beyond the line x {x}: alpha {got}, measured {LINE_ALPHA}");
    }
}

#[test]
fn discontiguous_still_erases_beyond_the_line_fully() {
    let mut s = block_with_line((0, 200));
    click(&mut s, (38.0, 100.0), Limits::Discontiguous);
    for x in 52..57 {
        assert_eq!(alpha(&s, x, 100), 0, "beyond the line x {x}");
    }
}

#[test]
fn a_way_around_the_line_still_erases_fully() {
    // The line ends inside the tip, so the colour beyond it is reached without crossing it.
    let mut s = block_with_line((0, 105));
    click(&mut s, (38.0, 100.0), Limits::Contiguous);
    for x in 52..57 {
        assert_eq!(alpha(&s, x, 100), 0, "beyond the line x {x}, reached around its end");
    }
}

#[test]
fn a_low_contrast_edge_reached_directly_is_erased_as_today() {
    // No line: the right half is the line's colour, reached straight from the tip centre.
    let fmt = PixelFormat::RGBA8;
    let mut s = Surface::new(fmt);
    s.fill_rect(Rect::new(0, 0, 50, 200), &from_rgba(&fmt, rgb(BLOCK)));
    s.fill_rect(Rect::new(50, 0, 100, 200), &from_rgba(&fmt, rgb(LINE)));
    let mut d = s.clone();
    click(&mut s, (38.0, 100.0), Limits::Contiguous);
    click(&mut d, (38.0, 100.0), Limits::Discontiguous);
    for x in 30..58 {
        assert_eq!(alpha(&s, x, 100), alpha(&d, x, 100), "x {x}: Contiguous differs from Discontiguous");
    }
    assert!((alpha(&s, 55, 100) - LINE_ALPHA).abs() <= LEVELS);
}

#[test]
fn a_partly_matching_pixel_under_the_tip_centre_is_no_barrier() {
    // Background Swatch samples the block colour while the hotspot sits on one pixel of the line's
    // colour: the exact matches around it are still erased fully, as before #18063.
    let fmt = PixelFormat::RGBA8;
    let mut s = Surface::new(fmt);
    s.fill_rect(Rect::new(0, 0, 100, 200), &from_rgba(&fmt, rgb(BLOCK)));
    s.fill_rect(Rect::new(38, 100, 39, 101), &from_rgba(&fmt, rgb(LINE)));
    let stroke = Stroke {
        brush: BrushSettings { size: 40.0, hardness: 1.0, spacing: 0.25, pressure_size: false, ..Default::default() },
        points: vec![StrokePoint::new(38.5, 100.5, 1.0)],
    };
    let bs = BgEraseSettings { sampling: Sampling::BackgroundSwatch, background: rgb(BLOCK), ..settings(Limits::Contiguous) };
    apply_background_eraser(&mut s, &stroke, &bs, None).unwrap();
    for x in [30, 37, 39, 45] {
        assert_eq!(alpha(&s, x, 100), 0, "exact match x {x} next to the hotspot");
    }
    assert!((alpha(&s, 38, 100) - LINE_ALPHA).abs() <= LEVELS, "the hotspot pixel itself");
}
