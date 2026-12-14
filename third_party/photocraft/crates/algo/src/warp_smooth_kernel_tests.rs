//! Edit › Transform › Warp and smart-object warps sample with one smooth, non-ringing kernel for
//! every smooth interpolation choice (#17577).

use super::*;
use crate::transform::Homography;
use photocraft_color::{ColorMode, SampleType};
use photocraft_geom::Affine;
use photocraft_geom::warp::{Warp, WarpStyle};

const SMOOTH: [&str; 5] = ["bicubic", "bicubicSharper", "bicubicSmoother", "bicubicAutomatic", "bilinear"];

/// The item's test layer: 200 × 150 px at (100, 75), grey 128 with a 1 px black line every 10 px.
fn grid(depth: SampleType) -> (Surface, Rect) {
    grid_in(ColorMode::Rgb, depth)
}

fn grid_in(mode: ColorMode, depth: SampleType) -> (Surface, Rect) {
    let r = Rect::new(100, 75, 300, 225);
    let mut s = Surface::new(PixelFormat::new(mode, depth, true));
    let n = mode.color_channels();
    let px = |v: f32| (0..=n).map(|c| if c == n { 1.0 } else { v }).collect::<Vec<f32>>();
    s.fill_rect(r, &px(128.0 / 255.0));
    for i in 0..20 {
        s.fill_rect(Rect::new(r.x0 + i * 10, r.y0, r.x0 + i * 10 + 1, r.y1), &px(0.0));
    }
    for i in 0..15 {
        s.fill_rect(Rect::new(r.x0, r.y0 + i * 10, r.x1, r.y0 + i * 10 + 1), &px(0.0));
    }
    (s, r)
}

fn arc(r: Rect) -> Warp {
    Warp::preset(WarpStyle::Arc, 50.0, [f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1)])
}

fn warp(src: &Surface, r: Rect, w: &Warp, choice: &str) -> Surface {
    warp_mesh_surface_with(src, r, &|x, y| w.map(x, y), Fold::IN_PLACE, warp_interp(Interp::parse(choice), src.format()), &Interrupt::NONE).unwrap()
}

/// The brightest colour channel of the opaque pixels, in 8-bit levels.
fn interior_max(s: &Surface) -> f32 {
    let b = s.content_bounds();
    let mut max = 0.0f32;
    for y in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            let p = s.pixel(x, y);
            let (alpha, colour) = p.split_last().unwrap_or((&0.0, &[]));
            if *alpha >= 1.0 {
                max = colour.iter().fold(max, |m, &c| m.max(c));
            }
        }
    }
    max * 255.0
}

#[test]
fn every_smooth_choice_warps_like_bilinear_at_8_and_16_bit() {
    for depth in [SampleType::U8, SampleType::U16] {
        let (src, r) = grid(depth);
        let w = arc(r);
        let want = warp(&src, r, &w, "bilinear");
        let b = want.content_bounds();
        for choice in SMOOTH {
            let got = warp(&src, r, &w, choice);
            assert_eq!(got.content_bounds(), b, "{depth:?} {choice}");
            assert!(got.read_region(b) == want.read_region(b), "{depth:?} {choice}: not the bilinear pixels");
        }
    }
}

#[test]
fn arc_50_on_the_grid_never_rises_above_its_grey() {
    for depth in [SampleType::U8, SampleType::U16] {
        let (src, r) = grid(depth);
        for choice in SMOOTH {
            let max = interior_max(&warp(&src, r, &arc(r), choice));
            assert!(max <= 128.5, "{depth:?} {choice}: interior max {max}");
        }
    }
}

#[test]
fn nearest_neighbor_keeps_only_the_source_values() {
    let (src, r) = grid(SampleType::U8);
    let out = warp(&src, r, &arc(r), "nearestNeighbor");
    let b = out.content_bounds();
    assert!(b.y0 < r.y0, "the arc moved the layer: {b:?}");
    for y in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            let p = out.pixel(x, y);
            if p[3] > 0.0 {
                let level = (p[0] * 255.0).round();
                assert!(level == 0.0 || level == 128.0, "({x}, {y}): {p:?}");
            }
        }
    }
}

#[test]
fn a_smart_object_warp_does_not_ring_under_any_placement() {
    let (src, r) = grid(SampleType::U8);
    let w = arc(r);
    let shifted = Affine { m: [1.0, 0.0, 0.0, 1.0, 12.0, -7.0] };
    let turned = Affine { m: [0.9986, 0.0523, -0.0523, 0.9986, 8.0, -9.0] };
    for t in [shifted, turned] {
        let out = place_source(&src, r, &t, Some(&w)).unwrap();
        assert!(!out.content_bounds().is_empty());
        let max = interior_max(&out);
        assert!(max <= 128.5, "{:?}: interior max {max}", t.m);
    }
    let h = Homography::rect_to_quad(
        [f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1)],
        [[100.0, 80.0], [310.0, 70.0], [300.0, 230.0], [95.0, 220.0]],
    )
    .unwrap();
    let max = interior_max(&place_source_projective(&src, r, &h, Some(&w)).unwrap());
    assert!(max <= 128.5, "distorted placement: interior max {max}");
}

#[test]
fn modes_and_depths_not_measured_keep_their_bicubic() {
    for (mode, depth) in [(ColorMode::Grayscale, SampleType::U8), (ColorMode::Rgb, SampleType::F32), (ColorMode::Cmyk, SampleType::U16)] {
        let (src, r) = grid_in(mode, depth);
        let w = arc(r);
        let bicubic = warp(&src, r, &w, "bicubic");
        let max = interior_max(&bicubic);
        assert!(max > 129.0, "{mode:?} {depth:?}: Bicubic still overshoots, interior max {max}");
        let smart = place_source(&src, r, &Affine { m: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] }, Some(&w)).unwrap();
        let max = interior_max(&smart);
        assert!(max > 129.0, "{mode:?} {depth:?}: a smart-object warp keeps today's bicubic, interior max {max}");
    }
}
