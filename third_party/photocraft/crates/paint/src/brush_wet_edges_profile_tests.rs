//! #17316: own strokes; measured grey levels are acceptance samples, not a copied image.

use photocraft_color::PixelFormat;
use photocraft_raster::Surface;

use crate::{BrushContext, BrushSettings, GrayTile, StrokePoint, TipShape, render_stroke};

fn paint(size: f32, hardness: f32) -> Surface {
    // Ten-pixel spacing for the 60 px soft tip reproduces the supplied old column by source
    // calculation. The issue does not explicitly give spacing; keep this fixture choice visible.
    let brush = BrushSettings { size, hardness, spacing: 1.0 / 6.0, wet_edges: true, seed: 17316, ..BrushSettings::default() };
    let mut surface = Surface::new(PixelFormat::RGBA32F);
    render_stroke(&mut surface, &brush, &[StrokePoint::new(100.0, 100.0, 1.0), StrokePoint::new(400.0, 100.0, 1.0)], None, false, 1.0);
    surface
}

fn grey(surface: &Surface, x: i32, y: i32) -> f32 {
    255.0 * (1.0 - surface.rgba(x, y)[3])
}

#[test]
fn hard_wet_strokes_keep_the_measured_interior_and_a_gentle_darker_rim() {
    for size in [30.0, 60.0] {
        let surface = paint(size, 1.0);
        let interior = grey(&surface, 250, 100);
        assert!((interior - 105.0).abs() <= 3.0, "{size}px interior {interior}");
        let mut darkest = 255.0f32;
        for y in (100 - size as i32)..=(100 + size as i32) {
            darkest = darkest.min(grey(&surface, 250, y));
        }
        assert!(darkest >= 66.0, "{size}px rim too dark: {darkest}");
        assert!(darkest < interior - 3.0, "{size}px missing darker rim: {darkest} vs {interior}");
    }
    // A sampled tip's hardness is ignored. Preserve its old gain in both the per-dab
    // footprint and the whole-stroke path, rather than applying the round-tip fit.
    let tile = GrayTile::from_fn(16, 16, |_, _| 0.5);
    for hardness in [0.0, 1.0] {
        let b = BrushSettings { size: 60.0, hardness, tip: TipShape::Sampled(tile.clone()).into(), wet_edges: true, ..Default::default() };
        let points = [StrokePoint::new(100.0, 100.0, 1.0)];
        let dabs = crate::dabs(&crate::Stroke { brush: b.clone(), points: points.to_vec() });
        assert_eq!(dabs.len(), 1);
        let context = BrushContext::new(&b);
        let rect = context.dab_rect(&dabs[0], false);
        let mut wet = Vec::new();
        context.rasterize(&dabs[0], false, rect, &mut wet);
        let mut dry_brush = b.clone();
        dry_brush.wet_edges = false;
        let mut dry = Vec::new();
        BrushContext::new(&dry_brush).rasterize(&dabs[0], false, rect, &mut dry);
        let mut stroke = Surface::new(PixelFormat::RGBA32F);
        render_stroke(&mut stroke, &b, &points, None, false, 1.0);
        assert!(dry.iter().any(|&coverage| coverage > 0.0 && coverage < 1.0), "exercise fractional sampled coverage");
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let i = ((y - rect.y0) * rect.width() as i32 + x - rect.x0) as usize;
                let coverage = dry[i];
                let t = ((1.0 - coverage - 0.5) / 0.5).clamp(0.0, 1.0);
                let legacy = coverage * (0.5 + 0.5 * (t * t * (3.0 - 2.0 * t)));
                assert!((wet[i] - legacy).abs() < 1e-6, "sampled footprint, hardness {hardness}, ({x},{y})");
                assert!((stroke.rgba(x, y)[3] - legacy).abs() < 1e-6, "sampled stroke, hardness {hardness}, ({x},{y})");
            }
        }
    }
    // Pencil/Block ignore computed hardness too. Read their actual depth through the
    // existing stroke API, then compare both render paths with the explicit legacy law.
    for square in [false, true] {
        for hardness in [0.0, 1.0] {
            let b = BrushSettings { size: 60.0, hardness, aliased: true, square, wet_edges: true, ..Default::default() };
            let points = [StrokePoint::new(100.0, 100.0, 1.0)];
            let dabs = crate::dabs(&crate::Stroke { brush: b.clone(), points: points.to_vec() });
            assert_eq!(dabs.len(), 1);
            let context = BrushContext::new(&b);
            let rect = context.dab_rect(&dabs[0], false);
            let mut wet = Vec::new();
            context.rasterize(&dabs[0], false, rect, &mut wet);
            let mut dry = Vec::new();
            let mut depth = Vec::new();
            context.rasterize_into(&dabs[0], false, rect, &mut dry, Some(&mut depth));
            assert!(dry.iter().all(|&coverage| coverage == 0.0 || coverage == 1.0), "aliased coverage stays binary");
            assert!(dry.contains(&1.0), "exercise aliased interior");
            let mut stroke = Surface::new(PixelFormat::RGBA32F);
            render_stroke(&mut stroke, &b, &points, None, false, 1.0);
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let i = ((y - rect.y0) * rect.width() as i32 + x - rect.x0) as usize;
                    let t = ((1.0 - depth[i] - 0.5) / 0.5).clamp(0.0, 1.0);
                    let legacy = dry[i] * (0.5 + 0.5 * (t * t * (3.0 - 2.0 * t)));
                    assert!((wet[i] - legacy).abs() < 1e-6, "aliased footprint, square {square}, hardness {hardness}, ({x},{y})");
                    assert!((stroke.rgba(x, y)[3] - legacy).abs() < 1e-6, "aliased stroke, square {square}, hardness {hardness}, ({x},{y})");
                }
            }
            if square {
                assert!((stroke.rgba(100, 100)[3] - 0.5).abs() < 1e-6, "Block retains the old centre gain");
            }
        }
    }
}

#[test]
fn soft_wet_stroke_has_the_measured_outer_ring_and_falloff() {
    let surface = paint(60.0, 0.0);
    let measured = [189, 145, 78, 66, 78, 92, 100, 104, 105, 103, 98, 88, 75, 64, 94, 159, 199];
    for (y, expected) in (68..=132).step_by(4).zip(measured) {
        let actual = grey(&surface, 100, y);
        assert!((actual - expected as f32).abs() <= 10.0, "y={y}: {actual}, measured {expected}");
    }
    assert!(grey(&surface, 100, 80) < grey(&surface, 100, 100), "outer ring darker than centre");
}

/// The profile is the same at every size, and one step of Hardness moves it by little, at the measured settings
/// as anywhere else.
#[test]
fn the_wet_profile_does_not_jump_with_size_or_hardness() {
    let gain = |size: f32, hardness: f32, depth: f32| {
        let brush = BrushSettings { size, hardness, wet_edges: true, ..BrushSettings::default() };
        BrushContext::new(&brush).stroke_mask_wet(0.4, Some(depth), None, 0, 0)
    };
    for depth in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0] {
        for hardness in [0.0, 0.5, 1.0] {
            for size in [5.0, 29.0, 30.0, 31.0, 59.0, 61.0, 400.0] {
                assert_eq!(gain(size, hardness, depth), gain(60.0, hardness, depth), "{size} px, hardness {hardness}, depth {depth}");
            }
        }
        for step in 0..100 {
            let (a, b) = (gain(60.0, step as f32 / 100.0, depth), gain(60.0, (step + 1) as f32 / 100.0, depth));
            assert!((a - b).abs() < 0.01, "hardness step {step} at depth {depth}: {a} to {b}");
        }
        assert!((gain(60.0, 0.5, depth) - gain(60.0, 1.0, depth)).abs() <= (gain(60.0, 0.0, depth) - gain(60.0, 1.0, depth)).abs());
    }
}

#[test]
fn unmeasured_round_tip_settings_keep_the_legacy_wet_profile() {
    let measured = BrushSettings { size: 60.0, wet_edges: true, ..Default::default() };
    let points = [StrokePoint::new(100.0, 100.0, 1.0)];
    for brush in [
        BrushSettings { flow: 0.5, ..measured.clone() },
        BrushSettings { smoothing: crate::brush::Smoothing { enabled: true, amount: 0.5, ..Default::default() }, ..measured.clone() },
        BrushSettings { roundness: 0.6, ..measured },
    ] {
        let dabs = crate::dabs(&crate::Stroke { brush: brush.clone(), points: points.to_vec() });
        assert_eq!(dabs.len(), 1);
        let context = BrushContext::new(&brush);
        let rect = context.dab_rect(&dabs[0], false);
        let mut wet = Vec::new();
        context.rasterize(&dabs[0], false, rect, &mut wet);
        let mut dry = Vec::new();
        let mut depth = Vec::new();
        context.rasterize_into(&dabs[0], false, rect, &mut dry, Some(&mut depth));
        let mut stroke = Surface::new(PixelFormat::RGBA32F);
        render_stroke(&mut stroke, &brush, &points, None, false, 1.0);
        assert!(dry.iter().any(|&coverage| coverage > 0.0));
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let i = ((y - rect.y0) * rect.width() as i32 + x - rect.x0) as usize;
                let t = ((1.0 - depth[i] - 0.5) / 0.5).clamp(0.0, 1.0);
                let legacy = dry[i] * (0.5 + 0.5 * (t * t * (3.0 - 2.0 * t)));
                assert!((wet[i] - legacy).abs() < 1e-6, "footprint at ({x},{y}) for {brush:?}");
                assert!((stroke.rgba(x, y)[3] - legacy).abs() < 1e-6, "stroke at ({x},{y}) for {brush:?}");
            }
        }
    }
}
