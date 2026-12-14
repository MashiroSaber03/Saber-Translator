//! #17826: very-light hard History Brush strokes restore a trace instead of piling up to full strength.

use photocraft_color::{BlendMode, PixelFormat};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use super::{Region, history_brush_coverage_within, restore_coverage, stroke_coverage_within};
use crate::{BrushSettings, Control, Dynamic, Stroke, StrokePoint, StrokeRenderer, TipShape, tile::GrayTile};

fn brush(size: f32) -> BrushSettings {
    BrushSettings { size, pressure_size: true, hardness: 1.0, spacing: 0.25, ..BrushSettings::default() }
}

fn stroke(brush: BrushSettings, pressure: f32) -> Stroke {
    Stroke { brush, points: vec![StrokePoint::new(100.0, 100.0, pressure), StrokePoint::new(200.0, 100.0, pressure), StrokePoint::new(300.0, 100.0, pressure)] }
}

fn restored_rows(stroke: &Stroke, format: PixelFormat) -> Vec<u8> {
    let (rect, cov) = history_brush_coverage_within(stroke, 1_000_000).unwrap();
    let source = Surface::with_default(format, &[1.0, 1.0, 1.0, 1.0]);
    let mut target = Surface::with_default(format, &[0.0, 0.0, 1.0, 1.0]);
    restore_coverage(&mut target, rect, &cov, 1.0, None, false, &Region::read(&source, rect), BlendMode::Normal);
    (0..200).map(|y| (target.rgba(200, y)[0] * 255.0).round() as u8).filter(|r| *r > 0).collect()
}

#[test]
fn the_lightest_pressure_restores_at_most_a_trace() {
    for format in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F] {
        let rows = restored_rows(&stroke(brush(41.0), 0.01), format);
        eprintln!("41px at pressure 0.01, {format:?}: restored rows {rows:?}");
        assert!(!rows.is_empty() && rows.len() <= 2, "{format:?}: {rows:?}");
        assert!(rows.iter().all(|r| *r <= 30), "{format:?}: {rows:?}");
    }
}

#[test]
fn a_thirteen_pixel_tip_at_one_tenth_pressure_cannot_restore_fully() {
    for format in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F] {
        let rows = restored_rows(&stroke(brush(13.0), 0.1), format);
        eprintln!("13px at pressure 0.1, {format:?}: restored rows {rows:?}");
        assert!((2..=3).contains(&rows.len()), "{format:?}: {rows:?}");
        let centre = *rows.iter().max().unwrap();
        assert!((33..=194).contains(&centre), "{format:?}: {rows:?}");
        assert!(rows.iter().all(|r| *r < 255));
    }
}

fn assert_legacy(stroke: &Stroke) {
    let actual = history_brush_coverage_within(stroke, 1_000_000).unwrap();
    let old = stroke_coverage_within(stroke, 1_000_000).unwrap();
    assert_eq!(actual.0, old.0);
    assert_eq!(actual.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), old.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn wider_strokes_and_mouse_keep_the_previous_coverage_bits() {
    for (size, pressures) in [(41.0, &[0.05, 0.25, 0.5, 1.0][..]), (101.0, &[0.02, 0.25, 0.5, 1.0][..])] {
        for &pressure in pressures {
            assert_legacy(&stroke(brush(size), pressure));
        }
    }
    let mut mouse = stroke(brush(1.0), 1.0);
    mouse.points.iter_mut().for_each(|p| *p = StrokePoint::without_pressure(p.x, p.y));
    assert_legacy(&mouse);
}

#[test]
fn soft_reduced_flow_sampled_aliased_and_nonpressure_paths_keep_their_coverage() {
    let b = brush(41.0);
    for b in [
        BrushSettings { hardness: 0.5, ..b.clone() },
        BrushSettings { flow: 0.5, ..b.clone() },
        BrushSettings { pressure_size: false, ..b.clone() },
        BrushSettings { aliased: true, ..b.clone() },
        BrushSettings { aliased: true, square: true, ..b.clone() },
        BrushSettings { tip: TipShape::Sampled(GrayTile::from_f32(1, 1, &[1.0])).into(), ..b },
    ] {
        assert_legacy(&stroke(b, 0.01));
    }
    let mut b = brush(41.0);
    b.shape_dynamics.enabled = true;
    b.shape_dynamics.size = Dynamic { control: Control::Fade, ..Dynamic::default() };
    assert_legacy(&stroke(b, 0.01));
}

#[test]
fn live_chunks_and_the_press_preview_match_replayed_coverage() {
    for (size, pressure) in [(41.0, 0.01), (13.0, 0.1), (41.0, 0.05)] {
        let stroke = stroke(brush(size), pressure);
        let expected = history_brush_coverage_within(&stroke, 1_000_000).unwrap();
        let mut live = StrokeRenderer::for_history_brush(&stroke.brush);
        live.push(&stroke.points[..1]);
        let tap = Stroke { brush: stroke.brush.clone(), points: stroke.points[..1].to_vec() };
        assert_eq!(live.tail_preview().unwrap().dense_coverage(), history_brush_coverage_within(&tap, 1_000_000).unwrap());
        for point in &stroke.points[1..] {
            live.push(&[*point]);
        }
        live.finish();
        assert_eq!(live.dense_coverage(), expected);
    }
}

#[test]
fn history_coverage_admits_its_rendered_extent_before_allocating_dense_output() {
    let stroke = stroke(brush(41.0), 0.01);
    assert!(history_brush_coverage_within(&stroke, 0).is_none());
    let (bounds, _) = history_brush_coverage_within(&stroke, 1_000_000).unwrap();
    assert_ne!(bounds, Rect::EMPTY);
}
