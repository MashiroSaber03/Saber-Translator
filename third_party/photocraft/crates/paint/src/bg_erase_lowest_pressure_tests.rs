//! #18060: a Background Eraser stroke at the very lightest pen pressure erases nothing. With Size:
//! Pen Pressure and a 41 px hard tip, the reference application leaves the layer untouched at
//! pressure 0.01, while 0.02 and up paint a thin line; the lightest measurement below is 0.05,
//! which keeps the widths the item records.

use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba};

use crate::bg_erase::{BgEraseSettings, apply_background_eraser};
use crate::replace::{Limits, Sampling};
use crate::{BrushSettings, Stroke, StrokePoint};

const GREEN: [f32; 4] = [0.2, 0.6, 0.2, 1.0];
const Y: f64 = 20.0;

/// A 60 × 40 flat green field: any erased pixel shows.
fn field() -> Surface {
    let mut s = Surface::new(PixelFormat::RGBA8);
    s.fill_rect(Rect::new(0, 0, 60, 40), &from_rgba(&PixelFormat::RGBA8, GREEN));
    s
}

/// A constant-pressure horizontal stroke with the measured 41 px hard tip and Size: Pen Pressure.
fn stroke(pressure: f32) -> Stroke {
    Stroke {
        brush: BrushSettings { size: 41.0, hardness: 1.0, spacing: 0.25, pressure_size: true, ..Default::default() },
        points: (5..=35).map(|x| StrokePoint::new(f64::from(x), Y, pressure)).collect(),
    }
}

fn settings() -> BgEraseSettings {
    BgEraseSettings { sampling: Sampling::BackgroundSwatch, limits: Limits::Contiguous, tolerance: 0.5, background: GREEN, ..Default::default() }
}

/// Done when 1: at pressure 0.01 every pixel's alpha is unchanged.
#[test]
fn the_lightest_pressure_leaves_the_layer_untouched() {
    let pre = field();
    let mut s = pre.clone();
    let d = apply_background_eraser(&mut s, &stroke(0.01), &settings(), None).unwrap();
    assert!(d.is_empty(), "nothing was erased: {d:?}");
    assert_eq!(s, pre, "pressure 0.01 leaves the layer untouched");
}

/// Done when 2 and 3: 0.05 and above still erase, and a mouse stroke (pressure 1.0) is unchanged.
#[test]
fn pressure_005_and_above_still_erase() {
    for (pressure, erased) in [(0.05, false), (0.25, false), (0.5, false), (1.0, true)] {
        let mut s = field();
        let d = apply_background_eraser(&mut s, &stroke(pressure), &settings(), None).unwrap();
        assert!(!d.is_empty(), "pressure {pressure} erases");
        let centre = s.rgba(20, Y as i32)[3];
        match erased {
            true => assert_eq!(centre, 0.0, "the mouse (pressure 1.0) erases fully: {centre}"),
            false => assert!(centre < 1.0, "pressure {pressure} paints a thin line: {centre}"),
        }
    }
}

#[test]
fn aliased_pencil_eligible_tips_still_leave_sub_half_pixel_strokes_untouched() {
    for preset in [false, true] {
        for format in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F] {
            let mut stroke = stroke(0.01);
            stroke.brush.aliased = true;
            if preset {
                stroke.brush.pressure_size = false;
                stroke.brush.shape_dynamics.enabled = true;
                stroke.brush.shape_dynamics.size = crate::Dynamic { control: crate::Control::PenPressure, ..Default::default() };
            }
            let mut surface = Surface::new(format);
            surface.fill_rect(Rect::new(0, 0, 60, 40), &from_rgba(&format, GREEN));
            let before = surface.clone();
            let delta = apply_background_eraser(&mut surface, &stroke, &settings(), None).unwrap();
            assert!(delta.is_empty(), "preset={preset}, {format:?}");
            assert_eq!(surface, before, "preset={preset}, {format:?}");
        }
    }
}

#[test]
fn aliased_background_eraser_keeps_the_threshold_and_mixed_strokes_intact() {
    for preset in [false, true] {
        let mut input = stroke(0.0125);
        input.brush.size = 40.0; // Exact unrounded diameter 0.5: the gate is strictly below.
        input.brush.aliased = true;
        input.brush.opacity = 0.25;
        input.brush.erase = true;
        if preset {
            input.brush.pressure_size = false;
            input.brush.shape_dynamics.enabled = true;
            input.brush.shape_dynamics.size = crate::Dynamic { control: crate::Control::PenPressure, ..Default::default() };
        }
        for pressure in [0.0125, 0.02, 0.5, 1.0] {
            for point in &mut input.points {
                point.pressure = pressure;
            }
            let mut expected = input.clone();
            expected.brush.opacity = 1.0;
            expected.brush.erase = false;
            expected.brush.pencil_pressure_floor_disabled = true;
            assert_eq!(crate::bg_erase::background_eraser_stroke(&input), expected);
        }
        // A single accepted point retains the entire stroke, including its lighter samples.
        for point in &mut input.points {
            point.pressure = 0.01;
        }
        input.points.last_mut().unwrap().pressure = 0.0125;
        let mut expected = input.clone();
        expected.brush.opacity = 1.0;
        expected.brush.erase = false;
        expected.brush.pencil_pressure_floor_disabled = true;
        assert_eq!(crate::bg_erase::background_eraser_stroke(&input), expected);
    }
}

#[test]
fn retained_mixed_pressure_eraser_keeps_the_light_dabs_unfloored() {
    for preset in [false, true] {
        for format in [PixelFormat::RGBA8, PixelFormat::RGBA16, PixelFormat::RGBA32F] {
            let mut input = stroke(0.01);
            input.brush.aliased = true;
            if preset {
                input.brush.pressure_size = false;
                input.brush.shape_dynamics.enabled = true;
                input.brush.shape_dynamics.size = crate::Dynamic { control: crate::Control::PenPressure, ..Default::default() };
            }
            input.points =
                vec![StrokePoint::new(5.0, Y, 0.01), StrokePoint::new(35.0, Y, 0.01), StrokePoint::new(65.0, Y, 0.5), StrokePoint::new(95.0, Y, 0.5)];
            let mut surface = Surface::new(format);
            surface.fill_rect(Rect::new(0, 0, 110, 40), &from_rgba(&format, GREEN));
            let mut selection = Surface::new(PixelFormat::GRAY8);
            selection.fill_rect(Rect::new(0, 0, 110, 40), &[1.0]);
            selection.fill_rect(Rect::new(100, 0, 110, 40), &[0.0]);
            let delta = apply_background_eraser(&mut surface, &input, &settings(), Some(&selection)).unwrap();
            assert!(!delta.is_empty(), "one accepted pressure keeps the stroke");
            let erased_width = |x| (0..40).filter(|&y| surface.rgba(x, y)[3] < 1.0).count();
            assert_eq!(erased_width(20), 1, "light section: preset={preset}, {format:?}");
            assert!((18..=22).contains(&erased_width(80)), "accepted section: preset={preset}, {format:?}");
            assert_eq!(surface.rgba(100, Y as i32)[3], 1.0, "selection still protects pixels within the accepted section's footprint");
            assert_eq!(input.brush.opacity, 1.0);
            assert!(!input.brush.pencil_pressure_floor_disabled, "preparation must not change the source brush");
        }
    }
}

#[test]
fn background_eraser_floor_policy_is_transient_not_a_brush_setting() {
    let input = stroke(0.5);
    assert!(!input.brush.pencil_pressure_floor_disabled);
    let prepared = crate::bg_erase::background_eraser_stroke(&input);
    assert!(prepared.brush.pencil_pressure_floor_disabled);
    let saved = serde_json::to_value(&prepared.brush).unwrap();
    assert_eq!(saved, serde_json::to_value(&input.brush).unwrap());
    let restored: BrushSettings = serde_json::from_value(saved).unwrap();
    assert!(!restored.pencil_pressure_floor_disabled);
    assert_eq!(restored, input.brush, "loading a preset keeps normal Pencil behavior");
}
