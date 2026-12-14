use photocraft_algo::paint::{FillMode, GradientShape, paint_gradient};
use photocraft_color::BlendMode;
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba};
use serde_json::json;

use crate::Session;

const SOURCE: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

fn active_surface(s: &Session) -> &Surface {
    let state = s.active().unwrap();
    state.doc.layer(state.active_layer.unwrap()).unwrap().surface().unwrap()
}

fn document(mode: &str, depth: u8) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 16, "height": 8, "mode": mode, "depth": depth, "background": "transparent"})).unwrap();
    s.edit("Set the three backdrop alphas", |doc, _| {
        let surface = doc.layers[0].surface_mut().unwrap();
        let format = surface.format();
        for (x, alpha) in [(3, 1.0), (4, 0.0), (5, 0.5)] {
            surface.write_pixel(x, 3, &from_rgba(&format, [0.8, 0.3, 0.2, alpha]));
        }
        Ok(())
    })
    .unwrap();
    s
}

#[test]
fn gradient_uses_the_measured_half_opacity_step_only_on_deep_rgb_and_cmyk_pixels() {
    for (mode, depth, uses_step) in [("rgb", 8, false), ("rgb", 16, true), ("rgb", 32, true), ("cmyk", 8, false), ("cmyk", 16, true), ("gray", 16, false)] {
        for blend in [BlendMode::Normal, BlendMode::Multiply, BlendMode::Screen] {
            for (percent, coverage) in [(50.0, if uses_step { 128.0 / 255.0 } else { 0.5 }), (23.5, 0.235)] {
                let mut s = document(mode, depth);
                let mut wanted = active_surface(&s).clone();
                paint_gradient(
                    &mut wanted,
                    Rect::new(0, 0, 16, 8),
                    (2.0, 3.0),
                    (9.0, 3.0),
                    GradientShape::Linear,
                    &[(0.0, SOURCE), (1.0, SOURCE)],
                    false,
                    coverage,
                    FillMode::Blend(blend),
                    false,
                    None,
                    false,
                );
                s.execute(
                    "paint.gradient",
                    json!({"from": [2, 3], "to": [9, 3], "colors": [SOURCE, SOURCE], "opacity": percent, "mode": blend.label(), "dither": false}),
                )
                .unwrap();

                let actual = active_surface(&s);
                for x in 3..=5 {
                    assert_eq!(actual.pixel(x, 3), wanted.pixel(x, 3), "{mode} {depth}-bit, {blend:?}, {percent}%, x={x}");
                }
                if uses_step && percent == 50.0 {
                    assert!((actual.rgba(4, 3)[3] - 128.0 / 255.0).abs() < 0.0005);
                    assert!((actual.rgba(5, 3)[3] - (0.5 + 64.0 / 255.0)).abs() < 0.0005);
                }
            }
        }
    }
}

#[test]
fn only_explicit_classic_uses_the_half_opacity_step() {
    for (method, coverage) in [("Classic", 128.0 / 255.0), ("linear", 0.5), ("perceptual", 0.5), ("smooth", 0.5)] {
        let mut s = document("rgb", 32);
        s.execute("paint.gradient", json!({"from": [2, 3], "to": [9, 3], "colors": [SOURCE, SOURCE], "method": method, "opacity": 50, "dither": false}))
            .unwrap();
        let alpha = active_surface(&s).rgba(4, 3)[3];
        assert!((alpha - coverage).abs() < 0.0005, "{method}: alpha {alpha}, expected {coverage}");
    }
}

#[test]
fn the_half_opacity_pixel_step_does_not_change_deep_cmyk_layer_masks() {
    let mut s = document("cmyk", 16);
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("paint.gradient", json!({"from": [2, 3], "to": [9, 3], "colors": ["#000000", "#ffffff"], "opacity": 50, "target": "mask", "dither": false}))
        .unwrap();
    let state = s.active().unwrap();
    let mask = &state.doc.layer(state.active_layer.unwrap()).unwrap().mask.as_ref().unwrap().surface;
    assert_eq!((mask.pixel(2, 3)[0] * 65535.0).round(), 32768.0);
}
