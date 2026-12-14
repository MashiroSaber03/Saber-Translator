use std::cell::Cell;

use super::paint::paint_burst;
use super::{Buffer, Map};
use photocraft_color::{BlendMode, Color, ColorMode, SampleType};
use photocraft_doc::{Document, Effect, FxCommon, FxPaint, Gradient, GradientStyle, Layer, StrokeFx, StrokePosition};
use photocraft_geom::{Rect, Size};

/// The test document of issue #14999: 400 x 300 RGB, grey Background, an orange layer rectangle
/// at x 100..300, y 75..225 with a black-to-white 20 px gradient stroke.
fn fixture(position: StrokePosition, style: GradientStyle, reverse: bool) -> Document {
    let mut doc =
        Document::with_background("Shape Burst", Size::new(400, 300), ColorMode::Rgb, SampleType::U8, Color::rgb(128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0));
    let mut layer = Layer::raster("Orange", doc.pixel_format());
    layer.surface_mut().unwrap().fill_rect(Rect::from_xywh(100, 75, 200, 150), &[1.0, 128.0 / 255.0, 0.0, 1.0]);
    layer.effects.items.push(Effect::Stroke(StrokeFx {
        common: FxCommon::new(BlendMode::Normal, 1.0),
        size: 20.0,
        position,
        paint: FxPaint::Gradient(Gradient { stops: vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], style, reverse, angle: 90.0, ..Gradient::default() }),
        overprint: false,
    }));
    doc.layers.push(layer);
    doc
}

/// The red channel of column `x` (or row `y`) at each of `at`, in 0..=255.
fn column(doc: &Document, x: i32, ys: impl IntoIterator<Item = i32>) -> Vec<i32> {
    let buf = crate::render(doc, doc.bounds());
    ys.into_iter().map(|y| (buf.get(x, y)[0] * 255.0).round() as i32).collect()
}

fn row(doc: &Document, y: i32, xs: impl IntoIterator<Item = i32>) -> Vec<i32> {
    let buf = crate::render(doc, doc.bounds());
    xs.into_iter().map(|x| (buf.get(x, y)[0] * 255.0).round() as i32).collect()
}

fn near(actual: &[i32], expected: &[i32], what: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= 4, "{what}, sample {i}: {actual:?}, expected {expected:?}");
    }
}

#[test]
fn shape_burst_samples_only_covered_pixels() {
    let rect = Rect::from_xywh(0, 0, 4, 1);
    let mut pixels = Buffer::filled(rect, [0.0; 4]);
    let mut coverage = Map::new(4, 1, 0.0);
    coverage.v[2] = 0.5;
    let samples = Cell::new(0);
    let position = |i| {
        assert_eq!(i, 2);
        samples.set(samples.get() + 1);
        1.0
    };

    let gradient = Gradient { style: GradientStyle::ShapeBurst, ..Gradient::default() };
    paint_burst(&mut pixels, &coverage, &gradient, position, BlendMode::Normal, 1.0);

    assert_eq!(samples.get(), 1);
    assert_eq!(pixels.get(2, 0)[3], 0.5);
    assert_eq!(pixels.get(0, 0), [0.0; 4]);
    assert_eq!(pixels.get(1, 0), [0.0; 4]);
    assert_eq!(pixels.get(3, 0), [0.0; 4]);
}

#[test]
fn outside_shape_burst_runs_black_to_white_towards_the_shape() {
    let doc = fixture(StrokePosition::Outside, GradientStyle::ShapeBurst, false);
    near(&column(&doc, 200, (55..74).step_by(2)), &[0, 6, 27, 53, 79, 106, 136, 168, 200, 230], "top band");
    near(&column(&doc, 200, (225..244).step_by(2)), &[243, 215, 184, 152, 121, 93, 66, 39, 16, 2], "bottom band");
    // The same on the left and right sides: black at the outer edge, light next to the shape.
    let left = row(&doc, 150, (80..99).step_by(2));
    let right = row(&doc, 150, (300..319).step_by(2));
    near(&left, &[0, 6, 27, 53, 79, 106, 136, 168, 200, 230], "left band");
    near(&right, &[243, 215, 184, 152, 121, 93, 66, 39, 16, 2], "right band");
}

#[test]
fn inside_shape_burst_starts_at_the_layer_edge() {
    let doc = fixture(StrokePosition::Inside, GradientStyle::ShapeBurst, false);
    near(&column(&doc, 200, (75..94).step_by(2)), &[0, 6, 26, 51, 78, 105, 134, 167, 199, 229], "top band");
}

#[test]
fn center_shape_burst_rises_to_the_edge_and_falls_back() {
    let doc = fixture(StrokePosition::Center, GradientStyle::ShapeBurst, false);
    near(&column(&doc, 200, (65..84).step_by(2)), &[0, 5, 24, 48, 74, 86, 60, 36, 14, 1], "top band");
}

#[test]
fn shape_burst_follows_the_outline_unlike_linear() {
    let burst = fixture(StrokePosition::Outside, GradientStyle::ShapeBurst, false);
    let linear = fixture(StrokePosition::Outside, GradientStyle::Linear, false);
    // Beside the shape the burst is dark at the outer edge and light by the shape, whichever side.
    let (left, right) = (row(&burst, 150, [80, 98]), row(&burst, 150, [301, 319]));
    assert!(left[0] < left[1] && right[0] > right[1], "{left:?} {right:?}");
    // A linear gradient has no such symmetry: the left and right sides are the same column of the ramp.
    let flat = row(&linear, 150, [80, 98, 301, 319]);
    assert!(flat.windows(2).all(|w| (w[0] - w[1]).abs() <= 2), "{flat:?}");
}

#[test]
fn reverse_swaps_the_ends_of_a_shape_burst() {
    let plain = column(&fixture(StrokePosition::Outside, GradientStyle::ShapeBurst, false), 200, [56, 72]);
    let reversed = column(&fixture(StrokePosition::Outside, GradientStyle::ShapeBurst, true), 200, [56, 72]);
    assert!(plain[0] < plain[1] && reversed[0] > reversed[1], "{plain:?} {reversed:?}");
}
