//! #12920: above 512 x 512 pixels a Quick Selection of a hard-edged shape ends at its edge in 8-
//! and 16-bit documents (the rim lies inside it). 32-bit documents were not measured for that, so
//! they keep the plain bilinear edge: a ring of partly selected pixels just outside the shape.

use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::Size;

use super::*;

/// The issue's red 1 (100,100-300,250) on an 800 x 600 white RGB document of `depth`.
fn session(depth: SampleType) -> Session {
    session_in(ColorMode::Rgb, depth)
}

/// The issue's red 1 on an 800 x 600 white document of `mode` and `depth`.
fn session_in(mode: ColorMode, depth: SampleType) -> Session {
    let mut doc = Document::with_background("t", Size::new(800, 600), mode, depth, Color::rgb(1.0, 1.0, 1.0));
    let bg = doc.layers[0].surface_mut().unwrap();
    let red = photocraft_raster::from_rgba(&bg.format(), [220.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0]);
    bg.fill_rect(Rect::new(100, 100, 300, 250), &red);
    let mut s = crate::session();
    s.add_document(doc, None);
    s
}

/// A default click on red 1's centre: the bounds of the selected pixels and how many selected
/// pixels lie outside red 1.
fn click_on_red_1(depth: SampleType) -> ((i32, i32, i32, i32), usize) {
    let (b, outside, _) = click(&mut session(depth), false);
    (b, outside)
}

/// A default click on red 1's centre in `s`: the bounds of the selected pixels, how many lie
/// outside red 1 and how many are fully selected.
fn click(s: &mut Session, sample_all_layers: bool) -> ((i32, i32, i32, i32), usize, usize) {
    s.execute("select.quick", json!({"points": [[200, 175]], "size": 30, "sampleAllLayers": sample_all_layers})).unwrap();
    let cover = s.active().unwrap().doc.selection.as_ref().expect("a selection").read_region(Rect::new(0, 0, 800, 600));
    let (mut b, mut outside, mut full) = ((i32::MAX, i32::MAX, i32::MIN, i32::MIN), 0, 0);
    for (i, v) in cover.iter().enumerate() {
        let (x, y) = ((i % 800) as i32, (i / 800) as i32);
        if *v < 0.5 / 255.0 {
            continue;
        }
        if *v > 254.5 / 255.0 {
            full += 1;
        }
        b = (b.0.min(x), b.1.min(y), b.2.max(x + 1), b.3.max(y + 1));
        if !((100..300).contains(&x) && (100..250).contains(&y)) {
            outside += 1;
        }
    }
    (b, outside, full)
}

#[test]
fn eight_and_sixteen_bit_selections_end_at_the_edge() {
    for depth in [SampleType::U8, SampleType::U16] {
        assert_eq!(click_on_red_1(depth), ((100, 100, 300, 250), 0), "{depth:?}");
    }
}

/// Not measured for #12920: 32-bit keeps today's ring, one pixel all round (2 x (200 + 150) + 4).
#[test]
fn a_32_bit_selection_keeps_its_ring_outside_the_edge() {
    assert_eq!(click_on_red_1(SampleType::F32), ((99, 99, 301, 251), 704));
}

/// Lab, CMYK and Grayscale documents end at the edge as RGB does: the same bounds, the same fully
/// selected interior and nothing outside red 1.
#[test]
fn every_colour_mode_ends_at_the_edge() {
    let rgb = click(&mut session(SampleType::U8), false);
    assert_eq!(rgb, ((100, 100, 300, 250), 0, 29304));
    for mode in [ColorMode::Lab, ColorMode::Cmyk, ColorMode::Grayscale] {
        assert_eq!(click(&mut session_in(mode, SampleType::U8), false), rgb, "{mode:?}");
    }
}

/// With Sample All Layers on, a layer above (the issue's blue square, away from red 1) does not
/// bring the ring back.
#[test]
fn sample_all_layers_ends_at_the_edge_too() {
    let mut s = session(SampleType::U8);
    s.edit("Blue", |doc, _| {
        let mut l = Layer::raster("Blue", doc.pixel_format());
        l.surface_mut().unwrap().fill_rect(Rect::new(600, 350, 700, 450), &[30.0 / 255.0, 30.0 / 255.0, 220.0 / 255.0, 1.0]);
        doc.layers.push(l);
        Ok(())
    })
    .unwrap();
    let (b, outside, _) = click(&mut s, true);
    assert_eq!((b, outside), ((100, 100, 300, 250), 0));
}
